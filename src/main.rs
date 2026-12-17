//! Stratum — storage-first LLM inference.
//!
//! The engine treats storage as the memory that holds the model, and RAM as a
//! small working buffer. A generated token costs the bytes of weights it must
//! read, so the design goal is to minimise bytes read per token and to keep
//! compute and I/O overlapped so neither waits.

mod bench;
mod gguf;
mod io;
mod math;
mod pipeline;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
stratum — storage-first LLM inference engine

USAGE:
    stratum bench <file> [--bytes <n>] [--block <n>]
    stratum info  <file>
    stratum --help

COMMANDS:
    bench    Measure cold storage throughput with the page cache bypassed.
             This sets the bytes-per-token budget for everything else.
    info     Show the size and block geometry of a weights file.
    inspect  Parse a GGUF file: metadata, tensor table, bytes per token.
    meta     Dump GGUF metadata keys and the layer-0 tensor shapes.
    layers   Show per-layer tensor layout, KV heads and attention pattern.
    stream   Stream every layer with a prefetching reader and report overlap.

OPTIONS:
    --bytes <n>   Bytes to read in the sequential pass (default 2147483648)
    --block <n>   Read size in bytes, rounded to 4096 (default 8388608)
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "bench" => cmd_bench(&args[1..]),
        "info" => cmd_info(&args[1..]),
        "inspect" => cmd_inspect(&args[1..]),
        "meta" => cmd_meta(&args[1..]),
        "layers" => cmd_layers(&args[1..]),
        "stream" => cmd_stream(&args[1..]),
        other => {
            eprintln!("unknown command: {other}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn flag(args: &[String], name: &str, default: u64) -> u64 {
    args.windows(2)
        .find(|w| w[0] == name)
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(default)
}

fn cmd_bench(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("bench needs a file path\n\n{USAGE}");
        return ExitCode::from(2);
    };
    let path = PathBuf::from(path);
    let bytes = flag(args, "--bytes", 2 * 1024 * 1024 * 1024);
    let block = flag(args, "--block", 8 * 1024 * 1024) as usize;

    println!("stratum bench");
    println!("  file   {}", path.display());
    println!("  block  {} MiB", block / (1024 * 1024));
    println!("  pass   {} GiB, O_DIRECT, page cache bypassed", bytes / (1024 * 1024 * 1024));
    println!();

    match bench::run(&path, bytes, block) {
        Ok(r) => {
            println!("  sequential   {:>8.1} MB/s   ({} MiB read)", r.sequential_mbps, r.bytes_sequential / (1024 * 1024));
            println!("  random       {:>8.1} MB/s   ({} MiB read)", r.random_mbps, r.bytes_random / (1024 * 1024));
            println!("  p99 latency  {:>8.2} ms", r.p99_read_ms);
            println!();
            println!("  tokens/sec if a token must read:");
            for (label, per_token) in [
                ("2.0 GB  (MoE, 4-bit active experts)", 2_000_000_000u64),
                ("6.5 GB  (dense 12B, 4-bit)", 6_500_000_000),
                ("23.8 GB (dense 12B, bf16)", 23_832_066_272),
            ] {
                println!("    {label:<38} {:>6.2} tok/s", r.tokens_per_sec(per_token));
            }
            println!();
            println!("  These are ceilings. Real speed is lower once compute and");
            println!("  imperfect overlap are counted. Measure the engine, not this.");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("bench failed: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Stream every layer once with a prefetching reader and report overlap.
/// This is the measurement that tells us whether the architecture holds.
fn cmd_stream(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else { eprintln!("stream needs a path"); return ExitCode::from(2); };
    let path = PathBuf::from(path);
    let depth = flag(args, "--depth", 2) as usize;
    let work_ms = flag(args, "--work", 0);

    let g = match gguf::Gguf::open(&path) {
        Ok(g) => g, Err(e) => { eprintln!("{e}"); return ExitCode::FAILURE; }
    };
    let steps = pipeline::all_steps(&g);
    let total = steps.iter().map(|s| s.bytes).sum::<u64>();
    println!("stratum stream");
    println!("  file       {}", path.display());
    println!("  steps      {}", steps.len());
    println!("  per pass   {:.2} GiB", total as f64 / 1073741824.0);
    println!("  depth      {depth} chunks in flight");
    println!("  compute    {} ms simulated per step", work_ms);
    println!();

    let p = match pipeline::Pipeline::new(&path, steps, depth) {
        Ok(p) => p, Err(e) => { eprintln!("{e}"); return ExitCode::FAILURE; }
    };

    match p.run(|chunk| {
        if work_ms > 0 {
            let t = std::time::Instant::now();
            while t.elapsed().as_millis() < work_ms as u128 { std::hint::spin_loop(); }
        }
        let _ = chunk;
        std::time::Duration::from_millis(work_ms)
    }) {
        Ok(st) => {
            println!("  read       {:.2} GiB in {:.1} s  ({:.0} MB/s)", st.bytes_read as f64 / 1073741824.0, st.read_time.as_secs_f64(), st.effective_mbps());
            println!("  steps      {}", st.steps);
            println!("  per step   {:.3} GiB", st.bytes_per_step() as f64 / 1073741824.0);
            println!("  compute    {:.2} s", st.compute_time.as_secs_f64());
            println!("  waited     {:.2} s  ({:.1}% of wall)", st.wait_time.as_secs_f64(), st.wait_fraction() * 100.0);
            println!("  wall       {:.2} s", st.wall.as_secs_f64());
            println!();
            if st.wait_fraction() < 0.05 {
                println!("  Overlap is working: the consumer almost never blocked on I/O.");
            } else {
                println!("  The consumer blocked on I/O. Raise --depth or reduce per-step bytes.");
            }
            ExitCode::SUCCESS
        }
        Err(e) => { eprintln!("stream failed: {e}"); ExitCode::FAILURE }
    }
}

fn cmd_layers(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else { eprintln!("layers needs a path"); return ExitCode::from(2); };
    let g = match gguf::Gguf::open(&PathBuf::from(path)) {
        Ok(g) => g, Err(e) => { eprintln!("{e}"); return ExitCode::FAILURE; }
    };
    let arch = g.meta_str("general.architecture").unwrap_or("?").to_string();
    let n = g.meta_u64(&format!("{arch}.block_count")).unwrap_or(0);
    let kv = g.meta_array(&format!("{arch}.attention.head_count_kv")).map(|a| a.to_vec()).unwrap_or_default();
    let swa = g.meta_array(&format!("{arch}.attention.sliding_window_pattern")).map(|a| a.to_vec()).unwrap_or_default();
    println!("layer  kv_heads  swa   tensors");
    for i in 0..n {
        let prefix = format!("blk.{i}.");
        let mut parts = Vec::new();
        for t in &g.tensors {
            if let Some(rest) = t.name.strip_prefix(&prefix) {
                let short = rest.trim_end_matches(".weight");
                parts.push(format!("{short}{:?}", t.dims));
            }
        }
        let kvh = kv.get(i as usize).and_then(|v| v.as_u64()).unwrap_or(0);
        let sw = swa.get(i as usize).map(|v| format!("{v:?}")).unwrap_or_default();
        if i < 6 || i >= n - 2 {
            println!("{i:>5}  {kvh:>8}  {sw:<6} {}", parts.join(" "));
        } else if i == 6 { println!("  ..."); }
    }
    ExitCode::SUCCESS
}

fn cmd_meta(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("meta needs a file path");
        return ExitCode::from(2);
    };
    let g = match gguf::Gguf::open(&PathBuf::from(path)) {
        Ok(g) => g,
        Err(e) => { eprintln!("cannot parse {path}: {e}"); return ExitCode::FAILURE; }
    };
    let mut keys: Vec<_> = g.metadata.iter().collect();
    keys.sort_by_key(|(k, _)| *k);
    for (k, v) in keys {
        if k.contains("tokenizer") { continue; }
        let rendered = match v {
            gguf::Value::Array(_, items) => {
                if items.len() > 8 { format!("[{} items]", items.len()) } else { format!("{items:?}") }
            }
            other => format!("{other:?}"),
        };
        println!("{k} = {rendered}");
    }
    println!();
    println!("tensor names (blk.0 and non-blk):");
    for t in &g.tensors {
        if t.name.starts_with("blk.0.") || !t.name.starts_with("blk.") {
            println!("  {:<40} {:?} {:?}", t.name, t.dims, t.dtype.name());
        }
    }
    ExitCode::SUCCESS
}

fn cmd_inspect(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("inspect needs a file path\n\n{USAGE}");
        return ExitCode::from(2);
    };
    let g = match gguf::Gguf::open(&PathBuf::from(path)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("cannot parse {path}: {e}");
            return ExitCode::FAILURE;
        }
    };

    println!("GGUF v{}  {} tensors", g.version, g.tensor_count);
    println!();
    println!("  architecture      {}", g.meta_str("general.architecture").unwrap_or("?"));
    println!("  name              {}", g.meta_str("general.name").unwrap_or("?"));
    if let Some(a) = g.meta_str("general.architecture") {
        println!("  block_count       {}", g.meta_u64(&format!("{a}.block_count")).map(|v| v.to_string()).unwrap_or_else(|| "?".into()));
        println!("  embedding_length  {}", g.meta_u64(&format!("{a}.embedding_length")).map(|v| v.to_string()).unwrap_or_else(|| "?".into()));
        println!("  expert_count      {}", g.meta_u64(&format!("{a}.expert_count")).map(|v| v.to_string()).unwrap_or_else(|| "-".into()));
        println!("  expert_used       {}", g.meta_u64(&format!("{a}.expert_used_count")).map(|v| v.to_string()).unwrap_or_else(|| "-".into()));
    }
    println!("  data starts at    {}", g.data_offset);
    println!();

    // Group tensors by layer and total the bytes a single forward pass needs.
    let mut per_layer: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    let mut total = 0u64;
    let mut non_layer = 0u64;
    for t in &g.tensors {
        total += t.n_bytes;
        if let Some(idx) = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|s| s.parse::<u64>().ok()) {
            *per_layer.entry(idx).or_insert(0) += t.n_bytes;
        } else {
            non_layer += t.n_bytes;
        }
    }

    println!("  weights total     {:.2} GiB", total as f64 / 1024.0 / 1024.0 / 1024.0);
    println!("  non-layer tensors {:.2} GiB", non_layer as f64 / 1024.0 / 1024.0 / 1024.0);
    if let (Some(&first), Some(&last)) = (per_layer.values().next(), per_layer.values().next_back()) {
        println!("  per layer         {:.2} GiB (first) .. {:.2} GiB (last)", first as f64 / 1073741824.0, last as f64 / 1073741824.0);
    }
    println!("  layers            {}", per_layer.len());
    println!();
    println!("  A dense forward pass reads every layer each token:");
    println!("    {:.2} GiB per token", (total as f64) / 1073741824.0);
    println!();
    println!("  largest tensors:");
    let mut sorted: Vec<_> = g.tensors.iter().collect();
    sorted.sort_by_key(|t| std::cmp::Reverse(t.n_bytes));
    for t in sorted.iter().take(8) {
        println!("    {:<44} {:>8.3} GiB  {}", t.name, t.n_bytes as f64 / 1073741824.0, t.dtype.name());
    }
    ExitCode::SUCCESS
}

fn cmd_info(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("info needs a file path\n\n{USAGE}");
        return ExitCode::from(2);
    };
    match io::DirectFile::open(&PathBuf::from(path)) {
        Ok(f) => {
            println!("  bytes      {}", f.len());
            println!("  gibibytes  {:.2}", f.len() as f64 / 1024.0 / 1024.0 / 1024.0);
            println!("  alignment  {} bytes (O_DIRECT)", io::ALIGN);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("cannot open {path}: {e}");
            ExitCode::FAILURE
        }
    }
}
