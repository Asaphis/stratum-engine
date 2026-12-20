//! Stratum — storage-first LLM inference.
//!
//! The engine treats storage as the memory that holds the model, and RAM as a
//! small working buffer. A generated token costs the bytes of weights it must
//! read, so the design goal is to minimise bytes read per token and to keep
//! compute and I/O overlapped so neither waits.

mod architectures;
mod accounting;
mod bench;
#[allow(dead_code)]
mod buffer_pool;
mod gguf;
mod io;
mod math;
mod json;
mod model;
#[allow(dead_code)]
mod planner;
mod sampling;
mod scheduler;
mod server;
mod pipeline;
mod simd;
#[allow(dead_code)]
mod executor;
#[allow(dead_code)]
mod storage;
mod tier;
mod tokenizer;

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
    generate Run the forward pass and generate tokens from a prompt.
    infer    Generate with the storage-to-compute runtime (planner, pool,
             leased buffers, ranged weight reads) on a llama-family GGUF.
             `--draft <gguf> [--draft-tokens n]` adds greedy speculative
             decoding: the draft proposes, the target verifies in one
             batched pass per round (lossless vs plain greedy).
    perf     Run `infer` and report the memory budget plus measured storage
             and compute time, bytes per token, and decode speed.
    chat     Interactive chat over the scheduler; /quit exits, /reset
             clears the conversation.
    serve    OpenAI-compatible HTTP API on the same scheduler:
             POST /v1/chat/completions, GET /v1/models, GET /stats.
    tiers    Show how a RAM budget splits the model into pinned and streamed
             weights, and the resulting cost per token. Plans only.

OPTIONS:
    --bytes <n>   Bytes to read in the sequential pass (default 2147483648)
    --block <n>   Read size in bytes, rounded to 4096 (default 8388608)
    --ram <n>     Bytes of weights to pin in RAM (default: 75% of system
                  memory; the rest streams from storage)
    --budget <n>  RAM budget in GiB for `tiers` (default 12)
    --prompt <s>  Text to send to `generate`/`infer` (default: Hello)
    --tokens <n>  Reply token budget for `infer`/`perf`/`chat`/`serve`
    --port <n>    Port for `serve` (default 8080, loopback only)
    --ctx <n>     Cap the KV cache at n tokens (chat/serve/perf)
    --threads <n> Parallel tile workers for the new runtime (default: cores
                  capped at 8)
    --cached      Read weights through the page cache instead of direct I/O.
                  Faster once the model fits in RAM; skips the O_DIRECT
                  discipline that protects larger-than-RAM models.
    --raw         `generate`: skip the chat template, encode the text as-is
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
        "generate" => cmd_generate(&args[1..]),
        "infer" => cmd_infer(&args[1..]),
        "perf" => cmd_perf(&args[1..]),
        "chat" => cmd_chat(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "tiers" => cmd_tiers(&args[1..]),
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

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// Total system memory in bytes, from /proc/meminfo; 0 when unknown.
fn system_ram_bytes() -> u64 {
    let Ok(info) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in info.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest
                .trim()
                .trim_end_matches(" kB")
                .replace(' ', "")
                .parse()
                .unwrap_or(0);
            return kb * 1024;
        }
    }
    0
}

/// Open the storage-to-compute runtime with the flags the CLI commands share.
/// The architecture comes from the model file itself. The default RAM
/// budget is 75% of system memory, overridable with `--ram <bytes>`.
fn open_runtime(
    path: &PathBuf,
    ctx: usize,
    args: &[String],
) -> Result<architectures::AnyRuntime, String> {
    let threads = flag(args, "--threads", 0) as usize;
    let cached = has_flag(args, "--cached");
    let ctx = if ctx == 0 { usize::MAX } else { ctx };
    let ram = flag(args, "--ram", system_ram_bytes() * 3 / 4);
    architectures::AnyRuntime::open_with(path, ctx, threads, cached, ram)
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
fn cmd_chat(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("chat needs a model path\n\n{USAGE}");
        return ExitCode::from(2);
    };
    let max_tokens = flag(args, "--tokens", 64) as usize;
    let ctx = flag(args, "--ctx", 0) as usize;
    let rt = match open_runtime(&PathBuf::from(path), ctx, args) {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("model: {e}");
            return ExitCode::FAILURE;
        }
    };
    let sched = match scheduler::Scheduler::start(rt, 16) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("scheduler: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("stratum chat — type a message; /reset clears, /quit exits");
    let mut history: Vec<(String, String)> = Vec::new();
    let stdin = std::io::stdin();
    loop {
        print!("you> ");
        use std::io::Write;
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        if stdin.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "/quit" | "/exit" => break,
            "/reset" => {
                history.clear();
                println!("(conversation cleared)");
                continue;
            }
            _ => {}
        }
        history.push(("user".into(), line.to_string()));
        let prompt = history
            .iter()
            .map(|(r, c)| format!("{r}: {c}"))
            .chain(["assistant:".into()])
            .collect::<Vec<_>>()
            .join("\n");
        let req = scheduler::Request {
            prompt,
            max_tokens,
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        let rx = match sched.submit(req) {
            Ok(rx) => rx,
            Err(e) => {
                eprintln!("submit: {e}");
                continue;
            }
        };
        match rx.recv() {
            Ok(Ok(reply)) => {
                println!("stratum> {}", reply.text);
                history.push(("assistant".into(), reply.text));
            }
            Ok(Err(e)) => eprintln!("generation failed: {e}"),
            Err(_) => eprintln!("scheduler dropped the request"),
        }
    }
    sched.shutdown();
    ExitCode::SUCCESS
}

fn cmd_serve(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("serve needs a model path\n\n{USAGE}");
        return ExitCode::from(2);
    };
    let port = flag(args, "--port", 8080);
    let max_tokens = flag(args, "--tokens", 32) as usize;
    let ctx = flag(args, "--ctx", 0) as usize;
    let path = PathBuf::from(path);
    let rt = match open_runtime(&path, ctx, args) {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("model: {e}");
            return ExitCode::FAILURE;
        }
    };
    let model_id = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let sched = match scheduler::Scheduler::start(rt, 64) {
        Ok(s) => std::sync::Arc::new(s),
        Err(e) => {
            eprintln!("scheduler: {e}");
            return ExitCode::FAILURE;
        }
    };
    let listener = match std::net::TcpListener::bind(("127.0.0.1", port as u16)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("bind 127.0.0.1:{port}: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("stratum serve: model {model_id}, reply budget {max_tokens} tokens");
    println!("  POST http://127.0.0.1:{port}/v1/chat/completions");
    println!("  GET  http://127.0.0.1:{port}/v1/models");
    println!("  GET  http://127.0.0.1:{port}/stats");
    server::Server::new(sched, model_id).serve(listener)
}

fn cmd_perf(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("perf needs a model path\n\n{USAGE}");
        return ExitCode::from(2);
    };
    let path = PathBuf::from(path);
    let max_tokens = flag(args, "--tokens", 32) as usize;
    let limit = flag(args, "--ctx", 0) as usize;
    let prompt = args
        .windows(2)
        .find(|w| w[0] == "--prompt")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "Hello".into());

    println!("stratum perf (storage-to-compute runtime)");
    let mut rt = match open_runtime(&path, limit, args) {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("model: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("  model     {} (kv sized for {})", rt.model_summary(), rt.kv_context());
    println!(
        "  runtime   {} tile workers, {} MiB tiles, {}",
        rt.threads(),
        rt.pool_counters().slot_capacity / (1024 * 1024),
        if rt.cached() { "page cache" } else { "O_DIRECT" }
    );
    println!("  pinned    {}", rt.pin_summary());

    println!("\nmemory budget by category:");
    for line in rt.memory_report().to_string().lines() {
        println!("  {line}");
    }

    let out = match rt.generate(&prompt, max_tokens) {
        Ok(out) => out,
        Err(e) => {
            eprintln!("inference failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    let pool = rt.pool_counters();
    println!("\nmeasured on this run:");
    for line in rt.counters().to_string().lines() {
        println!("  {line}");
    }
    println!("  pool high-water  {} of {} slots", pool.high_water, pool.slot_count);
    println!("  pool waits       {} us across {} contended acquires", pool.total_wait_us, pool.contended_acquires);
    let tiles = rt.counters().tiles;
    if tiles > 0 {
        let avg = rt.counters().bytes_read as f64 / tiles as f64;
        println!("  avg tile         {:.0} bytes over {} tiles", avg, tiles);
    }
    println!(
        "  read overlap     {} parallel workers, sum of worker times",
        rt.threads()
    );
    println!("\noutput: {out:?}");
    ExitCode::SUCCESS
}

fn cmd_infer(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("infer needs a model path\n\n{USAGE}");
        return ExitCode::from(2);
    };
    let path = PathBuf::from(path);
    let max_tokens = flag(args, "--tokens", 32) as usize;
    let prompt = args
        .windows(2)
        .find(|w| w[0] == "--prompt")
        .map(|w| w[1].clone())
        .unwrap_or_else(|| "Hello".into());
    let draft_path = args
        .windows(2)
        .find(|w| w[0] == "--draft")
        .map(|w| PathBuf::from(&w[1]));
    let draft_tokens = flag(args, "--draft-tokens", 4) as usize;

    println!("stratum infer (storage-to-compute runtime)");
    // A draft model needs real RAM beside the target's pinned weights and
    // KV cache; shrink the target's pin budget to make room.
    let mut target_args: Vec<String> = args.to_vec();
    if draft_path.is_some() {
        let ram = flag(args, "--ram", system_ram_bytes() * 3 / 4);
        let reduced = ram.saturating_sub(1536 * 1024 * 1024);
        target_args = args
            .iter()
            .filter(|a| a != &"--ram")
            .cloned()
            .collect();
        target_args.push("--ram".into());
        target_args.push(reduced.to_string());
    }
    let mut rt = match open_runtime(&path, usize::MAX, &target_args) {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("model: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!("  model     {}", rt.model_summary());
    println!("  pinned    {}", rt.pin_summary());
    println!("  prompt    {prompt:?}");
    println!();

    let start = std::time::Instant::now();
    let raw = has_flag(args, "--raw");
    let generated = match (&draft_path, raw) {
        (Some(draft_path), _) => {
            let mut draft = match open_runtime(draft_path, usize::MAX, &target_args) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("draft model: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if raw {
                rt.generate_speculative_raw(&prompt, max_tokens, &mut draft, draft_tokens)
            } else {
                match (&mut rt, &mut draft) {
                    (architectures::AnyRuntime::Llama(t), architectures::AnyRuntime::Llama(d)) => t
                        .generate_speculative(&prompt, max_tokens, d, draft_tokens)
                        .map_err(|e| e.to_string()),
                    _ => Err("speculative decoding needs llama-architecture models".into()),
                }
            }
        }
        (None, true) => rt.generate_raw(&prompt, max_tokens),
        (None, false) => rt.generate(&prompt, max_tokens),
    };
    let out = match generated {
        Ok(out) => out,
        Err(e) => {
            eprintln!("inference failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let elapsed = start.elapsed().as_secs_f64();
    println!("{out}");
    println!();
    println!("  {max_tokens} tokens requested in {elapsed:.3}s");
    for line in rt.counters().to_string().lines() {
        println!("  {line}");
    }
    if std::env::var_os("STRATUM_ROUTE_STATS").is_some() {
        for (layer, hits) in rt.expert_hits().iter().enumerate() {
            for (expert, n) in hits.iter().enumerate() {
                if *n > 0 {
                    eprintln!("route {layer} {expert} {n}");
                }
            }
        }
    }
    if std::env::var_os("STRATUM_PHASE_STATS").is_some() {
        let (attn, moe, glue) = rt.phase_stats();
        eprintln!(
            "phase attn {:.1} ms, moe {:.1} ms, glue {:.1} ms",
            attn as f64 / 1000.0,
            moe as f64 / 1000.0,
            glue as f64 / 1000.0
        );
        let (moe_mv, moe_prep, attn_mv, moe_mv_pre) =
            architectures::qwen3_moe::sub_phase_stats();
        eprintln!(
            "sub-phase moe-matvec {:.1} ms (prefill {:.1} ms), moe-prep {:.1} ms, attn-matvec {:.1} ms",
            moe_mv as f64 / 1000.0,
            moe_mv_pre as f64 / 1000.0,
            moe_prep as f64 / 1000.0,
            attn_mv as f64 / 1000.0
        );
    }
    ExitCode::SUCCESS
}

fn cmd_generate(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else { eprintln!("generate needs a model path"); return ExitCode::from(2); };
    let path = PathBuf::from(path);
    let n_ctx = flag(args, "--ctx", 512) as usize;
    let max_tokens = flag(args, "--tokens", 16) as usize;
    let depth = flag(args, "--depth", 2) as usize;
    let prompt = args.windows(2).find(|w| w[0] == "--prompt").map(|w| w[1].clone()).unwrap_or_else(|| "Hello".into());
    // The file is instruction-tuned, so wrap the prompt in its chat template
    // unless the caller explicitly wants the raw text.
    let chat = !args.iter().any(|a| a == "--raw");

    println!("stratum generate");
    let tok = match tokenizer::Tokenizer::from_gguf(&path) {
        Ok(t) => t, Err(e) => { eprintln!("tokenizer: {e}"); return ExitCode::FAILURE; }
    };
    // --ram is a byte budget for the resident tier; 0 means stream everything.
    let ram_budget = flag(args, "--ram", 0);
    let m = match model::Model::open_with_ram(&path, n_ctx, depth, ram_budget) {
        Ok(m) => m, Err(e) => { eprintln!("model: {e}"); return ExitCode::FAILURE; }
    };
    let a = m.arch().clone();
    let mut cache = model::KvCache::new(&a, n_ctx);
    println!("  kv cache  {:.1} MiB for {} tokens", cache.bytes() as f64 / 1048576.0, n_ctx);
    println!("  prompt    {prompt:?}");
    println!();

    let ids = if chat { tok.chat_prompt(&prompt) } else { tok.encode(&prompt) };
    println!("  prompt ids {ids:?}");
    let mut pos = 0usize;
    let mut out_ids: Vec<usize> = Vec::new();

    // Prefill and decode are timed separately. They are not comparable:
    // prefill spreads one weight read across every prompt token, decode pays
    // a full read for each token. Averaging them hides which one is slow.
    let mut prefill = model::PassStats::default();
    let mut decode = model::PassStats::default();
    let eos = tok.eos();

    let t_all = std::time::Instant::now();

    // Prefill: feed the whole prompt, keep the logits from the last position.
    let mut last_logits: Vec<f32> = Vec::new();
    for &id in &ids {
        let (logits, st) = match m.forward(id, pos, &mut cache) {
            Ok(v) => v,
            Err(e) => { eprintln!("forward failed: {e}"); return ExitCode::FAILURE; }
        };
        accumulate(&mut prefill, &st);
        pos += 1;
        last_logits = logits;
    }
    let prefill_secs = t_all.elapsed().as_secs_f64();
    println!("  prefill   {} tokens in {:.2}s", ids.len(), prefill_secs);
    println!();

    // Decode: one forward pass per generated token.
    let mut stop_reason = "token limit";
    for _ in 0..max_tokens {
        if let Some(cap) = a.logit_softcap {
            for l in last_logits.iter_mut() { *l = math::softcap(*l, cap); }
        }
        let next = math::softmax(&mut last_logits, 0.8);

        if Some(next) == eos {
            stop_reason = "end of sequence";
            break;
        }
        out_ids.push(next);
        print!("{}", tok.decode(&[next]));
        use std::io::Write;
        let _ = std::io::stdout().flush();

        if out_ids.len() >= max_tokens { break; }

        let (logits, st) = match m.forward(next, pos, &mut cache) {
            Ok(v) => v,
            Err(e) => { eprintln!("forward failed: {e}"); return ExitCode::FAILURE; }
        };
        accumulate(&mut decode, &st);
        pos += 1;
        last_logits = logits;
    }

    println!();
    println!();
    println!("--- generation result ---");
    println!("  token ids     {out_ids:?}");
    println!("  decoded text  {:?}", tok.decode(&out_ids));
    println!("  stopped       {stop_reason}");
    println!();
    report("prefill", &prefill, ids.len());
    report("decode", &decode, out_ids.len());
    println!("  total wall    {:.2}s", t_all.elapsed().as_secs_f64());
    println!("-------------------------");
    ExitCode::SUCCESS
}

/// Add one forward pass into a running total.
fn accumulate(total: &mut model::PassStats, st: &model::PassStats) {
    total.bytes_read += st.bytes_read;
    total.read_time += st.read_time;
    total.wait_time += st.wait_time;
    total.compute_time += st.compute_time;
    total.wall += st.wall;
}

/// Print the I/O and compute breakdown for a phase.
///
/// The ratio that matters is wait versus wall: `wait` is time the CPU spent
/// blocked on storage, so a low wait share means prefetch is hiding the disk.
fn report(label: &str, st: &model::PassStats, tokens: usize) {
    if tokens == 0 || st.wall.is_zero() {
        println!("  {label:<12} no passes");
        return;
    }
    let wall = st.wall.as_secs_f64();
    let wait = st.wait_time.as_secs_f64();
    let compute = st.compute_time.as_secs_f64();
    println!("  {label:<12} {tokens} tokens, {wall:.2}s wall, {:.3} tok/s", tokens as f64 / wall);
    println!("  {:<12} {:.2} GiB read, {:.0} MB/s", "", st.bytes_read as f64 / 1073741824.0, st.mbps());
    println!("  {:<12} compute {:.2}s ({:.0}%)   waiting on disk {:.2}s ({:.0}%)",
        "", compute, 100.0 * compute / wall, wait, 100.0 * wait / wall);
}

/// Show how a RAM budget splits the model between resident and streamed
/// weights, and what that costs per token. Planning only: nothing is loaded.
fn cmd_tiers(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("tiers needs a model path");
        return ExitCode::from(2);
    };
    let g = match gguf::Gguf::open(&PathBuf::from(path)) {
        Ok(g) => g,
        Err(e) => { eprintln!("cannot open {path}: {e}"); return ExitCode::FAILURE; }
    };
    let budget_gib = flag(args, "--budget", 12);

    println!("stratum tiers");
    println!("  file          {path}");
    println!("  weights       {:.2} GiB in {} tensors",
        g.tensors.iter().map(|t| t.n_bytes).sum::<u64>() as f64 / 1073741824.0,
        g.tensors.len());
    println!();

    for gib in [0u64, 4, 8, 12, 16] {
        if gib > budget_gib {
            break;
        }
        let budget = gib * 1024 * 1024 * 1024;
        let (_, split) = tier::plan(&g, budget);
        let stream = split.stream_per_pass();
        println!("  budget {:>2} GiB   pinned {:>6.2} GiB   stream {:>6.2} GiB/pass   ~{:>5.1} s/token at 740 MB/s",
            gib,
            split.ram_bytes as f64 / 1073741824.0,
            stream as f64 / 1073741824.0,
            stream as f64 / 740_000_000.0);
    }
    println!();
    println!("  Bytes per token are a lower bound on time: compute adds to it.");
    ExitCode::SUCCESS
}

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
            gguf::Value::Array(items) => {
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
mod decode_pool;
