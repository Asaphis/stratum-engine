//! Stratum — storage-first LLM inference.
//!
//! The engine treats storage as the memory that holds the model, and RAM as a
//! small working buffer. A generated token costs the bytes of weights it must
//! read, so the design goal is to minimise bytes read per token and to keep
//! compute and I/O overlapped so neither waits.

mod bench;
mod io;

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
