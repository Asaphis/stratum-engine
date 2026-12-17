//! Storage benchmark: the number every design decision depends on.
//!
//! Tokens per second is bounded by bytes read per token divided by storage
//! throughput. This measures the denominator, with the page cache bypassed,
//! so the figure is what the engine will actually see at run time.

use crate::io::{AlignedBuf, DirectFile};
use std::path::Path;
use std::time::Instant;

pub struct BenchResult {
    pub sequential_mbps: f64,
    pub random_mbps: f64,
    pub p99_read_ms: f64,
    pub bytes_sequential: u64,
    pub bytes_random: u64,
}

impl BenchResult {
    /// Tokens per second if a token needs `bytes` of weights from storage.
    pub fn tokens_per_sec(&self, bytes_per_token: u64) -> f64 {
        if bytes_per_token == 0 {
            return 0.0;
        }
        (self.sequential_mbps * 1_000_000.0) / bytes_per_token as f64
    }
}

/// Measure cold sequential throughput, cold random throughput, and per-read
/// latency on `path`.
pub fn run(path: &Path, seq_bytes: u64, block: usize) -> std::io::Result<BenchResult> {
    let f = DirectFile::open(path)?;
    let total = f.len();
    if total < block as u64 * 4 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "file too small to benchmark",
        ));
    }

    let mut buf = AlignedBuf::new(block)?;
    let seq_bytes = seq_bytes.min(total / 2);

    // Sequential: one long stream, the shape a layer prefetch takes.
    let t0 = Instant::now();
    let mut done = 0u64;
    while done < seq_bytes {
        f.read_at(done, &mut buf.as_mut_slice()[..block])?;
        done += block as u64;
    }
    let seq_secs = t0.elapsed().as_secs_f64();

    // Random: scattered blocks, the shape a scattered expert fetch takes.
    // A fixed stride keeps this reproducible across runs.
    let mut latencies: Vec<f64> = Vec::new();
    let random_blocks = 256u64;
    let stride = (total / (random_blocks + 1)).max(block as u64) / ALIGN_U64 * ALIGN_U64;
    let t1 = Instant::now();
    let mut rdone = 0u64;
    for i in 0..random_blocks {
        let off = ((i * stride) % (total - block as u64)) / ALIGN_U64 * ALIGN_U64;
        let r = Instant::now();
        f.read_at(off, &mut buf.as_mut_slice()[..block])?;
        latencies.push(r.elapsed().as_secs_f64() * 1000.0);
        rdone += block as u64;
    }
    let rnd_secs = t1.elapsed().as_secs_f64();

    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p99 = latencies
        .get((latencies.len() as f64 * 0.99) as usize)
        .copied()
        .unwrap_or(0.0);

    Ok(BenchResult {
        sequential_mbps: (done as f64 / seq_secs) / 1_000_000.0,
        random_mbps: (rdone as f64 / rnd_secs) / 1_000_000.0,
        p99_read_ms: p99,
        bytes_sequential: done,
        bytes_random: rdone,
    })
}

const ALIGN_U64: u64 = crate::io::ALIGN as u64;
