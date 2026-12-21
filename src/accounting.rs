//! Memory accounting and performance counters for the new runtime.
//!
//! Every byte the storage-to-compute path owns lives in exactly one named
//! category here: the weight pool's declared bound, the KV state, the
//! activation and scratch vectors of one forward pass, and the parsed
//! metadata. The report is computed from the model geometry and the pool
//! configuration, never measured after the fact, so it is a budget the
//! runtime is held to rather than an observation.
//!
//! The counters next to it measure the same path while it runs: tiles,
//! bytes actually read, time waiting on storage versus time in compute,
//! and prefill and decode latency kept separate because they are not
//! comparable (prefill spreads one weight read across every prompt token;
//! decode pays a full read per token).

use std::fmt;

/// The runtime's entire memory footprint, by category.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryReport {
    /// The pool's whole possible footprint: `slot_count * slot_capacity`,
    /// allocated once at open and never grown.
    pub weight_pool_bytes: u64,
    /// Per-layer key and value slots for the effective context: f32,
    /// two tensors per layer.
    pub kv_state_bytes: u64,
    /// Scratch and activations of one forward pass: the largest matvec
    /// input and output vectors plus the attention working set.
    pub activation_bytes: u64,
    /// Parsed metadata held for the model's lifetime: the tensor table.
    pub metadata_bytes: u64,
}

impl MemoryReport {
    /// Sum of every category: the runtime's declared upper bound.
    pub fn total(&self) -> u64 {
        self.weight_pool_bytes
            .checked_add(self.kv_state_bytes)
            .and_then(|v| v.checked_add(self.activation_bytes))
            .and_then(|v| v.checked_add(self.metadata_bytes))
            .expect("memory report overflows u64")
    }
}

impl fmt::Display for MemoryReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mib = |b: u64| b as f64 / 1_048_576.0;
        writeln!(f, "weight pool   {:>10.2} MiB", mib(self.weight_pool_bytes))?;
        writeln!(f, "kv state      {:>10.2} MiB", mib(self.kv_state_bytes))?;
        writeln!(f, "activations   {:>10.2} MiB", mib(self.activation_bytes))?;
        writeln!(f, "metadata      {:>10.2} MiB", mib(self.metadata_bytes))?;
        write!(f, "total         {:>10.2} MiB", mib(self.total()))
    }
}

/// What one matvec through the planned path did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MatVecStats {
    /// Tiles the planner produced for the operation.
    pub tiles: u64,
    /// Weight bytes actually read from storage.
    pub bytes_read: u64,
    /// Time the reads took, in microseconds.
    pub storage_us: u64,
    /// Time the compute endpoint took, in microseconds.
    pub compute_us: u64,
}

/// Accumulated measurements of the new end-to-end path.
///
/// Prefill and decode are timed separately and never merged: a decode step
/// reads every weight once per token, prefill reads them once for the whole
/// prompt, so their bytes-per-token and latency tell different stories.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PerfCounters {
    /// Matvecs completed.
    pub matvecs: u64,
    /// Tiles executed across all matvecs.
    pub tiles: u64,
    /// Weight bytes read across all matvecs.
    pub bytes_read: u64,
    /// Total time reads took, in microseconds.
    pub storage_us: u64,
    /// Total time the compute endpoint took, in microseconds.
    pub compute_us: u64,
    /// Forward passes counted as prefill (prompt positions).
    pub prefill_tokens: u64,
    /// Forward passes counted as decode (generated positions).
    pub decode_tokens: u64,
    /// Wall time spent in prefill forwards, in microseconds.
    pub prefill_us: u64,
    /// Wall time spent in decode forwards, in microseconds.
    pub decode_us: u64,
    /// Bytes served from pinned (page-cache) weights.
    pub pinned_read_bytes: u64,
    /// Bytes served from streamed (storage) weights.
    pub streamed_read_bytes: u64,
    /// Speculative-decoding verify passes (one batched target pass each).
    pub spec_verify_passes: u64,
    /// Draft tokens proposed across all verify passes.
    pub spec_proposed: u64,
    /// Draft tokens the target agreed with.
    pub spec_accepted: u64,
}

impl PerfCounters {
    /// Merge one matvec's stats into the totals.
    pub fn add_matvec(&mut self, s: &MatVecStats) {
        self.matvecs += 1;
        self.tiles += s.tiles;
        self.bytes_read += s.bytes_read;
        self.storage_us += s.storage_us;
        self.compute_us += s.compute_us;
    }

    /// Merge one matvec's stats, attributing its bytes to the source class
    /// it was served from: page-cache-pinned weights or streamed weights.
    pub fn add_matvec_from(&mut self, s: &MatVecStats, pinned: bool) {
        self.add_matvec(s);
        if pinned {
            self.pinned_read_bytes += s.bytes_read;
        } else {
            self.streamed_read_bytes += s.bytes_read;
        }
    }

    /// Account one inline (calling-thread) matvec whose tiles are known.
    pub fn add_inline_matvec(&mut self, tiles: u64, bytes: u64, pinned: bool) {
        self.matvecs += 1;
        self.tiles += tiles;
        self.bytes_read += bytes;
        if pinned {
            self.pinned_read_bytes += bytes;
        } else {
            self.streamed_read_bytes += bytes;
        }
    }

    /// Weight bytes read per decode token so far; 0.0 before any decode.
    pub fn bytes_per_decode_token(&self) -> f64 {
        if self.decode_tokens == 0 {
            0.0
        } else {
            self.bytes_read as f64 / self.decode_tokens as f64
        }
    }

    /// Generated tokens per second of decode wall time; 0.0 before any decode.
    pub fn decode_tokens_per_second(&self) -> f64 {
        if self.decode_us == 0 {
            0.0
        } else {
            self.decode_tokens as f64 * 1_000_000.0 / self.decode_us as f64
        }
    }

    /// Share of matvec time spent waiting on storage, in [0, 1].
    pub fn storage_share(&self) -> f64 {
        let total = self.storage_us + self.compute_us;
        if total == 0 {
            0.0
        } else {
            self.storage_us as f64 / total as f64
        }
    }
}

impl fmt::Display for PerfCounters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "matvecs          {}", self.matvecs)?;
        writeln!(f, "tiles            {}", self.tiles)?;
        writeln!(f, "bytes read       {}", self.bytes_read)?;
        writeln!(
            f,
            "  from pinned RAM {:.0}",
            self.pinned_read_bytes
        )?;
        writeln!(
            f,
            "  from storage     {:.0}",
            self.streamed_read_bytes
        )?;
        writeln!(f, "storage time     {:.2} ms", self.storage_us as f64 / 1000.0)?;
        writeln!(f, "compute time     {:.2} ms", self.compute_us as f64 / 1000.0)?;
        writeln!(f, "storage share    {:.1}%", self.storage_share() * 100.0)?;
        writeln!(f, "prefill          {} tokens in {:.2} ms", self.prefill_tokens, self.prefill_us as f64 / 1000.0)?;
        writeln!(f, "decode           {} tokens in {:.2} ms", self.decode_tokens, self.decode_us as f64 / 1000.0)?;
        writeln!(f, "bytes/token      {:.0}", self.bytes_per_decode_token())?;
        write!(f, "decode speed     {:.2} tok/s", self.decode_tokens_per_second())?;
        if self.spec_verify_passes > 0 {
            write!(
                f,
                "\nspeculative      {} verify passes, {}/{} drafts accepted ({:.2} tok/verify)",
                self.spec_verify_passes,
                self.spec_accepted,
                self.spec_proposed,
                self.spec_accepted as f64 / self.spec_verify_passes as f64
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_totals_every_category() {
        let r = MemoryReport {
            weight_pool_bytes: 8192,
            kv_state_bytes: 4096,
            activation_bytes: 1024,
            metadata_bytes: 512,
        };
        assert_eq!(r.total(), 13_824);
    }

    #[test]
    fn counters_accumulate_and_derive() {
        let mut c = PerfCounters::default();
        c.add_matvec(&MatVecStats {
            tiles: 4,
            bytes_read: 16_384,
            storage_us: 100,
            compute_us: 50,
        });
        c.add_matvec(&MatVecStats {
            tiles: 2,
            bytes_read: 8192,
            storage_us: 300,
            compute_us: 50,
        });
        assert_eq!(c.matvecs, 2);
        assert_eq!(c.tiles, 6);
        assert_eq!(c.bytes_read, 24_576);
        assert!((c.storage_share() - 0.8).abs() < 1e-9);

        c.decode_tokens = 3;
        c.decode_us = 1_500_000;
        assert!((c.bytes_per_decode_token() - 8192.0).abs() < 1e-9);
        assert!((c.decode_tokens_per_second() - 2.0).abs() < 1e-9);
    }

    #[test]
    fn derived_rates_are_zero_before_work() {
        let c = PerfCounters::default();
        assert_eq!(c.bytes_per_decode_token(), 0.0);
        assert_eq!(c.decode_tokens_per_second(), 0.0);
        assert_eq!(c.storage_share(), 0.0);
    }
}
