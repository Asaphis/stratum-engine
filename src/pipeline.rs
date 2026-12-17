//! Layer-streaming pipeline.
//!
//! The engine never holds the model in RAM. It walks the layer list in order
//! and, for each step, reads only the tensors that step needs from storage into
//! a small fixed buffer. A background thread reads ahead so the compute thread
//! finds the next layer's bytes already in memory.
//!
//! Two things matter and are both measured by [`Pipeline::stats`]:
//!   * **bytes read per step** — the cost of a token, and
//!   * **time the compute thread spent waiting on I/O** — ideally near zero.

use crate::gguf::{Gguf, TensorInfo};
use crate::tier::RamTier;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// What a single pipeline step needs from storage.
#[derive(Debug, Clone)]
pub struct Step {
    pub label: String,
    pub tensors: Vec<usize>,
    pub bytes: u64,
}

/// A unit of work handed to the compute thread.
pub struct Chunk {
    pub step: Step,
    /// Raw bytes of the disk-tier tensors, laid out back to back.
    pub data: Vec<u8>,
    /// Byte offset of each disk-tier tensor within `data`.
    pub offsets: Vec<usize>,
    /// For each tensor in the step: `Some(off)` if it streamed, `None` if it
    /// is served from the RAM tier.
    pub slots: Vec<Option<usize>>,
    /// Weights resident in RAM, shared across every chunk.
    pub ram: Option<Arc<RamTier>>,
    /// How long the reader spent fetching this chunk.
    pub read_time: Duration,
}

impl Chunk {
    /// Raw bytes of the i-th tensor in this step, from whichever tier holds it.
    pub fn tensor(&self, i: usize, len: usize) -> &[u8] {
        match self.slots[i] {
            Some(off) => &self.data[off..off + len],
            None => self
                .ram
                .as_ref()
                .and_then(|r| r.get(self.step.tensors[i], len))
                .expect("tensor is neither in the chunk nor in the RAM tier"),
        }
    }
}

/// Collects the tensors belonging to one transformer layer.
pub fn layer_step(g: &Gguf, layer: usize) -> Option<Step> {
    let prefix = format!("blk.{layer}.");
    let mut tensors = Vec::new();
    let mut bytes = 0u64;
    for (i, t) in g.tensors.iter().enumerate() {
        if t.name.starts_with(&prefix) {
            tensors.push(i);
            bytes += t.n_bytes;
        }
    }
    if tensors.is_empty() {
        return None;
    }
    Some(Step {
        label: format!("blk.{layer}"),
        tensors,
        bytes,
    })
}

/// Every layer step in order, plus the embedding and output steps.
pub fn all_steps(g: &Gguf) -> Vec<Step> {
    let mut steps = Vec::new();

    let embed: Vec<usize> = g
        .tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| t.name == "token_embd.weight")
        .map(|(i, _)| i)
        .collect();
    if !embed.is_empty() {
        let bytes = embed.iter().map(|i| g.tensors[*i].n_bytes).sum();
        steps.push(Step {
            label: "embed".into(),
            tensors: embed,
            bytes,
        });
    }

    let n_layers = g
        .meta_u64(&format!(
            "{}.block_count",
            g.meta_str("general.architecture").unwrap_or("llama")
        ))
        .unwrap_or(0);
    for l in 0..n_layers {
        if let Some(s) = layer_step(g, l as usize) {
            steps.push(s);
        }
    }

    let tail: Vec<usize> = g
        .tensors
        .iter()
        .enumerate()
        .filter(|(_, t)| t.name == "output_norm.weight" || t.name == "output.weight")
        .map(|(i, _)| i)
        .collect();
    if !tail.is_empty() {
        let bytes = tail.iter().map(|i| g.tensors[*i].n_bytes).sum();
        steps.push(Step {
            label: "output".into(),
            tensors: tail,
            bytes,
        });
    }
    steps
}

/// Counters that tell us whether the design is working.
#[derive(Debug, Default, Clone)]
pub struct Stats {
    pub steps: usize,
    pub bytes_read: u64,
    pub read_time: Duration,
    /// Time the consumer blocked waiting for the reader.
    pub wait_time: Duration,
    /// Time the consumer spent doing its own work.
    pub compute_time: Duration,
    pub wall: Duration,
}

impl Stats {
    pub fn bytes_per_step(&self) -> u64 {
        if self.steps == 0 {
            0
        } else {
            self.bytes_read / self.steps as u64
        }
    }

    /// Fraction of wall time the consumer spent blocked on I/O.
    pub fn wait_fraction(&self) -> f64 {
        if self.wall.is_zero() {
            0.0
        } else {
            self.wait_time.as_secs_f64() / self.wall.as_secs_f64()
        }
    }

    pub fn effective_mbps(&self) -> f64 {
        if self.read_time.is_zero() {
            0.0
        } else {
            self.bytes_read as f64 / self.read_time.as_secs_f64() / 1_000_000.0
        }
    }
}

/// A prefetching reader over a GGUF file.
pub struct Pipeline {
    path: PathBuf,
    steps: Vec<Step>,
    /// Tensors resolved once, shared with the reader thread.
    infos: Arc<Vec<TensorInfo>>,
    depth: usize,
    /// Per tensor: `true` if it lives in RAM and must not be streamed.
    pinned: Arc<Vec<bool>>,
    ram: Option<Arc<RamTier>>,
}

impl Pipeline {
    pub fn new(path: &Path, steps: Vec<Step>, depth: usize) -> io::Result<Self> {
        Self::with_tiers(path, steps, depth, None)
    }

    /// Build a pipeline whose RAM tier already holds `ram`.
    pub fn with_tiers(
        path: &Path,
        steps: Vec<Step>,
        depth: usize,
        ram: Option<Arc<RamTier>>,
    ) -> io::Result<Self> {
        let g = Gguf::open(path)?;
        let infos = Arc::new(g.tensors.clone());
        let mut pinned = vec![false; infos.len()];
        if let Some(r) = &ram {
            for (i, p) in pinned.iter_mut().enumerate() {
                *p = r.get(i, 0).is_some();
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            steps,
            infos,
            depth: depth.max(1),
            pinned: Arc::new(pinned),
            ram,
        })
    }

    pub fn steps(&self) -> &[Step] {
        &self.steps
    }

    /// Stream every step once, in order, with a background reader.
    ///
    /// Tensors held in the RAM tier are skipped by the reader, so they cost no
    /// I/O at all. `compute` receives each chunk and returns how long it worked
    /// on it; time spent waiting for a chunk is recorded separately, which is
    /// the number that shows whether overlap actually happened.
    pub fn run<F>(&self, mut compute: F) -> io::Result<Stats>
    where
        F: FnMut(&Chunk) -> Duration,
    {
        let (tx, rx): (SyncSender<io::Result<Chunk>>, Receiver<io::Result<Chunk>>) =
            mpsc::sync_channel(self.depth);
        let path = self.path.clone();
        let steps = self.steps.clone();
        let infos = Arc::clone(&self.infos);
        let pinned = Arc::clone(&self.pinned);
        let ram = self.ram.clone();

        let reader: JoinHandle<()> = thread::spawn(move || {
            let mut g = match Gguf::open(&path) {
                Ok(g) => g,
                Err(e) => {
                    let _ = tx.send(Err(e));
                    return;
                }
            };
            for step in steps {
                let t0 = Instant::now();
                // Only the disk-tier tensors are fetched.
                let disk: Vec<usize> = step
                    .tensors
                    .iter()
                    .copied()
                    .filter(|i| !pinned[*i])
                    .collect();
                let total: usize = disk.iter().map(|i| infos[*i].n_bytes as usize).sum();
                let mut data = vec![0u8; total];
                let mut at = 0usize;
                let mut offsets = vec![0usize; step.tensors.len()];
                let mut failed = None;
                for &ti in &disk {
                    let info = &infos[ti];
                    let n = info.n_bytes as usize;
                    // Map the file position back to its slot in the step.
                    if let Some(pos) = step.tensors.iter().position(|x| *x == ti) {
                        offsets[pos] = at;
                    }
                    if let Err(e) = g.read_tensor(info, &mut data[at..at + n]) {
                        failed = Some(e);
                        break;
                    }
                    at += n;
                }
                let slots: Vec<Option<usize>> = step
                    .tensors
                    .iter()
                    .enumerate()
                    .map(|(pos, ti)| if pinned[*ti] { None } else { Some(offsets[pos]) })
                    .collect();
                let read_time = t0.elapsed();
                let msg = match failed {
                    Some(e) => Err(e),
                    None => Ok(Chunk {
                        step: step.clone(),
                        data,
                        offsets,
                        slots,
                        ram: ram.clone(),
                        read_time,
                    }),
                };
                if tx.send(msg).is_err() {
                    return;
                }
            }
        });

        let wall_start = Instant::now();
        let mut stats = Stats::default();
        let mut waited = Duration::ZERO;
        for _ in 0..self.steps.len() {
            let w0 = Instant::now();
            let msg = rx.recv();
            waited += w0.elapsed();
            let chunk = match msg {
                Ok(Ok(c)) => c,
                Ok(Err(e)) => return Err(e),
                Err(_) => break,
            };
            stats.bytes_read += chunk.data.len() as u64;
            stats.read_time += chunk.read_time;
            stats.steps += 1;
            stats.compute_time += compute(&chunk);
        }
        drop(rx);
        let _ = reader.join();

        stats.wait_time = waited;
        stats.wall = wall_start.elapsed();
        Ok(stats)
    }

    /// Bytes one full pass over every step reads from disk. With a RAM tier
    /// this is less than the model size: the pinned tensors cost nothing.
    pub fn bytes_per_pass(&self) -> u64 {
        self.steps
            .iter()
            .map(|s| {
                s.tensors
                    .iter()
                    .filter(|i| !self.pinned[**i])
                    .map(|i| self.infos[*i].n_bytes)
                    .sum::<u64>()
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_step(name: &str, bytes: u64) -> Step {
        Step {
            label: name.into(),
            tensors: vec![],
            bytes,
        }
    }

    #[test]
    fn stats_average_and_fraction() {
        let s = Stats {
            steps: 4,
            bytes_read: 400,
            read_time: Duration::from_millis(100),
            wait_time: Duration::from_millis(250),
            compute_time: Duration::from_millis(750),
            wall: Duration::from_millis(1000),
        };
        assert_eq!(s.bytes_per_step(), 100);
        assert!((s.wait_fraction() - 0.25).abs() < 1e-9);
        assert!((s.effective_mbps() - 0.004).abs() < 1e-9);
    }

    #[test]
    fn stats_handle_empty() {
        let s = Stats::default();
        assert_eq!(s.bytes_per_step(), 0);
        assert_eq!(s.wait_fraction(), 0.0);
        assert_eq!(s.effective_mbps(), 0.0);
    }

    #[test]
    fn step_labels_are_ordered() {
        let steps = vec![fake_step("embed", 1), fake_step("blk.0", 2)];
        let total: u64 = steps.iter().map(|s| s.bytes).sum();
        assert_eq!(total, 3);
        assert_eq!(steps[0].label, "embed");
    }
}
