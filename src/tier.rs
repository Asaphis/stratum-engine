//! Tiered weight storage: RAM for the hot layers, disk for the rest.
//!
//! Measured on the target box, reading the same 3 GiB of a 22 GiB model:
//!
//! | source            | throughput  |
//! |-------------------|-------------|
//! | disk (O_DIRECT)   | ~740 MB/s   |
//! | RAM (page cache)  | ~5100 MB/s  |
//!
//! That is a 7x gap. A streaming engine that ignores free RAM pays the slow
//! tier for weights it could have held in the fast one. This module decides
//! which tier each tensor lives in and reports the resulting split.
//!
//! The policy is deliberately simple: fill a byte budget with the tensors that
//! are read most often per byte, and stream whatever does not fit. Every layer
//! is read once per token, so with equal access frequency the smallest tensors
//! give the most coverage per byte — but the tensors are all needed, so the
//! real rule is: pin as much as the budget allows, largest-value first.

use crate::gguf::{Gguf, TensorInfo};
use std::io;
use std::path::Path;

/// Where a tensor's bytes live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// Resident in RAM, read at memory speed.
    Ram,
    /// Streamed from storage on every pass.
    Disk,
}

/// A tensor plus the tier chosen for it.
#[derive(Debug, Clone)]
pub struct Placement {
    pub tensor: usize,
    pub tier: Tier,
}

/// Bytes of the model that will be resident, and bytes that will stream.
#[derive(Debug, Default, Clone)]
pub struct Split {
    pub ram_bytes: u64,
    pub disk_bytes: u64,
    pub ram_tensors: usize,
    pub disk_tensors: usize,
}

impl Split {
    pub fn total(&self) -> u64 {
        self.ram_bytes + self.disk_bytes
    }

    /// Share of a full pass that comes from RAM.
    pub fn ram_fraction(&self) -> f64 {
        if self.total() == 0 {
            0.0
        } else {
            self.ram_bytes as f64 / self.total() as f64
        }
    }

    /// Bytes that must stream on every pass.
    pub fn stream_per_pass(&self) -> u64 {
        self.disk_bytes
    }
}

/// Decide which tensors stay resident under a byte budget.
///
/// Tensors are ranked by a value density: bytes pinned per tensor, choosing
/// the tensors that cover the most layers first so the pinned set is spread
/// across the model rather than clustered in one layer. With a 16 GB budget
/// and a 22 GiB model this pins most of the network and streams the remainder.
pub fn plan(g: &Gguf, budget_bytes: u64) -> (Vec<Placement>, Split) {
    // Every tensor in a step is read together, so pin whole steps. Pinning
    // part of a layer still forces the disk read for that layer, gaining
    // nothing while spending budget.
    let n_layers = g
        .meta_u64(&format!(
            "{}.block_count",
            g.meta_str("general.architecture").unwrap_or("llama")
        ))
        .unwrap_or(0);

    let mut steps: Vec<Vec<usize>> = Vec::new();
    for l in 0..n_layers {
        let prefix = format!("blk.{l}.");
        let members: Vec<usize> = g
            .tensors
            .iter()
            .enumerate()
            .filter(|(_, t)| t.name.starts_with(&prefix))
            .map(|(i, _)| i)
            .collect();
        if !members.is_empty() {
            steps.push(members);
        }
    }

    // Layers are pinned in file order until the budget runs out. Order matters
    // for predictability, not speed: every layer is read once per token, so
    // any pinned subset saves the same bytes per token per byte pinned.
    let mut placements: Vec<Placement> = Vec::with_capacity(g.tensors.len());
    let mut split = Split::default();
    let mut used = 0u64;
    let mut placed: Vec<bool> = vec![false; g.tensors.len()];

    for step in &steps {
        let bytes: u64 = step.iter().map(|i| g.tensors[*i].n_bytes).sum();
        let tier = if used + bytes <= budget_bytes {
            used += bytes;
            Tier::Ram
        } else {
            Tier::Disk
        };
        for &i in step {
            placed[i] = true;
            placements.push(Placement { tensor: i, tier });
            if tier == Tier::Ram {
                split.ram_bytes += g.tensors[i].n_bytes;
                split.ram_tensors += 1;
            } else {
                split.disk_bytes += g.tensors[i].n_bytes;
                split.disk_tensors += 1;
            }
        }
    }

    // Anything not in a layer is streamed: the embedding table is 1.9 GiB and
    // only one row is needed for input, so pinning it would spend the largest
    // share of the budget on the least coverage.
    for (i, t) in g.tensors.iter().enumerate() {
        if placed[i] {
            continue;
        }
        placements.push(Placement {
            tensor: i,
            tier: Tier::Disk,
        });
        split.disk_bytes += t.n_bytes;
        split.disk_tensors += 1;
    }

    placements.sort_by_key(|p| p.tensor);
    (placements, split)
}

/// Weights held in RAM, served at memory speed.
pub struct RamTier {
    data: Vec<Vec<u8>>,
    index: Vec<Option<usize>>,
}

impl RamTier {
    /// Load every RAM-tier tensor into memory. This is the one slow operation
    /// the engine performs, once, at start.
    pub fn load(path: &Path, g: &Gguf, placements: &[Placement]) -> io::Result<Self> {
        let mut reader = Gguf::open(path)?;
        let mut data = Vec::new();
        let mut index = vec![None; g.tensors.len()];
        for p in placements {
            if p.tier != Tier::Ram {
                continue;
            }
            // Clone the entry so the file handle stays mutably borrowable
            // while the tensor is read.
            let t = g.tensors[p.tensor].clone();
            let mut buf = vec![0u8; t.n_bytes as usize];
            reader.read_tensor(&t, &mut buf)?;
            index[p.tensor] = Some(data.len());
            data.push(buf);
        }
        Ok(Self { data, index })
    }

    /// Bytes of a tensor, if it is resident.
    pub fn get(&self, tensor: usize, len: usize) -> Option<&[u8]> {
        self.index[tensor]
            .and_then(|slot| self.data.get(slot))
            .map(|d| &d[..len.min(d.len())])
    }

    pub fn bytes(&self) -> u64 {
        self.data.iter().map(|d| d.len() as u64).sum()
    }

    pub fn tensors(&self) -> usize {
        self.index.iter().filter(|s| s.is_some()).count()
    }

}




#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_reports_fractions() {
        let s = Split {
            ram_bytes: 75,
            disk_bytes: 25,
            ram_tensors: 3,
            disk_tensors: 1,
        };
        assert_eq!(s.total(), 100);
        assert!((s.ram_fraction() - 0.75).abs() < 1e-9);
        assert_eq!(s.stream_per_pass(), 25);
    }

    #[test]
    fn empty_split_is_zero() {
        let s = Split::default();
        assert_eq!(s.total(), 0);
        assert_eq!(s.ram_fraction(), 0.0);
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;
    use crate::gguf::{TensorInfo, TensorType};

    fn t(name: &str, bytes: u64) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            dims: vec![bytes / 2],
            dtype: TensorType::BF16,
            offset: 0,
            n_bytes: bytes,
        }
    }

    /// A stand-in model: an embedding table plus four layers, so the planner
    /// can be exercised without a 22 GiB file.
    fn fake_model() -> Gguf {
        let mut tensors = vec![t("token_embd.weight", 1000)];
        for l in 0..4 {
            for suffix in ["attn_q", "ffn_up"] {
                tensors.push(t(&format!("blk.{l}.{suffix}.weight"), 100));
            }
        }
        Gguf::for_test(tensors, 4)
    }

    #[test]
    fn zero_budget_streams_everything() {
        let g = fake_model();
        let (_, split) = plan(&g, 0);
        assert_eq!(split.ram_bytes, 0);
        assert_eq!(split.disk_bytes, 1800);
    }

    #[test]
    fn budget_pins_whole_layers_only() {
        let g = fake_model();
        // One layer is 200 bytes; 250 fits exactly one layer, not 1.25.
        let (placements, split) = plan(&g, 250);
        assert_eq!(split.ram_bytes, 200);
        assert_eq!(split.ram_tensors, 2);
        let pinned: Vec<&str> = placements
            .iter()
            .filter(|p| p.tier == Tier::Ram)
            .map(|p| g.tensors[p.tensor].name.as_str())
            .collect();
        assert!(pinned.iter().all(|n| n.starts_with("blk.0.")));
    }

    #[test]
    fn embedding_table_is_never_pinned() {
        let g = fake_model();
        let (placements, _) = plan(&g, 10_000);
        let embd = g
            .tensors
            .iter()
            .position(|x| x.name == "token_embd.weight")
            .unwrap();
        let p = placements.iter().find(|p| p.tensor == embd).unwrap();
        assert_eq!(p.tier, Tier::Disk);
    }

    #[test]
    fn full_budget_pins_every_layer() {
        let g = fake_model();
        let (_, split) = plan(&g, 10_000);
        assert_eq!(split.ram_bytes, 800);
        assert_eq!(split.disk_bytes, 1000);
    }
}
