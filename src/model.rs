//! Transformer forward pass over the streaming pipeline.
//!
//! Architecture support is driven by GGUF metadata rather than hard-coded, so a
//! new model family is a new branch in [`Arch::from_gguf`] rather than a new
//! engine. Currently implemented: Gemma 4 (dense, hybrid sliding-window
//! attention, tied embeddings, shared K/V on global layers).
//!
//! The pass holds only three things in memory at any time: the current
//! activation vector, the KV cache, and the layer chunk being processed.

use crate::gguf::{Gguf, TensorType};
use crate::math;
use crate::pipeline::{Chunk, Pipeline, Step};
use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One attention layer's shape.
#[derive(Debug, Clone)]
pub struct LayerShape {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Q projection output width.
    pub q_dim: usize,
    /// K and V projection output width.
    pub kv_dim: usize,
    /// Attention output projection input width.
    pub o_in: usize,
    /// Sliding-window attention, with this many tokens of lookback.
    pub sliding_window: Option<usize>,
    pub rope_base: f32,
    pub rope_dims: usize,
    /// Global layers reuse K as V and carry no `attn_v` tensor.
    pub v_is_k: bool,
}

/// Architecture description assembled from GGUF metadata.
#[derive(Debug, Clone)]
pub struct Arch {
    pub name: String,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ff: usize,
    pub rms_eps: f32,
    pub logit_softcap: Option<f32>,
    pub layers: Vec<LayerShape>,
}

impl Arch {
    pub fn from_gguf(g: &Gguf) -> io::Result<Self> {
        let arch = g
            .meta_str("general.architecture")
            .unwrap_or("llama")
            .to_string();
        let arch_key = arch.clone();
        if arch != "gemma4" {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("architecture {arch} not implemented yet (supported: gemma4)"),
            ));
        }

        let key = |suffix: &str| format!("{arch_key}.{suffix}");
        let n_layers = g.meta_u64(&key("block_count")).unwrap_or(0) as usize;
        let n_embd = g.meta_u64(&key("embedding_length")).unwrap_or(0) as usize;
        let n_ff = g.meta_u64(&key("feed_forward_length")).unwrap_or(0) as usize;
        let rms_eps = g.meta_f32(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let n_heads = g.meta_u64(&key("attention.head_count")).unwrap_or(0);

        let kv_per_layer: Vec<u64> = g
            .meta_array(&key("attention.head_count_kv"))
            .map(|a| a.iter().filter_map(|v| v.as_u64()).collect())
            .unwrap_or_default();
        let swa_pattern: Vec<bool> = g
            .meta_array(&key("attention.sliding_window_pattern"))
            .map(|a| {
                a.iter()
                    .map(|v| matches!(v, crate::gguf::Value::Bool(true)))
                    .collect()
            })
            .unwrap_or_default();
        let sliding = g.meta_u64(&key("attention.sliding_window")).unwrap_or(1024) as usize;
        let key_len = g.meta_u64(&key("attention.key_length")).unwrap_or(0);
        let key_len_swa = g.meta_u64(&key("attention.key_length_swa")).unwrap_or(0);
        let val_len = g.meta_u64(&key("attention.value_length")).unwrap_or(0);
        let val_len_swa = g.meta_u64(&key("attention.value_length_swa")).unwrap_or(0);
        let rope_base = g.meta_f32(&key("rope.freq_base")).unwrap_or(1e6);
        let rope_base_swa = g.meta_f32(&key("rope.freq_base_swa")).unwrap_or(1e4);
        let rope_dims = g.meta_u64(&key("rope.dimension_count")).unwrap_or(0) as usize;
        let rope_dims_swa = g.meta_u64(&key("rope.dimension_count_swa")).unwrap_or(0) as usize;

        let n_vocab = g
            .tensor("token_embd.weight")
            .map(|t| t.dims.get(1).copied().unwrap_or(0))
            .unwrap_or(0) as usize;

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let is_swa = swa_pattern.get(i).copied().unwrap_or(false);
            let head_dim = if is_swa { key_len_swa } else { key_len } as usize;
            let val_dim = if is_swa { val_len_swa } else { val_len } as usize;
            let n_kv = kv_per_layer.get(i).copied().unwrap_or(1) as usize;
            let prefix = format!("blk.{i}.");
            let has_v = g.tensors.iter().any(|t| t.name == format!("{prefix}attn_v.weight"));
            layers.push(LayerShape {
                n_heads: n_heads as usize,
                n_kv_heads: n_kv,
                head_dim,
                q_dim: n_heads as usize * head_dim,
                kv_dim: n_kv * head_dim,
                o_in: n_heads as usize * val_dim,
                sliding_window: if is_swa { Some(sliding) } else { None },
                rope_base: if is_swa { rope_base_swa } else { rope_base },
                rope_dims: if is_swa { rope_dims_swa } else { rope_dims },
                v_is_k: !has_v,
            });
        }

        Ok(Self {
            name: arch,
            n_layers,
            n_embd,
            n_vocab,
            n_ff,
            rms_eps,
            logit_softcap: g.meta_f32(&key("final_logit_softcapping")),
            layers,
        })
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        self.layers
            .iter()
            .map(|l| 2 * l.kv_dim * 4)
            .sum()
    }
}

/// Per-layer key/value cache, resident in RAM and never streamed.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    lens: Vec<usize>,
    pub max_len: usize,
}

impl KvCache {
    pub fn new(arch: &Arch, max_len: usize) -> Self {
        let mut k = Vec::with_capacity(arch.n_layers);
        let mut v = Vec::with_capacity(arch.n_layers);
        for l in &arch.layers {
            k.push(vec![0f32; max_len * l.kv_dim]);
            v.push(vec![0f32; max_len * l.kv_dim]);
        }
        Self {
            k,
            v,
            lens: vec![0; arch.n_layers],
            max_len,
        }
    }

    pub fn clear(&mut self) {
        self.lens.iter_mut().for_each(|l| *l = 0);
    }

    pub fn len(&self, layer: usize) -> usize {
        self.lens[layer]
    }

    pub fn bytes(&self) -> usize {
        self.k.iter().map(|x| x.len() * 4).sum::<usize>()
            + self.v.iter().map(|x| x.len() * 4).sum::<usize>()
    }
}

/// Timing breakdown of one forward pass.
#[derive(Debug, Default, Clone)]
pub struct PassStats {
    pub bytes_read: u64,
    pub read_time: Duration,
    pub wait_time: Duration,
    pub compute_time: Duration,
    pub wall: Duration,
    pub logits_ready: bool,
}

impl PassStats {
    pub fn tok_per_sec(&self) -> f64 {
        if self.wall.is_zero() {
            0.0
        } else {
            1.0 / self.wall.as_secs_f64()
        }
    }

    pub fn mbps(&self) -> f64 {
        if self.read_time.is_zero() {
            0.0
        } else {
            self.bytes_read as f64 / self.read_time.as_secs_f64() / 1e6
        }
    }
}

/// Report the health of a step's activations.
///
/// A non-finite value means the fault happened in this step, not before it.
/// The magnitude is printed too: activations that grow or collapse towards
/// zero across layers point at a missing or wrongly applied scale.
fn probe(on: bool, label: &str, v: &[f32]) {
    if !on {
        return;
    }
    let mut bad = 0usize;
    let mut max = 0f32;
    for x in v {
        if !x.is_finite() {
            bad += 1;
        } else if x.abs() > max {
            max = x.abs();
        }
    }
    if bad > 0 {
        eprintln!("  TRACE {label:<10} NON-FINITE {bad}/{} values", v.len());
    } else if label == "embed" || label == "logits" || label.ends_with('0') || label.ends_with('5') {
        eprintln!("  TRACE {label:<10} ok  max|x| = {max:.4}");
    }
}

/// A model loaded for streaming inference.
pub struct Model {
    arch: Arch,
    threads: usize,
    pipeline: Pipeline,
    /// Small tensors kept resident: norms and scales, a few MB in total.
    resident: HashMap<String, Vec<f32>>,
    /// Byte length of every tensor, by index.
    sizes: Vec<usize>,
    names: Vec<String>,
    pub n_ctx: usize,
    /// Print a per-step activation trace. Used to locate numerical faults.
    pub trace: bool,
}

impl Model {
    pub fn open(path: &Path, n_ctx: usize, depth: usize) -> io::Result<Self> {
        Self::open_full(path, n_ctx, depth, 4, 0)
    }

    /// Open with an explicit RAM budget, in bytes, for the resident weight tier.
    /// Zero means everything streams, which is the slowest configuration.
    pub fn open_with_ram(
        path: &Path,
        n_ctx: usize,
        depth: usize,
        ram_budget: u64,
    ) -> io::Result<Self> {
        Self::open_full(path, n_ctx, depth, 4, ram_budget)
    }

    pub fn open_with_threads(path: &Path, n_ctx: usize, depth: usize, threads: usize) -> io::Result<Self> {
        Self::open_full(path, n_ctx, depth, threads, 0)
    }

    pub fn open_full(
        path: &Path,
        n_ctx: usize,
        depth: usize,
        threads: usize,
        ram_budget: u64,
    ) -> io::Result<Self> {
        let mut g = Gguf::open(path)?;
        let arch = Arch::from_gguf(&g)?;

        // Reject quantised weights early: the kernels decode f32/f16/bf16 only.
        for t in &g.tensors {
            if !matches!(t.dtype, TensorType::F32 | TensorType::F16 | TensorType::BF16) {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!(
                        "tensor {} is {}; this build handles F32/F16/BF16 weights only",
                        t.name,
                        t.dtype.name()
                    ),
                ));
            }
        }

        // Snapshot the tensor table so the file handle stays mutably borrowable
        // while we read the small tensors below.
        let table: Vec<crate::gguf::TensorInfo> = g.tensors.clone();

        // Small per-layer vectors are read once and kept, so the streaming pass
        // only moves the large matrices.
        let mut resident = HashMap::new();
        let mut steps: Vec<Step> = Vec::new();
        let mut total_resident = 0usize;

        let embed_idx = g.tensors.iter().position(|t| t.name == "token_embd.weight");
        if let Some(i) = embed_idx {
            steps.push(Step {
                label: "embed".into(),
                tensors: vec![i],
                bytes: g.tensors[i].n_bytes,
            });
        }

        for l in 0..arch.n_layers {
            let prefix = format!("blk.{l}.");
            let mut big = Vec::new();
            let mut bytes = 0u64;
            for (i, t) in table.iter().enumerate() {
                let Some(rest) = t.name.strip_prefix(&prefix) else {
                    continue;
                };
                let short = rest.trim_end_matches(".weight");
                let is_small = t.dims.len() == 1 || (t.dims.len() == 2 && t.dims[0] == 1);
                if is_small {
                    let mut raw = vec![0u8; t.n_bytes as usize];
                    g.read_tensor(t, &mut raw)?;
                    let mut vals = vec![0f32; t.elements() as usize];
                    math::decode(&raw, t.dtype, &mut vals);
                    total_resident += vals.len() * 4;
                    resident.insert(format!("blk.{l}.{short}"), vals);
                } else {
                    big.push(i);
                    bytes += t.n_bytes;
                }
            }
            if !big.is_empty() {
                steps.push(Step {
                    label: format!("blk.{l}"),
                    tensors: big,
                    bytes,
                });
            }
        }

        for (i, t) in table.iter().enumerate() {
            if t.name == "output_norm.weight" {
                let mut raw = vec![0u8; t.n_bytes as usize];
                g.read_tensor(t, &mut raw)?;
                let mut vals = vec![0f32; t.elements() as usize];
                math::decode(&raw, t.dtype, &mut vals);
                total_resident += vals.len() * 4;
                resident.insert("output_norm.weight".into(), vals);
                let _ = i;
            }
        }

        // Tied embeddings: the output projection is the embedding table again,
        // so it is streamed a second time at the end of the pass to produce
        // logits. Keeping it out of RAM is the whole point of the engine.
        if let Some(i) = table.iter().position(|t| t.name == "token_embd.weight") {
            steps.push(Step {
                label: "output".into(),
                tensors: vec![i],
                bytes: table[i].n_bytes,
            });
        }

        let sizes: Vec<usize> = table.iter().map(|t| t.n_bytes as usize).collect();
        let names: Vec<String> = table.iter().map(|t| t.name.clone()).collect();

        // Tier 1: hold as much of the model in RAM as the budget allows. Every
        // tensor pinned here costs no I/O for the rest of the run, which on
        // this hardware is the difference between 740 MB/s and 5100 MB/s.
        let ram = if ram_budget > 0 {
            let (_, split) = crate::tier::plan(&g, ram_budget);
            eprintln!(
                "  ram tier  {:.2} GiB pinned, {:.2} GiB streams per pass",
                split.ram_bytes as f64 / 1073741824.0,
                split.disk_bytes as f64 / 1073741824.0
            );
            Some(Arc::new(crate::tier::RamTier::load(
                path,
                &g,
                &crate::tier::plan(&g, ram_budget).0,
            )?))
        } else {
            None
        };

        let pipeline = Pipeline::with_tiers(path, steps, depth, ram)?;

        eprintln!(
            "  model     {}  {} layers, {} vocab, {} embd",
            arch.name, arch.n_layers, arch.n_vocab, arch.n_embd
        );
        eprintln!(
            "  resident  {:.1} MiB of norms and scales; everything else streams",
            total_resident as f64 / 1048576.0
        );

        Ok(Self {
            arch,
            threads: threads.max(1),
            pipeline,
            resident,
            sizes,
            names,
            n_ctx,
            trace: std::env::var_os("STRATUM_TRACE").is_some(),
        })
    }

    pub fn arch(&self) -> &Arch {
        &self.arch
    }

    fn resident(&self, name: &str) -> &[f32] {
        self.resident
            .get(name)
            .map(|v| v.as_slice())
            .unwrap_or_else(|| panic!("resident tensor {name} missing"))
    }

    /// Decode one token id into a probability distribution over the vocabulary.
    ///
    /// `cache` carries conversation state between calls; pass position 0 for a
    /// fresh context. Returns logits over the vocabulary.
    pub fn forward(&self, token: usize, pos: usize, cache: &mut KvCache) -> io::Result<(Vec<f32>, PassStats)> {
        let a = &self.arch;
        let mut x = vec![0f32; a.n_embd];
        let mut logits = vec![0f32; a.n_vocab];
        let mut stats = PassStats::default();

        // Scratch buffers reused across layers, sized to the largest use.
        let mut q = vec![0f32; a.layers.iter().map(|l| l.q_dim).max().unwrap_or(0)];
        let mut k = vec![0f32; a.layers.iter().map(|l| l.kv_dim).max().unwrap_or(0)];
        let mut v = vec![0f32; a.layers.iter().map(|l| l.kv_dim).max().unwrap_or(0)];
        let mut attn_out = vec![0f32; a.layers.iter().map(|l| l.o_in).max().unwrap_or(0)];
        let mut proj = vec![0f32; a.n_embd];
        let mut gate = vec![0f32; a.n_ff];
        let mut up = vec![0f32; a.n_ff];
        let mut scores = vec![0f32; self.n_ctx];

        let mut want_logits = false;
        let mut error: Option<io::Error> = None;
        // Normalised hidden state, finalised once every layer has run.
        let mut h_final: Vec<f32> = Vec::new();
        // Diagnostic: when true, report the first step whose values stop being
        // finite, and the magnitude of the activations along the way.
        let trace = self.trace;

        let result = self.pipeline.run(|chunk| {
            let t0 = Instant::now();
            let step = chunk.step.label.clone();

            if step == "embed" {
                let idx = chunk.step.tensors[0];
                let name = &self.names[idx];
                if name != "token_embd.weight" {
                    return Duration::ZERO;
                }
                // Only this token's embedding row is needed, not the whole
                // 1.9 GiB table.
                let raw = chunk.tensor(0, self.sizes[idx]);
                let start = token * a.n_embd * 2;
                if start + a.n_embd * 2 <= raw.len() {
                    let row = &raw[start..start + a.n_embd * 2];
                    // Gemma scales embeddings by sqrt(d_model).
                    let scale = (a.n_embd as f32).sqrt();
                    for (d, chunk) in x.iter_mut().zip(row.chunks_exact(2)) {
                        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                        *d = f32::from_bits((bits as u32) << 16) * scale;
                    }
                }
                probe(trace, "embed", &x);
            } else if let Some(layer) = step.strip_prefix("blk.").and_then(|s| s.parse::<usize>().ok()) {
                if let Err(e) = self.run_layer(chunk, layer, pos, cache, &mut x, &mut q, &mut k, &mut v, &mut attn_out, &mut proj, &mut gate, &mut up, &mut scores) {
                    error = Some(e);
                }
                probe(trace, &format!("blk.{layer}"), &x);
                // Norm now so the output step, which arrives later, can use it.
                let on = self.resident("output_norm.weight");
                h_final = x.clone();
                math::rms_norm(&mut h_final, on, a.rms_eps);
            } else if step == "output" {
                // logits[v] = dot(final_hidden, embedding_row[v])
                let idx = chunk.step.tensors[0];
                let raw = chunk.tensor(0, self.sizes[idx]);
                let h_norm = h_final.as_slice();
                let threads = self.threads;
                let row = a.n_embd * 2;
                let per = a.n_vocab.div_ceil(threads);
                std::thread::scope(|scope| {
                    for (t, slot) in logits.chunks_mut(per).enumerate() {
                        let base = t * per * row;
                        scope.spawn(move || {
                            for (v, o) in slot.iter_mut().enumerate() {
                                let start = base + v * row;
                                if start + row > raw.len() {
                                    break;
                                }
                                *o = math::dot_bf16(&raw[start..start + row], h_norm);
                            }
                        });
                    }
                });
                probe(trace, "logits", &logits);
                want_logits = true;
            }
            t0.elapsed()
        });

        match result {
            Ok(ps) => {
                stats.bytes_read = ps.bytes_read;
                stats.read_time = ps.read_time;
                stats.wait_time = ps.wait_time;
                stats.compute_time = ps.compute_time;
                stats.wall = ps.wall;
            }
            Err(e) => return Err(e),
        }
        if let Some(e) = error {
            return Err(e);
        }

        stats.logits_ready = want_logits;
        if !want_logits {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "no output step ran; logits were never produced",
            ));
        }
        Ok((logits, stats))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer(
        &self,
        chunk: &Chunk,
        layer: usize,
        pos: usize,
        cache: &mut KvCache,
        x: &mut [f32],
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
        attn_out: &mut [f32],
        proj: &mut [f32],
        gate: &mut [f32],
        up: &mut [f32],
        scores: &mut [f32],
    ) -> io::Result<()> {
        let a = &self.arch;
        let ls = &a.layers[layer];
        let n_embd = a.n_embd;

        let mut find = |suffix: &str| -> Option<(usize, usize)> {
            let full = format!("blk.{layer}.{suffix}.weight");
            chunk
                .step
                .tensors
                .iter()
                .enumerate()
                .find(|(_, ti)| self.names[**ti] == full)
                .map(|(ci, ti)| (ci, self.sizes[*ti]))
        };

        // --- attention ---
        let norm_w = self.resident(&format!("blk.{layer}.attn_norm")).to_vec();
        let mut h = x.to_vec();
        math::rms_norm(&mut h, &norm_w, a.rms_eps);

        if let Some((ci, len)) = find("attn_q") {
            math::matvec_bf16_mt(chunk.tensor(ci, len), &h, &mut q[..ls.q_dim], n_embd, self.threads);
        }
        if let Some((ci, len)) = find("attn_k") {
            math::matvec_bf16_mt(chunk.tensor(ci, len), &h, &mut k[..ls.kv_dim], n_embd, self.threads);
        }
        if ls.v_is_k {
            v[..ls.kv_dim].copy_from_slice(&k[..ls.kv_dim]);
        } else if let Some((ci, len)) = find("attn_v") {
            math::matvec_bf16_mt(chunk.tensor(ci, len), &h, &mut v[..ls.kv_dim], n_embd, self.threads);
        }

        // Per-head Q and K normalisation, then rotary embedding.
        let qn: Vec<f32> = self.resident(&format!("blk.{layer}.attn_q_norm")).to_vec();
        let kn: Vec<f32> = self.resident(&format!("blk.{layer}.attn_k_norm")).to_vec();
        for head in 0..ls.n_heads {
            let s = head * ls.head_dim;
            math::rms_norm(&mut q[s..s + ls.head_dim], &qn, a.rms_eps);
            math::rope(&mut q[s..s + ls.head_dim], pos, ls.rope_dims, ls.rope_base);
        }
        for head in 0..ls.n_kv_heads {
            let s = head * ls.head_dim;
            math::rms_norm(&mut k[s..s + ls.head_dim], &kn, a.rms_eps);
            math::rope(&mut k[s..s + ls.head_dim], pos, ls.rope_dims, ls.rope_base);
        }

        // Append to the resident KV cache.
        let at = cache.len(layer);
        if at < cache.max_len {
            cache.k[layer][at * ls.kv_dim..(at + 1) * ls.kv_dim].copy_from_slice(&k[..ls.kv_dim]);
            cache.v[layer][at * ls.kv_dim..(at + 1) * ls.kv_dim].copy_from_slice(&v[..ls.kv_dim]);
            cache.lens[layer] = at + 1;
        }
        let n_past = cache.len(layer);
        let start = match ls.sliding_window {
            Some(w) if n_past > w => n_past - w,
            _ => 0,
        };

        // Grouped-query attention.
        let kv_per_head = ls.n_heads / ls.n_kv_heads.max(1);
        for head in 0..ls.n_heads {
            let kv_head = head / kv_per_head.max(1);
            let qslice = &q[head * ls.head_dim..(head + 1) * ls.head_dim];
            let scale = 1.0 / (ls.head_dim as f32).sqrt();
            let n = n_past - start;
            for (i, sc) in scores[..n].iter_mut().enumerate() {
                let t = start + i;
                let kslice = &cache.k[layer]
                    [t * ls.kv_dim + kv_head * ls.head_dim..t * ls.kv_dim + (kv_head + 1) * ls.head_dim];
                *sc = math::dot(qslice, kslice) * scale;
            }
            math::softmax(&mut scores[..n], 1.0);
            let out = &mut attn_out[head * ls.head_dim..(head + 1) * ls.head_dim];
            for o in out.iter_mut() {
                *o = 0.0;
            }
            for (i, w) in scores[..n].iter().enumerate() {
                let t = start + i;
                let vslice = &cache.v[layer]
                    [t * ls.kv_dim + kv_head * ls.head_dim..t * ls.kv_dim + (kv_head + 1) * ls.head_dim];
                for (o, vv) in out.iter_mut().zip(vslice.iter()) {
                    *o += w * vv;
                }
            }
        }

        if let Some((ci, len)) = find("attn_output") {
            math::matvec_bf16_mt(chunk.tensor(ci, len), &attn_out[..ls.o_in], proj, ls.o_in, self.threads);
        }

        let pan = self.resident(&format!("blk.{layer}.post_attention_norm")).to_vec();
        math::rms_norm(proj, &pan, a.rms_eps);
        for (d, s) in x.iter_mut().zip(proj.iter()) {
            *d += s;
        }

        // --- feed forward ---
        let ffn_norm = self.resident(&format!("blk.{layer}.ffn_norm")).to_vec();
        let mut h = x.to_vec();
        math::rms_norm(&mut h, &ffn_norm, a.rms_eps);

        if let Some((ci, len)) = find("ffn_gate") {
            math::matvec_bf16_mt(chunk.tensor(ci, len), &h, gate, n_embd, self.threads);
        }
        if let Some((ci, len)) = find("ffn_up") {
            math::matvec_bf16_mt(chunk.tensor(ci, len), &h, up, n_embd, self.threads);
        }
        for (g, u) in gate.iter_mut().zip(up.iter()) {
            *g = math::gelu(*g) * u;
        }
        proj.iter_mut().for_each(|p| *p = 0.0);
        if let Some((ci, len)) = find("ffn_down") {
            math::matvec_bf16_mt(chunk.tensor(ci, len), gate, proj, a.n_ff, self.threads);
        }

        let pfn = self.resident(&format!("blk.{layer}.post_ffw_norm")).to_vec();
        math::rms_norm(proj, &pfn, a.rms_eps);
        let scale = self.resident(&format!("blk.{layer}.layer_output_scale"))[0];
        for (d, s) in x.iter_mut().zip(proj.iter()) {
            *d += s * scale;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_starts_empty() {
        let arch = Arch {
            name: "test".into(),
            n_layers: 2,
            n_embd: 8,
            n_vocab: 16,
            n_ff: 16,
            rms_eps: 1e-6,
            logit_softcap: None,
            layers: vec![
                LayerShape {
                    n_heads: 2,
                    n_kv_heads: 1,
                    head_dim: 4,
                    q_dim: 8,
                    kv_dim: 4,
                    o_in: 8,
                    sliding_window: Some(4),
                    rope_base: 1e4,
                    rope_dims: 4,
                    v_is_k: false,
                },
                LayerShape {
                    n_heads: 2,
                    n_kv_heads: 2,
                    head_dim: 4,
                    q_dim: 8,
                    kv_dim: 8,
                    o_in: 8,
                    sliding_window: None,
                    rope_base: 1e6,
                    rope_dims: 4,
                    v_is_k: true,
                },
            ],
        };
        let mut c = KvCache::new(&arch, 16);
        assert_eq!(c.len(0), 0);
        assert_eq!(c.len(1), 0);
        assert_eq!(c.bytes(), (16 * 4 + 16 * 8) * 2 * 4);
        c.lens[0] = 5;
        c.clear();
        assert_eq!(c.len(0), 0);
    }

    #[test]
    fn kv_bytes_per_token_sums_layers() {
        let arch = Arch {
            name: "t".into(),
            n_layers: 1,
            n_embd: 4,
            n_vocab: 4,
            n_ff: 4,
            rms_eps: 1e-6,
            logit_softcap: None,
            layers: vec![LayerShape {
                n_heads: 2,
                n_kv_heads: 1,
                head_dim: 4,
                q_dim: 8,
                kv_dim: 4,
                o_in: 8,
                sliding_window: None,
                rope_base: 1e4,
                rope_dims: 4,
                v_is_k: false,
            }],
        };
        assert_eq!(arch.kv_bytes_per_token(), 2 * 4 * 4);
    }

    #[test]
    fn pass_stats_rates() {
        let s = PassStats {
            bytes_read: 1_000_000_000,
            read_time: Duration::from_secs(2),
            wait_time: Duration::from_secs(1),
            compute_time: Duration::from_secs(1),
            wall: Duration::from_secs(4),
            logits_ready: true,
        };
        assert!((s.mbps() - 500.0).abs() < 1e-6);
        assert!((s.tok_per_sec() - 0.25).abs() < 1e-9);
    }
}
