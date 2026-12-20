//! The llama model family on the storage-to-compute runtime.
//!
//! This is the first real model graph driven entirely through the new
//! architecture: every weight matvec goes planner → pool lease → ranged read
//! → compute endpoint → release, exactly as the synthetic slice proved, and
//! the graph itself only orchestrates. Norms and biases are read whole
//! through the same source; the KV cache lives under its own explicit
//! allocation, bounded by the model's context length.

use crate::accounting::{MemoryReport, PerfCounters};
use crate::executor::{
    run_matvec_batch_stats_parallel, run_matvec_stats_parallel, MatVecEndpoint, MatVecPool,
    SliceError,
};
use crate::gguf::Gguf;
use crate::math;
use crate::planner::Planner;
use crate::sampling::{enable_default_sampling, Sampling};
use crate::storage::gguf::{AdapterError, GgufModelSource};
use crate::tokenizer::Tokenizer;
use std::io;
use std::path::Path;

/// Geometry read from the model's metadata.
#[derive(Clone, Copy, Debug)]
pub struct LlamaConfig {
    pub layers: usize,
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub context: usize,
}

impl LlamaConfig {
    fn from_gguf(g: &Gguf) -> io::Result<Self> {
        let arch = g.meta_str("general.architecture").unwrap_or("llama").to_string();
        let need = |key: &str| -> io::Result<usize> {
            g.meta_u64(key)
                .map(|v| v as usize)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing {key}")))
        };
        let n_embd = need(&format!("{arch}.embedding_length"))?;
        let n_heads = need(&format!("{arch}.attention.head_count"))?;
        let n_kv_heads = need(&format!("{arch}.attention.head_count_kv"))?;
        if n_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("head_count {n_heads} is not a multiple of head_count_kv {n_kv_heads}"),
            ));
        }
        Ok(Self {
            layers: need(&format!("{arch}.block_count"))?,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim: n_embd / n_heads,
            ffn: need(&format!("{arch}.feed_forward_length"))?,
            rope_dim: need(&format!("{arch}.rope.dimension_count"))?,
            rope_base: g
                .meta_f32(&format!("{arch}.rope.freq_base"))
                .unwrap_or(10_000.0),
            rms_eps: g
                .meta_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
                .unwrap_or(1e-5),
            context: need(&format!("{arch}.context_length"))?,
        })
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// Tap gate: layer 0 by default, every layer under `STRATUM_TAP_ALL`.
fn tap_layer(tap: bool, tap_all: bool, layer: usize) -> bool {
    tap && (layer == 0 || tap_all)
}

fn layer_tap_enabled(layer: usize) -> bool {
    let tap = std::env::var_os("STRATUM_TAP").is_some();
    tap && (layer == 0 || std::env::var_os("STRATUM_TAP_ALL").is_some())
}

/// Why running the model failed.
#[derive(Debug)]
pub enum InferenceError {
    Storage(SliceError),
    Adapter(AdapterError),
    Io(io::Error),
    /// The graph hit a state the model file does not support.
    Unsupported(String),
}

impl std::fmt::Display for InferenceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Storage(e) => write!(f, "inference storage: {e}"),
            Self::Adapter(e) => write!(f, "inference adapter: {e}"),
            Self::Io(e) => write!(f, "inference io: {e}"),
            Self::Unsupported(why) => write!(f, "unsupported: {why}"),
        }
    }
}

impl std::error::Error for InferenceError {}

impl From<SliceError> for InferenceError {
    fn from(e: SliceError) -> Self {
        Self::Storage(e)
    }
}

impl From<AdapterError> for InferenceError {
    fn from(e: AdapterError) -> Self {
        Self::Adapter(e)
    }
}

impl From<io::Error> for InferenceError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

/// Decode a stored vector of `n` values into f32. Norms and embeddings are
/// small, so this whole-tensor decode is outside the tiled matvec path; the
/// same dtypes the planner supports are accepted here.
fn decode_values(
    bytes: &[u8],
    dtype: crate::gguf::TensorType,
    n: usize,
    name: &str,
) -> Result<Vec<f32>, InferenceError> {
    use crate::gguf::TensorType;
    let mut out = vec![0f32; n];
    match dtype {
        TensorType::F32 => {
            if bytes.len() < n * 4 {
                return Err(InferenceError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("{name}: short read"),
                )));
            }
            for (v, c) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        TensorType::F16 => math::f16_to_f32(bytes, &mut out),
        TensorType::BF16 => math::bf16_to_f32(bytes, &mut out),
        TensorType::Q8_0 => math::dequant_q8_0(bytes, &mut out),
        TensorType::Q4K => math::dequant_q4_k(bytes, &mut out),
        TensorType::Q5K => math::dequant_q5_k(bytes, &mut out),
        TensorType::Q6K => math::dequant_q6_k(bytes, &mut out),
        other => {
            return Err(InferenceError::Unsupported(format!(
                "{name} is stored as {}, which the runtime cannot read yet",
                other.name()
            )))
        }
    }
    Ok(out)
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// A llama model ready to run through the planned, pooled path.
pub struct LlamaRuntime {
    model: GgufModelSource,
    /// mmap view of the same file; serves every pinned tensor so the
    /// kernel keeps those pages resident while the rest of the file
    /// streams from storage.
    pinned: GgufModelSource,
    /// Tensor names served from the pinned mmap view.
    pinned_names: std::collections::HashSet<String>,
    /// Bytes of weights the RAM budget covers, for the perf banner.
    pub pinned_bytes: u64,
    pub tokenizer: Tokenizer,
    pub cfg: LlamaConfig,
    mvp: MatVecPool,
    planner: Planner,
    /// Per layer: key and value slots, each `pos * kv_dim` f32, allocated
    /// once at open to the effective context length.
    kv_cache: Vec<KvLayer>,
    /// The context the KV cache was actually sized for: the model's context
    /// clamped by the caller's limit.
    kv_context: usize,
    /// Bytes before the first tensor, parsed once at open.
    metadata_bytes: u64,
    /// Worker count for the parallel tile executor.
    pub threads: usize,
    /// Whether weight reads go through the page cache instead of O_DIRECT.
    pub cached: bool,
    /// `STRATUM_LEGACY_EXEC=1`: spawn-per-call execution, for comparison.
    legacy_exec: bool,
    /// Temperature / top-p sampling state. `None` keeps pure greedy
    /// decoding, which unit tests rely on for determinism.
    pub sampling: Option<Sampling>,
    /// Measurements of the planned path, accumulated across forward passes.
    pub counters: PerfCounters,
}


struct KvLayer {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl LlamaRuntime {
    /// The default tile-executor thread count: all cores, capped at 8.
    pub fn default_threads() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
    }

    /// Open with every runtime knob explicit. `threads` of 0 selects
    /// [`Self::default_threads`]; `cached` reads weights through the page
    /// cache instead of direct I/O, which is the right choice when the whole
    /// model fits in RAM. `ram_budget` pins that many bytes of weights in
    /// resident pages (always-active weights first, then tensors in file
    /// order); the rest streams from storage on every token. Zero pins
    /// nothing.
    pub fn open_with(
        path: &Path,
        max_context: usize,
        threads: usize,
        cached: bool,
        ram_budget: u64,
    ) -> Result<Self, InferenceError> {
        let threads = if threads == 0 {
            Self::default_threads()
        } else {
            threads
        };
        let gguf = Gguf::open(path)?;
        let cfg = LlamaConfig::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(path)?;
        let metadata_bytes = gguf.data_offset;
        drop(gguf);
        let model = if std::env::var_os("STRATUM_DIRECT").is_some() {
            GgufModelSource::open(path)?
        } else if cached {
            GgufModelSource::open_cached(path)?
        } else {
            GgufModelSource::open_mmap(path)?
        };
        let pinned = GgufModelSource::open_mmap(path)?;

        let mut pinned_names = std::collections::HashSet::new();
        let mut pinned_bytes = 0u64;
        if cached {
            for name in pinned.tensor_names() {
                pinned_names.insert(name.to_string());
            }
            pinned_bytes = pinned
                .tensor_names()
                .filter_map(|n| pinned.tensor_info(n))
                .map(|t| t.n_bytes)
                .sum();
        } else if ram_budget > 0 {
            let mut budget = ram_budget;
            for name in ["token_embd.weight", "output.weight", "output_norm.weight"] {
                if let Some(t) = pinned.tensor_info(name) {
                    if t.n_bytes <= budget {
                        budget -= t.n_bytes;
                        pinned_bytes += t.n_bytes;
                        pinned_names.insert(name.to_string());
                    }
                }
            }
            for name in pinned.tensor_names() {
                if pinned_names.contains(name) {
                    continue;
                }
                let Some(t) = pinned.tensor_info(name) else {
                    continue;
                };
                if t.n_bytes <= budget {
                    budget -= t.n_bytes;
                    pinned_bytes += t.n_bytes;
                    pinned_names.insert(name.to_string());
                }
            }
            for name in &pinned_names {
                if let Some(t) = pinned.tensor_info(name) {
                    pinned.advise_willneed(t.offset, t.n_bytes);
                }
            }
        }

        let kv_context = cfg.context.min(max_context);
        if kv_context == 0 {
            return Err(InferenceError::Unsupported(
                "context limit is zero: no position would fit".into(),
            ));
        }
        let kv_dim = cfg.kv_dim();
        let kv_cache = (0..cfg.layers)
            .map(|_| KvLayer {
                k: vec![0f32; kv_context * kv_dim],
                v: vec![0f32; kv_context * kv_dim],
            })
            .collect();
        // Tile size is the read size of the whole engine. 4 KiB tiles (the
        // synthetic-era default) cost one syscall per 4096 bytes: on a
        // multi-gigabyte model that is hundreds of thousands of reads per
        // token. 4 MiB tiles keep the pool's declared bound trivially small
        // while cutting the read count by 1000x; the perf counters exist
        // precisely to measure this choice.
        let tile_bytes = 4 * 1024 * 1024;
        let legacy_exec = std::env::var_os("STRATUM_LEGACY_EXEC").is_some();
        Ok(Self {
            model,
            pinned,
            pinned_names,
            pinned_bytes,
            legacy_exec,
            tokenizer,
            cfg,
            // One slot per worker so parallel tile reads never contend; the
            // declared bound stays `slots * 4 MiB`, constant as the model grows.
            mvp: MatVecPool::with_mode(threads.max(1), tile_bytes, legacy_exec)
                .map_err(|e| InferenceError::Unsupported(format!("buffer pool: {e}")))?,
            planner: Planner::new(tile_bytes as u64),
            kv_cache,
            kv_context,
            counters: PerfCounters::default(),
            metadata_bytes,
            threads,
            cached,
            sampling: None,
        })
    }

    /// How many tokens a prompt encodes to, BOS included (encode adds it).
    pub fn prompt_tokens(&self, prompt: &str) -> usize {
        self.tokenizer.encode(prompt).len()
    }

    /// Turn on environment-configured sampling unless the caller pinned
    /// greedy decoding with `STRATUM_GREEDY=1`. Server paths call this
    /// because they bypass [`Self::generate`].
    pub fn enable_default_sampling(&mut self) {
        enable_default_sampling(&mut self.sampling);
    }

    /// The context the KV cache was sized for.
    pub fn kv_context(&self) -> usize {
        self.kv_context
    }

    /// A snapshot of the weight pool's counters.
    pub fn pool_counters(&self) -> crate::buffer_pool::PoolCounters {
        self.mvp.buffers().counters()
    }

    /// The runtime's declared memory budget, by category.
    pub fn memory_report(&self) -> MemoryReport {
        let kv_dim = self.cfg.kv_dim();
        MemoryReport {
            weight_pool_bytes: self.mvp.buffers().declared_bytes(),
            kv_state_bytes: (self.cfg.layers * self.kv_context * kv_dim * 2 * 4) as u64,
            activation_bytes: self.activation_bytes(),
            metadata_bytes: self.metadata_bytes,
        }
    }

    /// Scratch and activations of one forward pass: the largest matvec
    /// input and output vectors plus the attention working set (query, key,
    /// value, attention output, and the ffn gate/up/down/act vectors),
    /// all f32.
    fn activation_bytes(&self) -> u64 {
        let cfg = self.cfg;
        let kv_dim = cfg.kv_dim();
        let ffn_bytes = 4 * cfg.ffn * 4;
        let attn_bytes = (2 * cfg.n_embd + 2 * kv_dim) * 4;
        (ffn_bytes + attn_bytes) as u64
    }

    /// The weight source a tensor reads from: the pinned mmap view when the
    /// RAM budget covers it, the streaming source otherwise.
    fn weight_arc(&self, name: &str) -> std::sync::Arc<dyn crate::storage::WeightSource> {
        if self.pinned_names.contains(name) {
            self.pinned.arc()
        } else {
            self.model.arc()
        }
    }

    fn matvec(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>, InferenceError> {
        let meta = self.model.tensor_meta(name)?;
        let pinned = self.pinned_names.contains(name);
        let source = self.weight_arc(name);
        let (out, stats) = if self.legacy_exec {
            run_matvec_stats_parallel(
                &*source,
                &mut self.planner,
                self.mvp.buffers(),
                &MatVecEndpoint,
                &meta,
                x,
                self.threads,
            )
        } else {
            self.mvp
                .run_matvec_one(&mut self.planner, source, &meta, x)
        }
        .map_err(InferenceError::from)?;
        self.counters.add_matvec_from(&stats, pinned);
        Ok(out)
    }

    fn matvec_batch(
        &mut self,
        name: &str,
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        let meta = self.model.tensor_meta(name)?;
        let pinned = self.pinned_names.contains(name);
        let source = self.weight_arc(name);
        let (outs, stats) = if self.legacy_exec {
            run_matvec_batch_stats_parallel(
                &*source,
                &mut self.planner,
                self.mvp.buffers(),
                &MatVecEndpoint,
                &meta,
                inputs,
                self.threads,
            )
        } else {
            self.mvp
                .run_matvec_batch(&mut self.planner, source, &meta, inputs)
        }
        .map_err(InferenceError::from)?;
        self.counters.add_matvec_from(&stats, pinned);
        Ok(outs)
    }

    /// Read one whole 1-D tensor (a norm or bias) as f32.
    fn vector(&self, name: &str) -> Result<Vec<f32>, InferenceError> {
        let meta = self
            .model
            .tensor_info(name)
            .ok_or_else(|| AdapterError::UnknownTensor(name.to_string()))?;
        let n = meta.dims.iter().product::<u64>() as usize;
        let mut bytes = vec![0u8; meta.n_bytes as usize];
        self.weight_arc(name)
            .read_exact_at(meta.offset, &mut bytes)
            .map_err(SliceError::Storage)?;
        decode_values(&bytes, meta.dtype, n, name)
    }

    fn embedding(&self, token: usize) -> Result<Vec<f32>, InferenceError> {
        let meta = self
            .model
            .tensor_info("token_embd.weight")
            .ok_or_else(|| AdapterError::UnknownTensor("token_embd.weight".into()))?;
        let n_embd = self.cfg.n_embd;
        if token >= meta.dims[1] as usize {
            return Err(InferenceError::Unsupported(format!(
                "token id {token} outside the embedding table"
            )));
        }
        // F16/BF16 rows are 2 bytes per value, so the row offset depends on
        // the stored type, not on the f32 working size.
        let row_bytes = meta.dtype.bytes_for(n_embd as u64);
        let mut bytes = vec![0u8; row_bytes as usize];
        self.weight_arc("token_embd.weight")
            .read_exact_at(meta.offset + token as u64 * row_bytes, &mut bytes)
            .map_err(SliceError::Storage)?;
        decode_values(&bytes, meta.dtype, n_embd, "token_embd.weight")
    }

    /// One decode step: token and position in, logits out.
    ///
    /// The KV cache is written at `pos`; positions must advance one at a
    /// time from zero, which is the single-request contract until the
    /// scheduler milestone.
    pub fn forward(&mut self, token: usize, pos: usize) -> Result<Vec<f32>, InferenceError> {
        let cfg = self.cfg;
        if pos >= self.kv_context {
            return Err(InferenceError::Unsupported(format!(
                "position {pos} past the runtime context limit of {}",
                cfg.context
            )));
        }
        let tap = std::env::var_os("STRATUM_TAP").is_some();
        let tap_all = tap && std::env::var_os("STRATUM_TAP_ALL").is_some();
        let mut x = self.embedding(token)?;
        if tap {
            let e: f32 = x.iter().map(|v| v * v).sum();
            eprintln!("tap pos{pos} embed ||x||^2={e:.4} x0={:?} x1={:?}", x[0], x[1]);
        }
        let kv_dim = cfg.kv_dim();
        let group = cfg.n_heads / cfg.n_kv_heads;

        for layer in 0..cfg.layers {
            let mut h = x.clone();
            let w = self.vector(&format!("blk.{layer}.attn_norm.weight"))?;
            math::rms_norm(&mut h, &w, cfg.rms_eps);
            if tap_layer(tap, tap_all, layer) {
                let e: f32 = h.iter().map(|v| v * v).sum();
                eprintln!(
                    "tap L{layer} after attn_norm ||h||^2={e:.4} h0={:?} w0..7={:?} h0..7={:?}",
                    h[0],
                    &w[..8.min(w.len())],
                    &h[..8]
                );
            }

            let mut q = self.matvec(&format!("blk.{layer}.attn_q.weight"), &h)?;
            let mut k = self.matvec(&format!("blk.{layer}.attn_k.weight"), &h)?;
            let v = self.matvec(&format!("blk.{layer}.attn_v.weight"), &h)?;
            if tap_layer(tap, tap_all, layer) {
                let eq: f32 = q.iter().map(|v| v * v).sum();
                let ek: f32 = k.iter().map(|v| v * v).sum();
                let ev: f32 = v.iter().map(|v| v * v).sum();
                eprintln!("tap L{layer} q={eq:.4} k={ek:.4} v={ev:.4} q0={:?} k0={:?}", q[0], k[0]);
            }

            for head in 0..cfg.n_heads {
                math::rope_interleaved(
                    &mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                    pos,
                    cfg.rope_dim,
                    cfg.rope_base,
                );
            }
            for head in 0..cfg.n_kv_heads {
                math::rope_interleaved(
                    &mut k[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                    pos,
                    cfg.rope_dim,
                    cfg.rope_base,
                );
            }

            {
                let cache = &mut self.kv_cache[layer];
                cache.k[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
                cache.v[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);
            }
            let cache = &self.kv_cache[layer];
            let (kv_k, kv_v) = (&cache.k, &cache.v);

            let mut attn = vec![0f32; cfg.n_embd];
            for head in 0..cfg.n_heads {
                let kv_head = head / group;
                let qh = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                let mut scores = Vec::with_capacity(pos + 1);
                for p in 0..=pos {
                    let kh = &kv_k[p * kv_dim + kv_head * cfg.head_dim..][..cfg.head_dim];
                    let mut dot = 0f32;
                    for (a, b) in qh.iter().zip(kh.iter()) {
                        dot += a * b;
                    }
                    scores.push(dot / (cfg.head_dim as f32).sqrt());
                }
                math::softmax(&mut scores, 1.0);
                for (p, s) in scores.iter().enumerate() {
                    let vh = &kv_v[p * kv_dim + kv_head * cfg.head_dim..][..cfg.head_dim];
                    for (o, vi) in attn[head * cfg.head_dim..(head + 1) * cfg.head_dim]
                        .iter_mut()
                        .zip(vh.iter())
                    {
                        *o += s * vi;
                    }
                }
            }

            let attn_out = self.matvec(&format!("blk.{layer}.attn_output.weight"), &attn)?;
            for (xi, ai) in x.iter_mut().zip(attn_out.iter()) {
                *xi += ai;
            }
            if tap_layer(tap, tap_all, layer) {
                let ea: f32 = attn.iter().map(|v| v * v).sum();
                let ex: f32 = x.iter().map(|v| v * v).sum();
                eprintln!("tap L{layer} attn ||a||^2={ea:.4} after-resid ||x||^2={ex:.4}");
            }

            let mut h2 = x.clone();
            {
                let w = self.vector(&format!("blk.{layer}.ffn_norm.weight"))?;
                math::rms_norm(&mut h2, &w, cfg.rms_eps);
            }
            let gate = self.matvec(&format!("blk.{layer}.ffn_gate.weight"), &h2)?;
            let up = self.matvec(&format!("blk.{layer}.ffn_up.weight"), &h2)?;
            let act: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(g, u)| silu(*g) * u)
                .collect();
            let down = self.matvec(&format!("blk.{layer}.ffn_down.weight"), &act)?;
            for (xi, di) in x.iter_mut().zip(down.iter()) {
                *xi += di;
            }
            if tap_layer(tap, tap_all, layer) {
                let ex: f32 = x.iter().map(|v| v * v).sum();
                eprintln!("tap L{layer} after ffn ||x||^2={ex:.4} x0={:?}", x[0]);
            }
        }

        let mut h = x;
        {
            let w = self.vector("output_norm.weight")?;
            math::rms_norm(&mut h, &w, cfg.rms_eps);
        }
        if tap {
            let e: f32 = h.iter().map(|v| v * v).sum();
            eprintln!(
                "tap pos{pos} final-norm ||h||^2={e:.4} h0..7={:?}",
                &h[..8]
            );
        }
        // Tied-embedding models (Llama 3.2 1B among them) ship no separate
        // output matrix; the token embedding table is the output projection.
        let logits = if self.model.tensor_info("output.weight").is_some() {
            self.matvec("output.weight", &h)
        } else {
            self.matvec("token_embd.weight", &h)
        }?;
        if tap {
            let max = logits.iter().cloned().fold(f32::MIN, f32::max);
            let min = logits.iter().cloned().fold(f32::MAX, f32::min);
            let argmax = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i);
            eprintln!("tap logits min={min:.4} max={max:.4} argmax={argmax:?}");
        }
        Ok(logits)
    }

    /// Batched prefill: a whole run of prompt tokens in one pass over the
    /// weights. Every weight tensor is multiplied against all tokens per
    /// tile read, so a prompt of N tokens costs one pass instead of N.
    /// KV entries land at positions `pos0..pos0+tokens.len()`, exactly as
    /// the same tokens would in N [`Self::forward`] calls, and the logits
    /// match those calls.
    pub fn forward_batch(
        &mut self,
        tokens: &[usize],
        pos0: usize,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let cfg = self.cfg;
        if pos0 + tokens.len() > self.kv_context {
            return Err(InferenceError::Unsupported(format!(
                "prompt through position {} past the runtime context limit of {}",
                pos0 + tokens.len() - 1,
                cfg.context
            )));
        }
        let kv_dim = cfg.kv_dim();
        let group = cfg.n_heads / cfg.n_kv_heads;
        let tap = std::env::var_os("STRATUM_TAP").is_some();

        let mut xs: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        for &t in tokens {
            xs.push(self.embedding(t)?);
        }
        if tap && layer_tap_enabled(0) {
            for (i, x) in xs.iter().enumerate() {
                let e: f32 = x.iter().map(|v| v * v).sum();
                eprintln!("tap prefill pos{} embed ||x||^2={e:.4}", pos0 + i);
            }
        }

        for layer in 0..cfg.layers {
            let attn_w = self.vector(&format!("blk.{layer}.attn_norm.weight"))?;
            let hs: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| {
                    let mut h = x.clone();
                    math::rms_norm(&mut h, &attn_w, cfg.rms_eps);
                    h
                })
                .collect();
            let h_refs: Vec<&[f32]> = hs.iter().map(|h| h.as_slice()).collect();

            let mut qs = self.matvec_batch(&format!("blk.{layer}.attn_q.weight"), &h_refs)?;
            let mut ks = self.matvec_batch(&format!("blk.{layer}.attn_k.weight"), &h_refs)?;
            let vs = self.matvec_batch(&format!("blk.{layer}.attn_v.weight"), &h_refs)?;
            if tap && layer_tap_enabled(layer) {
                for (i, q) in qs.iter().enumerate() {
                    let eq: f32 = q.iter().map(|v| v * v).sum();
                    let ek: f32 = ks[i].iter().map(|v| v * v).sum();
                    let ev: f32 = vs[i].iter().map(|v| v * v).sum();
                    eprintln!(
                        "tap prefill L{layer} pos{} q={eq:.4} k={ek:.4} v={ev:.4}",
                        pos0 + i
                    );
                }
            }

            for (i, qi) in qs.iter_mut().enumerate() {
                let pos = pos0 + i;
                for head in 0..cfg.n_heads {
                    math::rope_interleaved(
                        &mut qi[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                        pos,
                        cfg.rope_dim,
                        cfg.rope_base,
                    );
                }
            }
            for (i, ki) in ks.iter_mut().enumerate() {
                let pos = pos0 + i;
                for head in 0..cfg.n_kv_heads {
                    math::rope_interleaved(
                        &mut ki[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                        pos,
                        cfg.rope_dim,
                        cfg.rope_base,
                    );
                }
            }

            {
                let cache = &mut self.kv_cache[layer];
                for (i, (k, v)) in ks.iter().zip(vs.iter()).enumerate() {
                    let pos = pos0 + i;
                    cache.k[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(k);
                    cache.v[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(v);
                }
            }
            let cache = &self.kv_cache[layer];
            let (kv_k, kv_v) = (&cache.k, &cache.v);

            let attns: Vec<Vec<f32>> = qs
                .iter()
                .enumerate()
                .map(|(i, q)| {
                    let pos = pos0 + i;
                    let mut attn = vec![0f32; cfg.n_embd];
                    for head in 0..cfg.n_heads {
                        let kv_head = head / group;
                        let qh = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                        let oh = crate::architectures::qwen3_moe::attend_head(
                            kv_k,
                            kv_v,
                            kv_dim,
                            kv_head,
                            qh,
                            cfg.head_dim,
                            pos,
                        );
                        attn[head * cfg.head_dim..(head + 1) * cfg.head_dim].copy_from_slice(&oh);
                    }
                    attn
                })
                .collect();
            let a_refs: Vec<&[f32]> = attns.iter().map(|a| a.as_slice()).collect();
            let attn_outs =
                self.matvec_batch(&format!("blk.{layer}.attn_output.weight"), &a_refs)?;
            if tap && layer_tap_enabled(layer) {
                for (i, o) in attn_outs.iter().enumerate() {
                    let e: f32 = o.iter().map(|v| v * v).sum();
                    eprintln!(
                        "tap prefill L{layer} pos{} attn_out(post-proj) ||o||^2={e:.4}",
                        pos0 + i
                    );
                }
            }
            for (x, o) in xs.iter_mut().zip(attn_outs.iter()) {
                for (xi, oi) in x.iter_mut().zip(o.iter()) {
                    *xi += oi;
                }
            }

            let ffn_w = self.vector(&format!("blk.{layer}.ffn_norm.weight"))?;
            let h2s: Vec<Vec<f32>> = xs
                .iter()
                .map(|x| {
                    let mut h = x.clone();
                    math::rms_norm(&mut h, &ffn_w, cfg.rms_eps);
                    h
                })
                .collect();
            let h2_refs: Vec<&[f32]> = h2s.iter().map(|h| h.as_slice()).collect();
            if tap && layer_tap_enabled(layer) {
                for (i, h2) in h2s.iter().enumerate() {
                    let e: f32 = h2.iter().map(|v| v * v).sum();
                    eprintln!(
                        "tap prefill L{layer} pos{} ffn_norm ||h2||^2={e:.4}",
                        pos0 + i
                    );
                }
            }
            let gates = self.matvec_batch(&format!("blk.{layer}.ffn_gate.weight"), &h2_refs)?;
            let ups = self.matvec_batch(&format!("blk.{layer}.ffn_up.weight"), &h2_refs)?;
            if tap && layer_tap_enabled(layer) {
                for (i, g) in gates.iter().enumerate() {
                    let eg: f32 = g.iter().map(|v| v * v).sum();
                    let eu: f32 = ups[i].iter().map(|v| v * v).sum();
                    eprintln!(
                        "tap prefill L{layer} pos{} gate={eg:.4} up={eu:.4}",
                        pos0 + i
                    );
                }
            }
            let acts: Vec<Vec<f32>> = gates
                .into_iter()
                .zip(ups.into_iter())
                .map(|(g, u)| {
                    g.iter()
                        .zip(u.iter())
                        .map(|(g, u)| silu(*g) * u)
                        .collect()
                })
                .collect();
            let a_refs: Vec<&[f32]> = acts.iter().map(|a| a.as_slice()).collect();
            let downs = self.matvec_batch(&format!("blk.{layer}.ffn_down.weight"), &a_refs)?;
            if tap && layer_tap_enabled(layer) {
                for (i, d) in downs.iter().enumerate() {
                    let e: f32 = d.iter().map(|v| v * v).sum();
                    eprintln!(
                        "tap prefill L{layer} pos{} ffn_out(down) ||d||^2={e:.4}",
                        pos0 + i
                    );
                }
            }
            for (x, d) in xs.iter_mut().zip(downs.iter()) {
                for (xi, di) in x.iter_mut().zip(d.iter()) {
                    *xi += di;
                }
            }
            if tap {
                for (i, x) in xs.iter().enumerate() {
                    let e: f32 = x.iter().map(|v| v * v).sum();
                    eprintln!(
                        "tap prefill L{layer} pos{} after ffn ||x||^2={e:.4}",
                        pos0 + i
                    );
                }
            }
        }

        let out_w = self.vector("output_norm.weight")?;
        let hs: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| {
                let mut h = x.clone();
                math::rms_norm(&mut h, &out_w, cfg.rms_eps);
                h
            })
            .collect();
        if tap {
            for (i, h) in hs.iter().enumerate() {
                let e: f32 = h.iter().map(|v| v * v).sum();
                eprintln!(
                    "tap prefill pos{} final-norm ||h||^2={e:.4} h0..7={:?}",
                    pos0 + i,
                    &h[..8]
                );
            }
        }
        let h_refs: Vec<&[f32]> = hs.iter().map(|h| h.as_slice()).collect();
        // Tied-embedding models (Llama 3.2 1B among them) ship no separate
        // output matrix; the token embedding table is the output projection.
        let logits = if self.model.tensor_info("output.weight").is_some() {
            self.matvec_batch("output.weight", &h_refs)?
        } else {
            self.matvec_batch("token_embd.weight", &h_refs)?
        };
        if tap {
            for (i, lg) in logits.iter().enumerate() {
                let mut top: [(usize, f32); 5] = [(0, f32::MIN); 5];
                for (v, &lv) in lg.iter().enumerate() {
                    if lv > top[4].1 {
                        let mut k = 4;
                        while k > 0 && top[k - 1].1 < lv {
                            top[k] = top[k - 1];
                            k -= 1;
                        }
                        top[k] = (v, lv);
                    }
                }
                eprintln!(
                    "tap prefill pos{} logits top5={:?}",
                    pos0 + i,
                    &top[..]
                );
            }
        }
        Ok(logits)
    }

    /// Greedy generation from encoded prompt ids; returns the new token ids.
    pub fn generate_ids(
        &mut self,
        prompt: &[usize],
        max_tokens: usize,
    ) -> Result<Vec<usize>, InferenceError> {
        self.generate_ids_checked(prompt, max_tokens, &|| false)
    }

    /// Greedy generation with a cancellation check called before every
    /// generated token; when `stop` returns true the tokens produced so far
    /// are returned and the request ends cleanly.
    pub fn generate_ids_checked(
        &mut self,
        prompt: &[usize],
        max_tokens: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>, InferenceError> {
        let mut out = Vec::new();
        let t_prefill = std::time::Instant::now();
        let batch = self.forward_batch(prompt, 0)?;
        let mut logits: Option<Vec<f32>> = batch.last().cloned();
        self.counters.prefill_tokens += prompt.len() as u64;
        self.counters.prefill_us += t_prefill.elapsed().as_micros() as u64;
        let eos = self.tokenizer.eos();
        let mut recent: Vec<usize> = prompt.to_vec();
        let t_decode = std::time::Instant::now();
        for _ in 0..max_tokens {
            if stop() {
                break;
            }
            let current = logits.as_deref().ok_or_else(|| {
                InferenceError::Unsupported("empty prompt: nothing to condition on".into())
            })?;
            let next = match self.sampling.as_mut() {
                Some(s) => s.sample(current, &recent),
                None => current
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap(),
            };
            if Some(next) == eos || self.tokenizer.is_stop(next) {
                break;
            }
            out.push(next);
            recent.push(next);
            logits = Some(self.forward(next, prompt.len() + out.len() - 1)?);
        }
        self.counters.decode_tokens += out.len() as u64;
        self.counters.decode_us += t_decode.elapsed().as_micros() as u64;
        Ok(out)
    }

    /// Greedy speculative decoding: `draft` (a smaller llama-arch runtime
    /// with the same vocabulary) proposes up to `draft_tokens` tokens per
    /// round; this runtime verifies all of them in ONE batched pass, so a
    /// storage-bound target pays its weight stream once for the whole round
    /// instead of once per token. Greedy verification is lossless: the
    /// emitted sequence equals plain greedy decoding's.
    pub fn generate_ids_speculative(
        &mut self,
        prompt: &[usize],
        max_tokens: usize,
        draft: &mut LlamaRuntime,
        draft_tokens: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>, InferenceError> {
        if draft_tokens == 0 {
            return self.generate_ids_checked(prompt, max_tokens, stop);
        }
        let vocab = self.tokenizer.pieces_len();
        if vocab != draft.tokenizer.pieces_len() {
            return Err(InferenceError::Unsupported(format!(
                "draft vocabulary {} does not match target {vocab}",
                draft.tokenizer.pieces_len()
            )));
        }
        let eos = self.tokenizer.eos();
        let greedy = |logits: &[f32]| -> usize {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap_or(0)
        };

        let t_prefill = std::time::Instant::now();
        let batch = self.forward_batch(prompt, 0)?;
        self.counters.prefill_tokens += prompt.len() as u64;
        self.counters.prefill_us += t_prefill.elapsed().as_micros() as u64;
        let mut out = vec![greedy(
            batch
                .last()
                .ok_or_else(|| InferenceError::Unsupported("empty prompt".into()))?,
        )];
        let t_draft_prefill = std::time::Instant::now();
        draft.forward_batch(prompt, 0)?;
        draft.counters.prefill_tokens += prompt.len() as u64;
        draft.counters.prefill_us += t_draft_prefill.elapsed().as_micros() as u64;

        let t_decode = std::time::Instant::now();
        // `last` sits at `pos`; both caches are valid through `pos`.
        let mut pos = prompt.len();
        while out.len() < max_tokens && !stop() {
            // Draft phase: propose tokens for pos+1..pos+k. Each draft
            // forward writes its own KV slot first, so stale entries from
            // earlier rounds are overwritten before attention reads them.
            let mut props: Vec<usize> = Vec::with_capacity(draft_tokens);
            let mut d_last = *out.last().expect("out is never empty");
            let mut d_pos = pos;
            for _ in 0..draft_tokens {
                if out.len() + props.len() >= max_tokens {
                    break;
                }
                let logits = draft.forward(d_last, d_pos)?;
                let next = greedy(&logits);
                props.push(next);
                d_last = next;
                d_pos += 1;
            }
            if props.is_empty() {
                break;
            }

            // Verify: one batched pass over [last, d1..dk] reads the
            // target's weights once and scores every position.
            let mut tokens = Vec::with_capacity(props.len() + 1);
            tokens.push(*out.last().expect("out is never empty"));
            tokens.extend_from_slice(&props);
            let logits_all = self.forward_batch(&tokens, pos)?;
            let accepted = (0..props.len())
                .take_while(|&j| props[j] == greedy(&logits_all[j]))
                .count();
            let mut new_tokens: Vec<usize> = Vec::with_capacity(accepted + 1);
            for j in 0..=accepted {
                new_tokens.push(greedy(&logits_all[j]));
            }

            // When every draft was accepted, the draft's cache ends one
            // position short of the target's (it never fed its final
            // proposal); catch it up so the next round starts consistent.
            if accepted == props.len() {
                draft.forward(new_tokens[accepted - 1], pos + accepted)?;
            }

            self.counters.spec_verify_passes += 1;
            self.counters.spec_proposed += props.len() as u64;
            self.counters.spec_accepted += accepted as u64;
            self.counters.decode_tokens += new_tokens.len() as u64;

            for &t in &new_tokens {
                if Some(t) == eos || self.tokenizer.is_stop(t) {
                    return Ok(Self::finish_speculative(
                        out,
                        max_tokens,
                        t_decode,
                        &mut self.counters,
                    ));
                }
                out.push(t);
            }
            pos += new_tokens.len();
        }
        Ok(Self::finish_speculative(
            out,
            max_tokens,
            t_decode,
            &mut self.counters,
        ))
    }

    /// Speculative decoding over a chat-templated prompt.
    pub fn generate_speculative(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        draft: &mut LlamaRuntime,
        draft_tokens: usize,
    ) -> Result<String, InferenceError> {
        let ids = self.tokenizer.chat_prompt(prompt);
        if std::env::var_os("STRATUM_TOKEN_DEBUG").is_some() {
            eprintln!("prompt ids {ids:?}");
        }
        let new = self.generate_ids_speculative(&ids, max_tokens, draft, draft_tokens, &|| false)?;
        if std::env::var_os("STRATUM_TOKEN_DEBUG").is_some() {
            eprintln!("output ids {new:?}");
        }
        Ok(self.tokenizer.decode(&new))
    }

    /// Speculative decoding over the raw prompt text with no chat template.
    pub fn generate_speculative_raw(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        draft: &mut LlamaRuntime,
        draft_tokens: usize,
    ) -> Result<String, InferenceError> {
        let ids = self.tokenizer.encode(prompt);
        if std::env::var_os("STRATUM_TOKEN_DEBUG").is_some() {
            eprintln!("prompt ids {ids:?}");
        }
        let new = self.generate_ids_speculative(&ids, max_tokens, draft, draft_tokens, &|| false)?;
        if std::env::var_os("STRATUM_TOKEN_DEBUG").is_some() {
            eprintln!("output ids {new:?}");
        }
        Ok(self.tokenizer.decode(&new))
    }

    /// Drop overflow past the token budget and stop the decode clock.
    fn finish_speculative(
        out: Vec<usize>,
        max_tokens: usize,
        t_decode: std::time::Instant,
        counters: &mut PerfCounters,
    ) -> Vec<usize> {
        counters.decode_us += t_decode.elapsed().as_micros() as u64;
        if out.len() > max_tokens {
            out[..max_tokens].to_vec()
        } else {
            out
        }
    }

    /// Encode, generate, decode: the engine's user-visible behaviour.
    /// `encode` already opens with BOS; adding it again would feed the model
    /// a doubled start-of-text token.
    pub fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String, InferenceError> {
        enable_default_sampling(&mut self.sampling);
        let ids = self.tokenizer.chat_prompt(prompt);
        if std::env::var_os("STRATUM_TOKEN_DEBUG").is_some() {
            eprintln!("prompt ids {ids:?}");
        }
        let new = self.generate_ids(&ids, max_tokens)?;
        if std::env::var_os("STRATUM_TOKEN_DEBUG").is_some() {
            eprintln!("output ids {new:?}");
        }
        Ok(self.tokenizer.decode(&new))
    }

    /// Generation over the raw prompt text with no chat template: encode,
    /// generate, decode.
    pub fn generate_raw(
        &mut self,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<String, InferenceError> {
        enable_default_sampling(&mut self.sampling);
        let ids = self.tokenizer.encode(prompt);
        if std::env::var_os("STRATUM_TOKEN_DEBUG").is_some() {
            eprintln!("prompt ids {ids:?}");
        }
        let new = self.generate_ids(&ids, max_tokens)?;
        if std::env::var_os("STRATUM_TOKEN_DEBUG").is_some() {
            eprintln!("output ids {new:?}");
        }
        Ok(self.tokenizer.decode(&new))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::fs::File;
    use std::io::Write;

    const N_EMBD: usize = 16;
    const N_HEADS: usize = 4;
    const N_KV: usize = 2;
    const HEAD_DIM: usize = 4;
    const FFN: usize = 24;
    const LAYERS: usize = 2;
    const VOCAB: usize = 12;
    const CONTEXT: usize = 16;

    /// Deterministic pseudo-random weights in [-0.25, 0.25).
    fn weights(seed: u64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let h = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(i as u64)
                    .wrapping_mul(2862933555777941757);
                ((h >> 33) % 2000) as f32 / 4000.0 - 0.25
            })
            .collect()
    }

    fn tensor_set() -> Vec<(String, Vec<u64>, Vec<f32>)> {
        let mut t: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        t.push(("token_embd.weight".into(), vec![N_EMBD as u64, VOCAB as u64], weights(1, N_EMBD * VOCAB)));
        t.push(("output_norm.weight".into(), vec![N_EMBD as u64], weights(2, N_EMBD)));
        t.push(("output.weight".into(), vec![N_EMBD as u64, VOCAB as u64], weights(3, N_EMBD * VOCAB)));
        for l in 0..LAYERS {
            let seed = 100 + l as u64 * 10;
            t.push((format!("blk.{l}.attn_q.weight"), vec![N_EMBD as u64, N_EMBD as u64], weights(seed, N_EMBD * N_EMBD)));
            t.push((format!("blk.{l}.attn_k.weight"), vec![N_EMBD as u64, (N_KV * HEAD_DIM) as u64], weights(seed + 1, N_EMBD * N_KV * HEAD_DIM)));
            t.push((format!("blk.{l}.attn_v.weight"), vec![N_EMBD as u64, (N_KV * HEAD_DIM) as u64], weights(seed + 2, N_EMBD * N_KV * HEAD_DIM)));
            t.push((format!("blk.{l}.attn_output.weight"), vec![N_EMBD as u64, N_EMBD as u64], weights(seed + 3, N_EMBD * N_EMBD)));
            t.push((format!("blk.{l}.attn_norm.weight"), vec![N_EMBD as u64], weights(seed + 4, N_EMBD)));
            t.push((format!("blk.{l}.ffn_gate.weight"), vec![N_EMBD as u64, FFN as u64], weights(seed + 5, N_EMBD * FFN)));
            t.push((format!("blk.{l}.ffn_down.weight"), vec![FFN as u64, N_EMBD as u64], weights(seed + 6, FFN * N_EMBD)));
            t.push((format!("blk.{l}.ffn_up.weight"), vec![N_EMBD as u64, FFN as u64], weights(seed + 7, N_EMBD * FFN)));
            t.push((format!("blk.{l}.ffn_norm.weight"), vec![N_EMBD as u64], weights(seed + 8, N_EMBD)));
        }
        t
    }

    pub(crate) fn write_llama_gguf(path: &std::path::Path) -> HashMap<String, Vec<f32>> {
        write_dense_gguf_arch(path, "llama")
    }

    /// Same synthetic dense model, with the metadata keys and the declared
    /// architecture renamed, so prefix-aware config parsing is testable.
    pub(crate) fn write_dense_gguf_arch(
        path: &std::path::Path,
        arch: &str,
    ) -> HashMap<String, Vec<f32>> {
        let tensors = tensor_set();
        let by_name: HashMap<String, Vec<f32>> = tensors
            .iter()
            .map(|(n, _, d)| (n.clone(), d.clone()))
            .collect();

        let mut out: Vec<u8> = Vec::new();
        fn kv(out: &mut Vec<u8>, k: &str, v: &[u8]) {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(v);
        }
        let u32kv = |v: u32| {
            let mut b = 4u32.to_le_bytes().to_vec();
            b.extend_from_slice(&v.to_le_bytes());
            b
        };
        let f32kv = |v: f32| {
            let mut b = 6u32.to_le_bytes().to_vec();
            b.extend_from_slice(&v.to_le_bytes());
            b
        };
        let boolkv = |v: bool| {
            let mut b = 7u32.to_le_bytes().to_vec();
            b.push(v as u8);
            b
        };
        let str_arr = |items: &[&str]| {
            let mut b = 9u32.to_le_bytes().to_vec();
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for s in items {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            }
            b
        };
        let f32_arr = |items: &[f32]| {
            let mut b = 9u32.to_le_bytes().to_vec();
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for v in items {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };
        let i32_arr = |items: &[i32]| {
            let mut b = 9u32.to_le_bytes().to_vec();
            b.extend_from_slice(&5u32.to_le_bytes());
            b.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for v in items {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        };

        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());

        let kv_count_offset = out.len();
        out.extend_from_slice(&0u64.to_le_bytes());
        let mut kv_n: u64 = 0;
        kv(&mut out, "general.architecture", &{
            let mut b = 8u32.to_le_bytes().to_vec();
            b.extend_from_slice(&(arch.len() as u64).to_le_bytes());
            b.extend_from_slice(arch.as_bytes());
            b
        });
        kv_n += 1;
        for (k, v) in [
            (format!("{arch}.block_count"), u32kv(LAYERS as u32)),
            (format!("{arch}.embedding_length"), u32kv(N_EMBD as u32)),
            (format!("{arch}.attention.head_count"), u32kv(N_HEADS as u32)),
            (
                format!("{arch}.attention.head_count_kv"),
                u32kv(N_KV as u32),
            ),
            (format!("{arch}.feed_forward_length"), u32kv(FFN as u32)),
            (format!("{arch}.rope.dimension_count"), u32kv(HEAD_DIM as u32)),
            (format!("{arch}.context_length"), u32kv(CONTEXT as u32)),
            (
                format!("{arch}.attention.layer_norm_rms_epsilon"),
                f32kv(1e-5),
            ),
            (format!("{arch}.rope.freq_base"), f32kv(10_000.0)),
            ("tokenizer.ggml.bos_token_id".to_string(), u32kv(2)),
            ("tokenizer.ggml.eos_token_id".to_string(), u32kv(1)),
            ("tokenizer.ggml.add_space_prefix".to_string(), boolkv(false)),
        ] {
            kv(&mut out, &k, &v);
            kv_n += 1;
        }
        let pieces: Vec<String> = (0..VOCAB).map(|i| format!("tok{i}")).collect();
        let piece_refs: Vec<&str> = pieces.iter().map(|s| s.as_str()).collect();
        kv(&mut out, "tokenizer.ggml.tokens", &str_arr(&piece_refs));
        kv_n += 1;
        kv(
            &mut out,
            "tokenizer.ggml.scores",
            &f32_arr(&vec![0.0; VOCAB]),
        );
        kv_n += 1;
        kv(&mut out, "tokenizer.ggml.token_type", &i32_arr(&vec![1; VOCAB]));
        kv_n += 1;
        out[kv_count_offset..kv_count_offset + 8].copy_from_slice(&kv_n.to_le_bytes());

        let mut rel = 0u64;
        for (name, dims, _data) in &tensors {
            let elements: u64 = dims.iter().product();
            let bytes = elements * 4;
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&rel.to_le_bytes());
            rel += bytes;
        }

        let cursor = out.len() as u64;
        let data_offset = cursor.div_ceil(32) * 32;
        out.extend(std::iter::repeat(0u8).take((data_offset - cursor) as usize));

        for (_name, _dims, data) in &tensors {
            for v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }

        let mut f = File::create(path).unwrap();
        f.write_all(&out).unwrap();
        f.sync_all().unwrap();
        by_name
    }

    /// An independent f64 forward pass over the in-memory weights: the
    /// correctness reference. Written from the llama definition, not from
    /// the runtime, so agreement is evidence, not tautology.
    fn reference_logits(w: &HashMap<String, Vec<f32>>, tokens: &[usize]) -> Vec<f64> {
        fn rms(x: &mut Vec<f64>, wv: &[f32], eps: f32) {
            let ss: f64 = x.iter().map(|v| v * v).sum();
            let scale = 1.0 / (ss / x.len() as f64 + eps as f64).sqrt();
            for (v, g) in x.iter_mut().zip(wv.iter()) {
                *v *= scale * *g as f64;
            }
        }
        fn rope(head: &mut [f64], pos: usize, n_rot: usize, base: f64) {
            let half = n_rot / 2;
            for i in 0..half {
                let theta = pos as f64 * base.powf(-(2.0 * i as f64) / n_rot as f64);
                let (s, c) = theta.sin_cos();
                let a = head[i];
                let b = head[i + half];
                head[i] = a * c - b * s;
                head[i + half] = a * s + b * c;
            }
        }
        fn mv(wv: &[f32], x: &[f64], rows: usize, cols: usize) -> Vec<f64> {
            (0..rows)
                .map(|r| {
                    (0..cols)
                        .map(|c| wv[r * cols + c] as f64 * x[c])
                        .sum::<f64>()
                })
                .collect()
        }

        let layers = LAYERS;
        let kv_dim = N_KV * HEAD_DIM;
        let group = N_HEADS / N_KV;
        let mut kv: Vec<Vec<Vec<f64>>> = (0..layers)
            .map(|_| (0..CONTEXT).map(|_| vec![0.0; kv_dim * 2]).collect::<Vec<_>>())
            .collect();
        let mut x: Vec<f64> = vec![0.0; N_EMBD];
        let mut logits = vec![0.0; VOCAB];

        for (pos, &tok) in tokens.iter().enumerate() {
            let emb = &w["token_embd.weight"];
            for i in 0..N_EMBD {
                x[i] = emb[tok * N_EMBD + i] as f64;
            }
            for l in 0..layers {
                let g = |n: &str| w[&format!("blk.{l}.{n}")].clone();
                let mut h = x.clone();
                rms(&mut h, &g("attn_norm.weight"), 1e-5);
                let q = mv(&g("attn_q.weight"), &h, N_EMBD, N_EMBD);
                let mut q = q;
                let mut k = mv(&g("attn_k.weight"), &h, kv_dim, N_EMBD);
                let v = mv(&g("attn_v.weight"), &h, kv_dim, N_EMBD);
                for head in 0..N_HEADS {
                    rope(&mut q[head * HEAD_DIM..(head + 1) * HEAD_DIM], pos, HEAD_DIM, 10_000.0);
                }
                for head in 0..N_KV {
                    rope(&mut k[head * HEAD_DIM..(head + 1) * HEAD_DIM], pos, HEAD_DIM, 10_000.0);
                }
                for head in 0..N_KV {
                    kv[l][pos][head * HEAD_DIM..(head + 1) * HEAD_DIM].copy_from_slice(&k[head * HEAD_DIM..(head + 1) * HEAD_DIM]);
                    kv[l][pos][kv_dim + head * HEAD_DIM..kv_dim + (head + 1) * HEAD_DIM]
                        .copy_from_slice(&v[head * HEAD_DIM..(head + 1) * HEAD_DIM]);
                }
                let mut attn = vec![0.0; N_EMBD];
                for head in 0..N_HEADS {
                    let kv_head = head / group;
                    let qh = &q[head * HEAD_DIM..(head + 1) * HEAD_DIM];
                    let mut scores: Vec<f64> = (0..=pos)
                        .map(|p| {
                            let kh = &kv[l][p][kv_head * HEAD_DIM..(kv_head + 1) * HEAD_DIM];
                            qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f64>()
                                / (HEAD_DIM as f64).sqrt()
                        })
                        .collect();
                    let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let sum: f64 = scores.iter().map(|s| (s - mx).exp()).sum();
                    for s in scores.iter_mut() {
                        *s = (*s - mx).exp() / sum;
                    }
                    for (p, s) in scores.iter().enumerate() {
                        let vh = &kv[l][p][kv_dim + kv_head * HEAD_DIM..kv_dim + (kv_head + 1) * HEAD_DIM];
                        for (o, vi) in attn[head * HEAD_DIM..(head + 1) * HEAD_DIM]
                            .iter_mut()
                            .zip(vh.iter())
                        {
                            *o += s * vi;
                        }
                    }
                }
                let attn_out = mv(&g("attn_output.weight"), &attn, N_EMBD, N_EMBD);
                for (xi, ai) in x.iter_mut().zip(attn_out.iter()) {
                    *xi += ai;
                }
                let mut h2 = x.clone();
                rms(&mut h2, &g("ffn_norm.weight"), 1e-5);
                let gate = mv(&g("ffn_gate.weight"), &h2, FFN, N_EMBD);
                let up = mv(&g("ffn_up.weight"), &h2, FFN, N_EMBD);
                let act: Vec<f64> = gate
                    .iter()
                    .zip(up.iter())
                    .map(|(a, b)| a / (1.0 + (-a).exp()) * b)
                    .collect();
                let down = mv(&g("ffn_down.weight"), &act, N_EMBD, FFN);
                for (xi, di) in x.iter_mut().zip(down.iter()) {
                    *xi += di;
                }
            }
            let mut h = x.clone();
            rms(&mut h, &w["output_norm.weight"], 1e-5);
            logits = mv(&w["output.weight"], &h, VOCAB, N_EMBD);
        }
        logits
    }

    pub(crate) fn open_synthetic(tag: &str) -> (std::path::PathBuf, LlamaRuntime, HashMap<String, Vec<f32>>) {
        let p = temp_path(tag);
        let w = write_llama_gguf(&p);
        let rt = LlamaRuntime::open_with(&p, usize::MAX, 0, false, u64::MAX).unwrap();
        (p, rt, w)
    }

    pub(crate) fn temp_path(tag: &str) -> std::path::PathBuf {
        let dir = std::env::var_os("STRATUM_TEST_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(std::path::PathBuf::from))
            })
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut p = dir;
        p.push(format!("stratum-llama-{}-{}.gguf", std::process::id(), tag));
        p
    }

    #[test]
    fn config_matches_the_written_model() {
        let (p, rt, _w) = open_synthetic("cfg");
        assert_eq!(rt.cfg.layers, LAYERS);
        assert_eq!(rt.cfg.n_embd, N_EMBD);
        assert_eq!(rt.cfg.n_heads, N_HEADS);
        assert_eq!(rt.cfg.kv_dim(), N_KV * HEAD_DIM);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn qwen2_metadata_opens_through_the_same_runtime() {
        let p = temp_path("qwen2-arch");
        write_dense_gguf_arch(&p, "qwen2");
        let rt = LlamaRuntime::open_with(&p, usize::MAX, 0, false, u64::MAX).unwrap();
        assert_eq!(rt.cfg.layers, LAYERS);
        assert_eq!(rt.cfg.context, CONTEXT);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn logits_match_the_independent_reference() {
        let (p, mut rt, w) = open_synthetic("logits");
        let tokens = vec![3usize, 7, 1, 11];
        let mut last = vec![0f32; VOCAB];
        for (i, &t) in tokens.iter().enumerate() {
            last = rt.forward(t, i).unwrap();
        }
        let expected = reference_logits(&w, &tokens);
        for (a, b) in last.iter().zip(expected.iter()) {
            assert!(
                ((*a as f64) - b).abs() < 5e-3,
                "logit {a} vs reference {b}"
            );
        }
        let argmax_rt = last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        let argmax_ref = expected
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(argmax_rt, argmax_ref);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn speculative_decoding_matches_greedy_exactly() {
        let (p, mut target, _w) = open_synthetic("spec-target");
        let (pd, mut draft, _wd) = open_synthetic("spec-draft");
        let prompt = vec![5usize, 2, 9, 2, 5, 11];
        let greedy = target
            .generate_ids_checked(&prompt, 24, &|| false)
            .unwrap();
        let (p2, mut target2, _w2) = open_synthetic("spec-target2");
        let (pd2, mut draft2, _wd2) = open_synthetic("spec-draft2");
        let spec = target2
            .generate_ids_speculative(&prompt, 24, &mut draft2, 4, &|| false)
            .unwrap();
        assert_eq!(spec, greedy, "speculative output must equal greedy");
        std::fs::remove_file(p).ok();
        std::fs::remove_file(pd).ok();
        std::fs::remove_file(p2).ok();
        std::fs::remove_file(pd2).ok();
    }

    #[test]
    fn speculative_stats_count_verify_passes() {
        let (p, mut target, _w) = open_synthetic("spec-stats-t");
        let (pd, mut draft, _wd) = open_synthetic("spec-stats-d");
        let prompt = vec![5usize, 2, 9, 2, 5, 11];
        target
            .generate_ids_speculative(&prompt, 16, &mut draft, 3, &|| false)
            .unwrap();
        assert!(target.counters.spec_verify_passes > 0);
        assert!(target.counters.spec_proposed >= target.counters.spec_accepted);
        std::fs::remove_file(p).ok();
        std::fs::remove_file(pd).ok();
    }

    #[test]
    fn forward_batch_matches_sequential_forward() {
        let tokens = vec![5usize, 2, 9, 2, 5, 11];
        let (p, mut rt, _w) = open_synthetic("batch-seq");
        let mut sequential: Vec<Vec<f32>> = Vec::new();
        for (i, &t) in tokens.iter().enumerate() {
            sequential.push(rt.forward(t, i).unwrap());
        }
        let (p2, mut rt2, _w2) = open_synthetic("batch-batch");
        let batched = rt2.forward_batch(&tokens, 0).unwrap();
        assert_eq!(batched.len(), tokens.len());
        for (i, (b, s)) in batched.iter().zip(sequential.iter()).enumerate() {
            for (a, e) in b.iter().zip(s.iter()) {
                assert!(
                    (a - e).abs() < 1e-4,
                    "token {i}: batched logit {a} vs sequential {e}"
                );
            }
        }
        std::fs::remove_file(p).ok();
        std::fs::remove_file(p2).ok();
    }

    #[test]
    fn forward_batch_reads_the_weights_once_per_prompt() {
        let tokens = vec![5usize, 2, 9, 2, 5, 11, 0, 3, 2, 7];
        let (p, mut rt, _w) = open_synthetic("bytes-seq");
        for (i, &t) in tokens.iter().enumerate() {
            rt.forward(t, i).unwrap();
        }
        let seq_bytes = rt.counters.bytes_read;
        let seq_tiles = rt.counters.tiles;
        let (p2, mut rt2, _w2) = open_synthetic("bytes-batch");
        rt2.forward_batch(&tokens, 0).unwrap();
        let batch_bytes = rt2.counters.bytes_read;
        let batch_tiles = rt2.counters.tiles;
        assert!(
            batch_bytes < seq_bytes,
            "batch read {batch_bytes} bytes, sequential {seq_bytes}"
        );
        assert!(
            batch_tiles < seq_tiles,
            "batch ran {} tiles, sequential {}",
            batch_tiles,
            seq_tiles
        );
        std::fs::remove_file(p).ok();
        std::fs::remove_file(p2).ok();
    }

    #[test]
    fn positions_advance_across_calls_with_kv_state() {
        let (p, mut rt, w) = open_synthetic("kv");
        rt.forward(5, 0).unwrap();
        rt.forward(6, 1).unwrap();
        let two = rt.forward(7, 2).unwrap();
        let expected = reference_logits(&w, &[5, 6, 7]);
        for (a, b) in two.iter().zip(expected.iter()) {
            assert!(((*a as f64) - b).abs() < 5e-3);
        }
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn greedy_generation_is_deterministic_and_in_vocabulary() {
        let (p, mut rt, _w) = open_synthetic("gen");
        let ids = rt.tokenizer.encode("tok3 tok7");
        let out = rt.generate_ids(&ids, 8).unwrap();
        assert!(!out.is_empty());
        assert!(out.iter().all(|&t| t < VOCAB));
        let again = {
            let (p2, mut rt2, _w2) = open_synthetic("gen2");
            let r = rt2.generate_ids(&rt2.tokenizer.encode("tok3 tok7"), 8).unwrap();
            std::fs::remove_file(p2).ok();
            r
        };
        assert_eq!(out, again, "greedy decode must be deterministic");
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn decode_turns_ids_into_pieces() {
        let (p, rt, _w) = open_synthetic("dec");
        let s = rt.tokenizer.decode(&[3, 4]);
        assert_eq!(s, "tok3tok4");
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn position_past_context_is_rejected() {
        let (p, mut rt, _w) = open_synthetic("ctx");
        let err = rt.forward(1, CONTEXT).unwrap_err();
        assert!(matches!(err, InferenceError::Unsupported(_)));
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn open_with_limits_clamps_the_kv_cache() {
        let p = temp_path("limits");
        write_llama_gguf(&p);
        let full = LlamaRuntime::open_with(&p, usize::MAX, 0, false, u64::MAX).unwrap();
        assert_eq!(full.kv_context(), CONTEXT);

        let mut rt = LlamaRuntime::open_with(&p, 3, 0, false, 0).unwrap();
        assert_eq!(rt.kv_context(), 3);
        let kv_expected = (LAYERS * 3 * rt.cfg.kv_dim() * 2 * 4) as u64;
        assert_eq!(rt.memory_report().kv_state_bytes, kv_expected);
        assert!(rt.memory_report().kv_state_bytes < full.memory_report().kv_state_bytes);

        rt.forward(1, 2).unwrap();
        let err = rt.forward(1, 3).unwrap_err();
        assert!(err.to_string().contains("context limit"), "{err}");

        assert!(LlamaRuntime::open_with(&p, 0, 0, false, 0).is_err());
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn counters_track_the_planned_path() {
        let (p, mut rt, _w) = open_synthetic("counters");
        let out = rt.generate_ids(&[3usize, 7, 1], 4).unwrap();
        let c = rt.counters;
        assert!(c.matvecs > 0);
        assert!(c.tiles >= c.matvecs);
        assert!(c.bytes_read > 0);
        assert!(c.storage_us > 0 || c.compute_us > 0);
        assert_eq!(c.prefill_tokens, 3);
        assert_eq!(c.decode_tokens, out.len() as u64);
        assert!(c.prefill_us > 0 || c.decode_us > 0);
        assert!(c.bytes_per_decode_token() > 0.0);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn memory_report_covers_every_category() {
        let (p, rt, _w) = open_synthetic("report");
        let r = rt.memory_report();
        let slots = (rt.threads.max(2) * 2) as u64;
        assert_eq!(r.weight_pool_bytes, slots * 4 * 1024 * 1024);
        let kv = (LAYERS * CONTEXT * rt.cfg.kv_dim() * 2 * 4) as u64;
        assert_eq!(r.kv_state_bytes, kv);
        assert!(r.activation_bytes > 0);
        assert!(r.metadata_bytes > 0);
        assert_eq!(
            r.total(),
            r.weight_pool_bytes + r.kv_state_bytes + r.activation_bytes + r.metadata_bytes
        );
        std::fs::remove_file(p).ok();
    }
}
