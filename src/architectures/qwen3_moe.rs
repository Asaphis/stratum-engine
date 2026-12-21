//! The Qwen3 mixture-of-experts family on the storage-to-compute runtime.
//!
//! The graph is llama-shaped with three differences that matter here: the
//! query and key are normalised per head before RoPE, the feed-forward is a
//! router over expert slabs of one 3-D tensor, and the output head is never
//! tied to the embedding. Only the router's top-k experts run per token, so
//! a generated token reads a fixed always-active slice plus the selected
//! expert slabs — the always-active slice is worth pinning in RAM, the
//! experts are the part worth streaming from storage.

use crate::accounting::{MemoryReport, PerfCounters};
use crate::executor::{run_matvec_batch_stats_parallel, run_matvec_groups_stats_parallel, run_matvec_stats_parallel,
    MatVecEndpoint, MatVecGroup, MatVecPool, SliceError, ExecutionEndpoint};
use crate::decode_pool::{DecodePool, PhaseTensor};
use crate::gguf::{Gguf, TensorType};
use crate::math;
use crate::planner::{DType, Planner, TensorMeta};
use crate::sampling::{enable_default_sampling, Sampling};
use crate::storage::gguf::{AdapterError, GgufModelSource};
use crate::tokenizer::Tokenizer;
use std::io;
use std::path::Path;

/// Geometry read from the model's metadata.
#[derive(Clone, Copy, Debug)]
pub struct Qwen3MoeConfig {
    pub layers: usize,
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub ffn: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub context: usize,
}

impl Qwen3MoeConfig {
    fn from_gguf(g: &Gguf) -> io::Result<Self> {
        let need = |key: &str| -> io::Result<u64> {
            g.meta_u64(key)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing {key}")))
        };
        let n_embd = need("qwen3moe.embedding_length")? as usize;
        let n_heads = need("qwen3moe.attention.head_count")? as usize;
        let n_kv_heads = need("qwen3moe.attention.head_count_kv")? as usize;
        if n_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("head_count {n_heads} is not a multiple of head_count_kv {n_kv_heads}"),
            ));
        }
        // head_dim is a stored key here: the embedding does not divide by
        // the heads (2048/32 = 64, but Qwen3-30B's heads are 128 wide).
        let head_dim = need("qwen3moe.attention.key_length")? as usize;
        Ok(Self {
            layers: need("qwen3moe.block_count")? as usize,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim,
            experts: need("qwen3moe.expert_count")? as usize,
            experts_used: need("qwen3moe.expert_used_count")? as usize,
            ffn: match need("qwen3moe.expert_feed_forward_length") {
                Ok(v) => v,
                Err(_) => need("qwen3moe.feed_forward_length")?,
            } as usize,
            // The 30B file stores no rope.dimension_count; llama.cpp falls
            // back to the head width, which is what the rotary applies to.
            rope_dim: g
                .meta_u64("qwen3moe.rope.dimension_count")
                .unwrap_or(head_dim as u64) as usize,
            rope_base: g.meta_f32("qwen3moe.rope.freq_base").unwrap_or(10_000.0),
            rms_eps: g
                .meta_f32("qwen3moe.attention.layer_norm_rms_epsilon")
                .unwrap_or(1e-6),
            context: need("qwen3moe.context_length")? as usize,
        })
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

/// Decode a stored vector of `n` values into f32.
fn decode_values(
    bytes: &[u8],
    dtype: TensorType,
    n: usize,
    name: &str,
) -> Result<Vec<f32>, InferenceError> {
    let mut out = vec![0f32; n];
    match dtype {
        TensorType::F32 => {
            if bytes.len() < n * 4 {
                return Err(InferenceError::Io(std::io::Error::new(
                    io::ErrorKind::UnexpectedEof,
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

fn dtype_of(t: TensorType, name: &str) -> Result<DType, InferenceError> {
    Ok(match t {
        TensorType::F32 => DType::F32,
        TensorType::F16 => DType::F16,
        TensorType::BF16 => DType::Bf16,
        TensorType::Q8_0 => DType::Q8_0,
        TensorType::Q4K => DType::Q4K,
        TensorType::Q5K => DType::Q5K,
        TensorType::Q6K => DType::Q6K,
        other => {
            return Err(InferenceError::Unsupported(format!(
                "{name} is stored as {}, which the planner cannot decode yet",
                other.name()
            )))
        }
    })
}

/// Why running the model failed.
#[derive(Debug)]
pub enum InferenceError {
    Storage(SliceError),
    Adapter(AdapterError),
    Io(io::Error),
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

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// A Qwen3-MoE model ready to run through the planned, pooled path.
///
/// Two sources cover one file: whatever fits the RAM budget goes through
/// the page cache so the OS keeps it resident, and the rest — expert slabs
/// beyond the budget — reads through an unhinted mmap of the same file, so
/// a hot unpinned expert costs a page-cache read and only a genuinely cold
/// one faults from storage; `STRATUM_DIRECT=1` streams those slabs direct
/// instead, for the storage-bound measurements. The budget is filled first
/// with the always-active weights (read every token), then with expert
/// slabs by routing frequency, which is where the per-token reads actually
/// shrink: an expert that is pinned costs RAM, one that is not costs
/// storage only when the kernel has dropped it.
static PHASE_ATTN_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PHASE_MOE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PHASE_GLUE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MOE_MATVEC_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MOE_MATVEC_PREFILL_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PREFILLING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MOE_PREP_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ATTN_MATVEC_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fine-grained decode-phase split for `STRATUM_PHASE_STATS=1`: inside the
/// MoE phase, time spent in expert matvecs versus routing and assembly, and
/// the matvec share of the attention phase.
pub fn sub_phase_stats() -> (u64, u64, u64, u64) {
    (
        MOE_MATVEC_US.load(std::sync::atomic::Ordering::Relaxed),
        MOE_PREP_US.load(std::sync::atomic::Ordering::Relaxed),
        ATTN_MATVEC_US.load(std::sync::atomic::Ordering::Relaxed),
        MOE_MATVEC_PREFILL_US.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// Decode-phase wall-clock split, for `STRATUM_PHASE_STATS=1`: attention
/// (norm, QKV, heads, output projection), the MoE block, and everything
/// between. Debug aid; not part of the engine contract.
pub fn phase_stats() -> (u64, u64, u64) {
    (
        PHASE_ATTN_US.load(std::sync::atomic::Ordering::Relaxed),
        PHASE_MOE_US.load(std::sync::atomic::Ordering::Relaxed),
        PHASE_GLUE_US.load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub struct Qwen3MoeRuntime {
    pinned: GgufModelSource,
    streamed: GgufModelSource,
    /// Per layer, per kind (0 gate, 1 up, 2 down): whether each expert's
    /// slab is served from the page cache.
    expert_pinned: Vec<[Vec<bool>; 3]>,
    /// Bytes of weights the budget covered.
    pinned_bytes: u64,
    /// Total bytes mlock may pin (always-active weights included):
    /// the RAM budget, capped by the container limit with headroom for
    /// the KV cache, activations and the rest of the machine.
    pin_budget: u64,
    /// Bytes currently mlocked.
    mlocked_bytes: u64,
    /// Expert slabs covered by the budget.
    pinned_slabs: usize,
    /// All expert slabs there are.
    total_slabs: usize,
    /// Per layer, per expert: how many tokens routed to it this run
    /// (`STRATUM_ROUTE_STATS=1` dumps it after generation).
    expert_hits: Vec<Vec<u64>>,
    pub tokenizer: Tokenizer,
    pub cfg: Qwen3MoeConfig,
    mvp: MatVecPool,
    planner: Planner,
    /// Resident barrier pool for decode: row-split phases run on every
    /// core with one wake per phase instead of a dispatch round trip per
    /// call.
    pool: DecodePool,
    kv_cache: Vec<KvLayer>,
    kv_context: usize,
    metadata_bytes: u64,
    pub threads: usize,
    pub cached: bool,
    /// Temperature / top-p sampling state. `None` keeps pure greedy
    /// decoding, which unit tests rely on for determinism.
    pub sampling: Option<Sampling>,
    pub counters: PerfCounters,
}

struct KvLayer {
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Qwen3MoeRuntime {
    /// The default tile-executor thread count: all cores, capped at 8.
    pub fn default_threads() -> usize {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
    }

    /// Open with every runtime knob explicit. `threads` of 0 selects
    /// [`Self::default_threads`]; `cached` reads even the expert slabs
    /// through the page cache, for when the whole model fits in RAM;
    /// `ram_budget` bytes of weights are pinned via the page cache (the
    /// always-active weights first, then expert slabs in file order) and
    /// the rest streams direct.
    pub fn open_with(
        path: &Path,
        max_context: usize,
        threads: usize,
        cached: bool,
        ram_budget: u64,
    ) -> Result<Self, InferenceError> {
        Self::open_with_pinning(path, max_context, threads, cached, ram_budget, None)
    }

    /// [`Self::open_with`] with an explicit expert-pinning decision:
    /// `None` follows the default (page-cache LRU for MoE, round-robin
    /// budget fill only when asked), `Some(true)`/`Some(false)` force it.
    fn open_with_pinning(
        path: &Path,
        max_context: usize,
        threads: usize,
        cached: bool,
        ram_budget: u64,
        force_pin: Option<bool>,
    ) -> Result<Self, InferenceError> {
        let threads = if threads == 0 {
            Self::default_threads()
        } else {
            threads
        };
        let gguf = Gguf::open(path)?;
        let cfg = Qwen3MoeConfig::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(path)?;
        let metadata_bytes = gguf.data_offset;
        drop(gguf);
        let pinned = GgufModelSource::open_mmap(path)?;
        // The streamed tier defaults to an unhinted mmap of the same file:
        // unpinned slabs read zero-copy through the page cache, so a hot
        // unpinned expert costs a memory read and only a genuinely cold one
        // faults from storage — the kernel's LRU tracks the hot set, which
        // frequency re-pinning leaves genuinely cold (it pins the slabs
        // carrying ~94% of routings). `STRATUM_DIRECT=1` restores O_DIRECT
        // streaming for the storage-bound measurements.
        let streamed = if std::env::var_os("STRATUM_DIRECT").is_some() {
            GgufModelSource::open(path)?
        } else if cached {
            GgufModelSource::open_cached(path)?
        } else {
            GgufModelSource::open_mmap(path)?
        };

        // Fill the RAM budget: always-active weights first, then expert
        // slabs in file order. `cached` already pins everything, so the
        // map marks every slab pinned and the budget accounts the file.
        let mut expert_pinned: Vec<[Vec<bool>; 3]> = Vec::new();
        let mut pinned_bytes;
        let mut pinned_slabs = 0usize;
        let mut total_slabs = 0usize;
        let slab_kinds = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
        let mut always_active = 0u64;
        let mut slab_list: Vec<(usize, usize, usize, u64)> = Vec::new();
        for layer in 0..cfg.layers {
            let mut kinds: [Vec<bool>; 3] = Default::default();
            for (kind, suffix) in slab_kinds.iter().enumerate() {
                let name = format!("blk.{layer}.{suffix}");
                if let Some(t) = pinned.tensor_info(&name) {
                    let (cols, rows, n_experts) = (t.dims[0], t.dims[1], t.dims[2]);
                    let dtype = dtype_of(t.dtype, &name)?;
                    let (bs, bb) = dtype.block();
                    let slab = if cols % bs == 0 {
                        rows * (cols / bs * bb)
                    } else {
                        0
                    };
                    kinds[kind] = vec![false; n_experts as usize];
                    total_slabs += n_experts as usize;
                    for e in 0..n_experts as usize {
                        slab_list.push((layer, kind, e, slab));
                    }
                }
            }
            for name in [
                format!("blk.{layer}.attn_q.weight"),
                format!("blk.{layer}.attn_k.weight"),
                format!("blk.{layer}.attn_v.weight"),
                format!("blk.{layer}.attn_output.weight"),
                format!("blk.{layer}.attn_norm.weight"),
                format!("blk.{layer}.attn_q_norm.weight"),
                format!("blk.{layer}.attn_k_norm.weight"),
                format!("blk.{layer}.ffn_norm.weight"),
                format!("blk.{layer}.ffn_gate_inp.weight"),
            ] {
                if let Some(t) = pinned.tensor_info(&name) {
                    always_active += t.n_bytes;
                }
            }
            expert_pinned.push(kinds);
        }
        for name in ["token_embd.weight", "output.weight", "output_norm.weight"] {
            if let Some(t) = pinned.tensor_info(name) {
                always_active += t.n_bytes;
            }
        }
        if std::env::var_os("STRATUM_ROUTE_STATS").is_some() {
            for (layer, kind, e, slab) in &slab_list {
                if *e == 0 && *slab > 0 {
                    eprintln!("slab {layer} {kind} {slab}");
                }
            }
        }
        if cached {
            for kinds in expert_pinned.iter_mut() {
                for kind in kinds.iter_mut() {
                    for e in kind.iter_mut() {
                        *e = true;
                    }
                }
            }
            pinned_slabs = total_slabs;
            pinned_bytes = always_active
                + slab_list.iter().map(|(_, _, _, s)| *s).sum::<u64>();
        } else if total_slabs == 0
            || force_pin
                .unwrap_or_else(|| std::env::var_os("STRATUM_PIN_EXPERTS").is_some())
        {
            let mut budget = ram_budget.saturating_sub(always_active);
            pinned_bytes = always_active;
            // Fill round-robin by expert index, so every layer keeps an
            // even share of its slabs pinned instead of the first layers
            // taking everything and the last ones streaming every token.
            slab_list.sort_by_key(|&(l, k, e, _)| (e, k, l));
            for (layer, kind, e, slab) in slab_list {
                if slab == 0 || slab > budget {
                    continue;
                }
                budget -= slab;
                pinned_bytes += slab;
                pinned_slabs += 1;
                expert_pinned[layer][kind][e] = true;
            }
        } else {
            // MoE over RAM: a per-token run touches a few hundred slabs,
            // far less than the file, and the pin budget filled with
            // round-robin slabs only pushes the hot set out of the page
            // cache - nothing here is mlocked, so the "pinned" tier was
            // evicting the slabs every token actually routes to. Leave
            // the expert slabs to the kernel's LRU: it keeps exactly the
            // hot set resident, which is the regime llama.cpp runs in,
            // with the hot per-token working set fitting alongside the
            // always-active weights. STRATUM_PIN_EXPERTS restores the
            // budget fill for comparison.
            pinned_bytes = always_active;
            pinned_slabs = 0;
        }

        // Warm the page cache in the background for everything the RAM
        // budget pinned, so the first tokens don't wait on demand paging.
        // The kernel reads these ranges while the engine finishes opening.
        for layer in 0..cfg.layers {
            for (kind, suffix) in slab_kinds.iter().enumerate() {
                let name = format!("blk.{layer}.{suffix}");
                if let Some(t) = pinned.tensor_info(&name) {
                    if t.dims.len() == 3 {
                        let (cols, rows, _) = (t.dims[0], t.dims[1], t.dims[2]);
                        if let Ok(dtype) = dtype_of(t.dtype, &name) {
                            let (bs, bb) = dtype.block();
                            if cols % bs == 0 {
                                let row_bytes = cols / bs * bb;
                                let slab = rows * row_bytes;
                                for e in 0..expert_pinned[layer][kind].len() {
                                    if expert_pinned[layer][kind][e] {
                                        pinned
                                            .advise_willneed(t.offset + e as u64 * slab, slab);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for name in [
                format!("blk.{layer}.attn_q.weight"),
                format!("blk.{layer}.attn_k.weight"),
                format!("blk.{layer}.attn_v.weight"),
                format!("blk.{layer}.attn_output.weight"),
                format!("blk.{layer}.attn_norm.weight"),
                format!("blk.{layer}.attn_q_norm.weight"),
                format!("blk.{layer}.attn_k_norm.weight"),
                format!("blk.{layer}.ffn_norm.weight"),
                format!("blk.{layer}.ffn_gate_inp.weight"),
            ] {
                if let Some(t) = pinned.tensor_info(&name) {
                    pinned.advise_willneed(t.offset, t.n_bytes);
                }
            }
        }
        for name in ["token_embd.weight", "output.weight", "output_norm.weight"] {
            if let Some(t) = pinned.tensor_info(name) {
                pinned.advise_willneed(t.offset, t.n_bytes);
            }
        }

        // The pin budget: the RAM budget capped by the container's memory
        // limit, with room for the KV cache, activations and everything
        // else on the machine. Over-committing turns pinning into swap.
        let limit = system_memory_limit_bytes().unwrap_or(u64::MAX);
        let pin_budget = ram_budget
            .min(limit)
            .saturating_sub(2 * 1024 * 1024 * 1024)
            .max(always_active);
        let mut mlocked_bytes = 0u64;
        if !cached && std::env::var_os("STRATUM_MLOCK").map(|v| v == "1").unwrap_or(false) {
            for layer in 0..cfg.layers {
                for name in [
                    format!("blk.{layer}.attn_q.weight"),
                    format!("blk.{layer}.attn_k.weight"),
                    format!("blk.{layer}.attn_v.weight"),
                    format!("blk.{layer}.attn_output.weight"),
                    format!("blk.{layer}.attn_norm.weight"),
                    format!("blk.{layer}.attn_q_norm.weight"),
                    format!("blk.{layer}.attn_k_norm.weight"),
                    format!("blk.{layer}.ffn_norm.weight"),
                    format!("blk.{layer}.ffn_gate_inp.weight"),
                ] {
                    if let Some(t) = pinned.tensor_info(&name) {
                        if pinned.lock(t.offset, t.n_bytes).is_ok() {
                            mlocked_bytes += t.n_bytes;
                        }
                    }
                }
            }
            for name in ["token_embd.weight", "output.weight", "output_norm.weight"] {
                if let Some(t) = pinned.tensor_info(name) {
                    if pinned.lock(t.offset, t.n_bytes).is_ok() {
                        mlocked_bytes += t.n_bytes;
                    }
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
        let tile_bytes = 4 * 1024 * 1024;
        let legacy_exec = std::env::var_os("STRATUM_LEGACY_EXEC").is_some();
        let pool = DecodePool::new(threads.max(2), pinned.arc(), streamed.arc());
        Ok(Self {
            pinned,
            streamed,
            expert_pinned,
            pinned_bytes,
            pin_budget,
            mlocked_bytes,
            pinned_slabs,
            total_slabs,
            expert_hits: vec![vec![0u64; cfg.experts]; cfg.layers],
            tokenizer,
            cfg,
            mvp: MatVecPool::with_mode(threads.max(1), tile_bytes, legacy_exec)
                .map_err(|e| InferenceError::Unsupported(format!("buffer pool: {e}")))?,
            planner: Planner::new(tile_bytes as u64),
            pool,
            kv_cache,
            kv_context,
            counters: PerfCounters::default(),
            sampling: None,
            metadata_bytes,
            threads,
            cached,
        })
    }

    /// Re-pick which expert slabs the RAM budget pins, from the routing
    /// counts this run collected: within each layer the most-routed
    /// experts keep their slabs in the page cache and the cold ones are
    /// dropped, so the resident set tracks the hot set. Routing is
    /// heavily skewed, so this lifts RAM coverage far above the flat
    /// expert-count share the budget buys.
    /// Frequency-ranked real pinning for the LRU regime: mlock the hot
    /// experts' slabs within the pin budget. Locked pages cannot be
    /// reclaimed, so the hot set stops paying storage on every token; the
    /// streamed residue is what the budget could not cover. Off by
    /// default: under a tight cgroup limit the locked pages push the
    /// container into reclaim storms that cost more than the refaults
    /// they prevent (measured: 1.9 tok/s locked vs 3.1 unlocked on the
    /// reference server). `STRATUM_MLOCK=1` enables it.
    fn repin_lock_hot(&mut self) {
        if !std::env::var_os("STRATUM_MLOCK").map(|v| v == "1").unwrap_or(false) {
            return;
        }
        let slab_budget = self.pin_budget.saturating_sub(self.mlocked_bytes);
        let per_layer = slab_budget / self.cfg.layers.max(1) as u64;
        if per_layer == 0 {
            return;
        }
        let slab_kinds = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
        for layer in 0..self.cfg.layers {
            let n_experts = self.expert_pinned[layer][0].len();
            let mut order: Vec<usize> = (0..n_experts).collect();
            order.sort_by_key(|&e| std::cmp::Reverse(self.expert_hits[layer][e]));
            let mut layer_bytes = 0u64;
            for &e in order.iter() {
                let mut slabs = Vec::with_capacity(3);
                let mut total = 0u64;
                for (kind, suffix) in slab_kinds.iter().enumerate() {
                    if self.expert_pinned[layer][kind][e] {
                        continue;
                    }
                    let name = format!("blk.{layer}.{suffix}");
                    let Some(t) = self.pinned.tensor_info(&name) else {
                        continue;
                    };
                    if t.dims.len() != 3 {
                        continue;
                    }
                    let Ok(dtype) = dtype_of(t.dtype, &name) else {
                        continue;
                    };
                    let (bs, bb) = dtype.block();
                    let (cols, rows) = (t.dims[0], t.dims[1]);
                    if cols % bs != 0 {
                        continue;
                    }
                    let slab = rows * (cols / bs * bb);
                    slabs.push((kind, t.offset + e as u64 * slab, slab));
                    total += slab;
                }
                if total == 0 || layer_bytes + total > per_layer {
                    continue;
                }
                let mut all_locked = true;
                for (kind, offset, slab) in &slabs {
                    if self.streamed.lock(*offset, *slab).is_ok() {
                        self.expert_pinned[layer][*kind][e] = true;
                    } else {
                        all_locked = false;
                    }
                }
                if all_locked {
                    layer_bytes += total;
                }
                if layer_bytes >= per_layer {
                    break;
                }
            }
            self.mlocked_bytes += layer_bytes;
        }
    }

    pub fn repin_by_frequency(&mut self) {
        if self.cached {
            return;
        }
        if self.pinned_slabs == 0 {
            self.repin_lock_hot();
            return;
        }
        let per_layer = (self.pinned_slabs / self.cfg.layers / 3).max(1);
        let slab_kinds = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
        for layer in 0..self.cfg.layers {
            let n_experts = self.expert_pinned[layer][0].len();
            let mut order: Vec<usize> = (0..n_experts).collect();
            order.sort_by_key(|&e| std::cmp::Reverse(self.expert_hits[layer][e]));
            let hot: std::collections::HashSet<usize> =
                order.into_iter().take(per_layer).collect();
            for (kind, suffix) in slab_kinds.iter().enumerate() {
                let name = format!("blk.{layer}.{suffix}");
                let Some(t) = self.pinned.tensor_info(&name) else {
                    continue;
                };
                if t.dims.len() != 3 {
                    continue;
                }
                let Ok(dtype) = dtype_of(t.dtype, &name) else {
                    continue;
                };
                let (bs, bb) = dtype.block();
                let (cols, rows) = (t.dims[0], t.dims[1]);
                if cols % bs != 0 {
                    continue;
                }
                let slab = rows * (cols / bs * bb);
                for e in 0..n_experts {
                    let want = hot.contains(&e);
                    if want == self.expert_pinned[layer][kind][e] {
                        continue;
                    }
                    self.expert_pinned[layer][kind][e] = want;
                    let offset = t.offset + e as u64 * slab;
                    if want {
                        // Demoted slabs keep their pages: the streamed tier
                        // shares this page cache, so a slab the kernel can
                        // still hold costs a memory read when it is routed,
                        // and only a genuinely evicted one faults from
                        // storage. Dropping it here would re-fault ~100 MB
                        // every token.
                        self.pinned.advise_willneed(offset, slab);
                    }
                }
            }
        }
    }

    /// Per layer, per expert: token-routing counts collected this run.
    pub fn expert_hits(&self) -> &[Vec<u64>] {
        &self.expert_hits
    }

    /// One line for the perf banner: what the RAM budget covers.
    pub fn pin_summary(&self) -> String {
        if self.cached {
            "all weights pinned in page cache".into()
        } else {
            format!(
                "{:.2} GiB pinned ({} of {} expert slabs), rest streams",
                self.pinned_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                self.pinned_slabs,
                self.total_slabs
            )
        }
    }

    /// How many tokens a prompt encodes to.
    pub fn prompt_tokens(&self, prompt: &str) -> usize {
        self.tokenizer.encode(prompt).len()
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

    fn activation_bytes(&self) -> u64 {
        let cfg = self.cfg;
        let kv_dim = cfg.kv_dim();
        // Attention working set plus one expert's gate/up/act vectors.
        let attn_bytes = (2 * cfg.n_embd + 2 * kv_dim) * 4;
        let expert_bytes = (3 * cfg.ffn + cfg.experts) * 4;
        (attn_bytes + expert_bytes) as u64
    }

    /// Plan metadata for one expert's slab of a 3-D tensor. GGUF stores the
    /// expert index as the slowest dimension, so expert `e` is a contiguous
    /// `rows × cols` matrix `e * slab` bytes into the tensor.
    fn expert_meta(&self, name: &str, expert: usize) -> Result<TensorMeta, InferenceError> {
        let t = self
            .pinned
            .tensor_info(name)
            .ok_or_else(|| AdapterError::UnknownTensor(name.to_string()))?;
        if t.dims.len() != 3 {
            return Err(InferenceError::Unsupported(format!(
                "{name} has {} dimensions; an expert slab needs 3",
                t.dims.len()
            )));
        }
        let (cols, rows, n_experts) = (t.dims[0], t.dims[1], t.dims[2]);
        if expert as u64 >= n_experts {
            return Err(InferenceError::Unsupported(format!(
                "expert {expert} outside {name}'s {n_experts} experts"
            )));
        }
        let dtype = dtype_of(t.dtype, name)?;
        let (bs, bb) = dtype.block();
        if cols % bs != 0 {
            return Err(InferenceError::Unsupported(format!(
                "{name}: {cols} columns is not a whole number of {bs}-element blocks"
            )));
        }
        let row_bytes = cols / bs * bb;
        Ok(TensorMeta {
            name: format!("{name}[e{expert}]"),
            offset: t.offset + expert as u64 * rows * row_bytes,
            rows,
            cols,
            dtype,
        })
    }

    fn matvec_on(
        planner: &mut Planner,
        mvp: &MatVecPool,
        counters: &mut PerfCounters,
        source: &GgufModelSource,
        meta: &TensorMeta,
        x: &[f32],
        pinned: bool,
    ) -> Result<Vec<f32>, InferenceError> {
        let (out, stats) = if mvp.legacy_exec() {
            run_matvec_stats_parallel(
                source.source(),
                planner,
                mvp.buffers(),
                &MatVecEndpoint,
                meta,
                x,
                mvp.threads(),
            )
        } else {
            mvp.run_matvec_one(planner, source.arc(), meta, x)
        }
        .map_err(InferenceError::from)?;
        counters.add_matvec_from(&stats, pinned);
        Ok(out)
    }

    fn groups_matvec_on(
        planner: &mut Planner,
        mvp: &MatVecPool,
        counters: &mut PerfCounters,
        source: &GgufModelSource,
        groups: &[MatVecGroup],
        pinned: bool,
    ) -> Result<Vec<Vec<Vec<f32>>>, InferenceError> {
        let (outs, stats) = if mvp.legacy_exec() {
            run_matvec_groups_stats_parallel(
                source.source(),
                planner,
                mvp.buffers(),
                &MatVecEndpoint,
                groups,
                mvp.threads(),
            )
        } else {
            mvp.run_matvec_groups(planner, source.arc(), groups)
        }
        .map_err(InferenceError::from)?;
        counters.add_matvec_from(&stats, pinned);
        Ok(outs)
    }

    fn matvec_on_batch(
        planner: &mut Planner,
        mvp: &MatVecPool,
        counters: &mut PerfCounters,
        source: &GgufModelSource,
        meta: &TensorMeta,
        inputs: &[&[f32]],
        pinned: bool,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        let (outs, stats) = if mvp.legacy_exec() {
            run_matvec_batch_stats_parallel(
                source.source(),
                planner,
                mvp.buffers(),
                &MatVecEndpoint,
                meta,
                inputs,
                mvp.threads(),
            )
        } else {
            mvp.run_matvec_batch(planner, source.arc(), meta, inputs)
        }
        .map_err(InferenceError::from)?;
        counters.add_matvec_from(&stats, pinned);
        Ok(outs)
    }

    /// Matvec against an always-active weight: planned, paged-in once, then
    /// served from RAM.
    fn matvec(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>, InferenceError> {
        let meta = self
            .pinned
            .tensor_meta(name)
            .map_err(InferenceError::from)?;
        Self::matvec_on(
            &mut self.planner,
            &self.mvp,
            &mut self.counters,
            &self.pinned,
            &meta,
            x,
            true,
        )
    }

    /// Several always-active weights against the same input, as one grouped
    /// dispatch: the projections of one attention block (q, k, v) share the
    /// normalized hidden state, so one work list covers all three and the
    /// per-call dispatch latency is paid once, not per projection.
    fn matvec_multi(
        &mut self,
        names: &[&str],
        x: &[f32],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        let mut groups: Vec<MatVecGroup> = Vec::with_capacity(names.len());
        for name in names {
            let tensor = self
                .pinned
                .tensor_meta(name)
                .map_err(InferenceError::from)?;
            groups.push(MatVecGroup {
                tensor,
                inputs: vec![x],
            });
        }
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(groups.len());
        for group in &groups {
            let source_len = self
                .pinned
                .source()
                .len()
                .map_err(|e| InferenceError::from(SliceError::Storage(e)))?;
            let op = self
                .planner
                .plan_matvec_for_threads(&group.tensor, source_len, self.mvp.threads())
                .map_err(|e| InferenceError::from(SliceError::Plan(e)))?;
            let mut out = vec![0f32; op.output_elements as usize];
            let inline_bytes: u64 = op.tiles.iter().map(|t| t.range.len).sum();
            self.counters.add_inline_matvec(op.tiles.len() as u64, inline_bytes, true);
            for tile in &op.tiles {
                let bytes = self
                    .pinned
                    .source()
                    .view(tile.range.offset, tile.range.len)
                    .ok_or_else(|| {
                        InferenceError::Unsupported(format!(
                            "inline view of {} at {} misses the source",
                            group.tensor.name, tile.range.offset
                        ))
                    })?;
                MatVecEndpoint
                    .execute(&op, tile, bytes, x, &mut out)
                    .map_err(|e| InferenceError::from(SliceError::Compute(e)))?;
            }
            outs.push(out);
        }
        Ok(outs)
    }

    /// Batched matvec against an always-active weight: one tile read,
    /// one output per input vector.
    fn matvec_batch(
        &mut self,
        name: &str,
        inputs: &[&[f32]],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        let meta = self
            .pinned
            .tensor_meta(name)
            .map_err(InferenceError::from)?;
        Self::matvec_on_batch(
            &mut self.planner,
            &self.mvp,
            &mut self.counters,
            &self.pinned,
            &meta,
            inputs,
            true,
        )
    }

    /// Small matvec run inline on the calling thread through zero-copy
    /// views: a router (0.3 MB) or an output projection (2.4 MB) finishes
    /// faster alone than the dispatch round trip to the worker pool takes,
    /// and every pooled call the decode chain skips is one the workers
    /// spend idle instead of busy.
    fn matvec_inline(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>, InferenceError> {
        let meta = self
            .pinned
            .tensor_meta(name)
            .map_err(InferenceError::from)?;
        let source_len = self
            .pinned
            .source()
            .len()
            .map_err(|e| InferenceError::from(SliceError::Storage(e)))?;
        let op = self
            .planner
            .plan_matvec_for_threads(&meta, source_len, self.mvp.threads())
            .map_err(|e| InferenceError::from(SliceError::Plan(e)))?;
        let mut out = vec![0f32; op.output_elements as usize];
        let inline_bytes: u64 = op.tiles.iter().map(|t| t.range.len).sum();
        self.counters.add_inline_matvec(op.tiles.len() as u64, inline_bytes, true);
        for tile in &op.tiles {
            let bytes = self
                .pinned
                .source()
                .view(tile.range.offset, tile.range.len)
                .ok_or_else(|| {
                    InferenceError::Unsupported(format!(
                        "inline view of {name} at {} misses the source",
                        tile.range.offset
                    ))
                })?;
            MatVecEndpoint.execute(&op, tile, bytes, x, &mut out)
                .map_err(|e| InferenceError::from(SliceError::Compute(e)))?;
        }
        Ok(out)
    }

    /// Run one decode phase on the barrier pool: build the row-split phase
    /// from (meta, pinned, input) specs, run it on every core, return one
    /// output vector per tensor in order.
    fn pool_phase(
        &mut self,
        specs: Vec<(TensorMeta, bool, std::sync::Arc<[f32]>)>,
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        let tensors = specs
            .into_iter()
            .map(|(meta, pinned, input)| PhaseTensor { meta, pinned, input })
            .collect();
        let phase = self.pool.phase(tensors);
        let mut counters = std::mem::take(&mut self.counters);
        let out = self.pool.run(&phase, &mut counters);
        self.counters = counters;
        out.map_err(|e| InferenceError::from(SliceError::Compute(e)))
    }

    /// Several always-active weights against the same input, as one pool
    /// phase: the same shape as [`Self::matvec_multi`], but every core
    /// takes a row span of every tensor instead of one thread doing all
    /// the arithmetic.
    fn pool_matvec_multi(
        &mut self,
        names: &[&str],
        x: &[f32],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        let shared: std::sync::Arc<[f32]> = x.to_vec().into();
        let mut specs = Vec::with_capacity(names.len());
        for name in names {
            let meta = self
                .pinned
                .tensor_meta(name)
                .map_err(InferenceError::from)?;
            specs.push((meta, true, shared.clone()));
        }
        self.pool_phase(specs)
    }

    /// One always-active matvec on the pool: for the output head, whose
    /// 176 MB dwarfs the phase overhead.
    fn pool_matvec_one(&mut self, name: &str, x: &[f32]) -> Result<Vec<f32>, InferenceError> {
        let meta = self
            .pinned
            .tensor_meta(name)
            .map_err(InferenceError::from)?;
        let shared: std::sync::Arc<[f32]> = x.to_vec().into();
        let mut outs = self.pool_phase(vec![(meta, true, shared)])?;
        Ok(outs.remove(0))
    }

    /// Decode's expert jobs run inline on the calling thread through
    /// zero-copy views: measured on the reference server, a dispatch round
    /// trip to the worker pool leaves the workers idle most of the wall
    /// clock for decode-sized calls, so the pooled path ran the MoE block
    /// at a fraction of one core while the integer kernels can do 8-14
    /// GB/s on one. Every slab is whole rows through the same planner and
    /// endpoint the pooled path uses, so the results are identical.
    fn run_expert_jobs_inline(
        &mut self,
        layer: usize,
        jobs: &[(usize, usize, Vec<usize>)],
        inputs: &[Vec<&[f32]>],
    ) -> Result<Vec<Vec<Vec<f32>>>, InferenceError> {
        let mut result: Vec<Vec<Vec<f32>>> = Vec::with_capacity(jobs.len());
        for (i, (kind, expert, _)) in jobs.iter().enumerate() {
            let pinned = self.expert_pinned[layer][*kind][*expert];
            let tensor = self.expert_meta(&slab_name(layer, *kind), *expert)?;
            let op = {
                let len = if pinned {
                    self.pinned.source().len()
                } else {
                    self.streamed.source().len()
                }
                .map_err(|e| InferenceError::from(SliceError::Storage(e)))?;
                self.planner
                    .plan_matvec_for_threads(&tensor, len, self.mvp.threads())
                    .map_err(|e| InferenceError::from(SliceError::Plan(e)))?
            };
            let x = inputs[i][0];
            let mut out = vec![0f32; op.output_elements as usize];
            let inline_bytes: u64 = op.tiles.iter().map(|t| t.range.len).sum();
            self.counters
                .add_inline_matvec(op.tiles.len() as u64, inline_bytes, pinned);
            for tile in &op.tiles {
                let bytes = if pinned {
                    self.pinned.source().view(tile.range.offset, tile.range.len)
                } else {
                    self.streamed.source().view(tile.range.offset, tile.range.len)
                };
                match bytes {
                    Some(bytes) => {
                        MatVecEndpoint
                            .execute(&op, tile, bytes, x, &mut out)
                            .map_err(|e| InferenceError::from(SliceError::Compute(e)))?;
                    }
                    None => {
                        let len = tile.range.len as usize;
                        let mut scratch = vec![0u8; len];
                        let source = if pinned { &self.pinned } else { &self.streamed };
                        source
                            .source()
                            .read_exact_at(tile.range.offset, &mut scratch)
                            .map_err(|e| InferenceError::from(SliceError::Storage(e)))?;
                        MatVecEndpoint
                            .execute(&op, tile, &scratch, x, &mut out)
                            .map_err(|e| InferenceError::from(SliceError::Compute(e)))?;
                    }
                }
            }
            result.push(vec![out]);
        }
        Ok(result)
    }

    /// Decode's expert jobs as one pool phase: every job's slab is a
    /// tensor in the phase with the job's activation as its input, so the
    /// gate/up list (or the down list) runs on all cores under one barrier
    /// instead of job by job on the calling thread.
    fn run_expert_jobs_pool(
        &mut self,
        layer: usize,
        jobs: &[(usize, usize, Vec<usize>)],
        inputs: &[Vec<&[f32]>],
    ) -> Result<Vec<Vec<Vec<f32>>>, InferenceError> {
        let mut specs: Vec<(TensorMeta, bool, std::sync::Arc<[f32]>)> =
            Vec::with_capacity(jobs.len());
        for (i, (kind, expert, _)) in jobs.iter().enumerate() {
            let pinned = self.expert_pinned[layer][*kind][*expert];
            let tensor = self.expert_meta(&slab_name(layer, *kind), *expert)?;
            let input: std::sync::Arc<[f32]> = inputs[i][0].to_vec().into();
            specs.push((tensor, pinned, input));
        }
        Ok(self
            .pool_phase(specs)?
            .into_iter()
            .map(|out| vec![out])
            .collect())
    }

    /// One expert-slab job list executed as grouped matvecs: jobs are
    /// partitioned by whether the RAM budget pinned their slabs, and each
    /// partition runs as a single grouped call whose tiles are shared by all
    /// the workers. `inputs[j]` holds one vector per member of `jobs[j]`.
    fn run_expert_jobs(
        &mut self,
        layer: usize,
        jobs: &[(usize, usize, Vec<usize>)],
        inputs: &[Vec<&[f32]>],
    ) -> Result<Vec<Vec<Vec<f32>>>, InferenceError> {
        if !PREFILLING.load(std::sync::atomic::Ordering::Relaxed)
            && inputs.iter().all(|ins| ins.len() == 1)
        {
            return self.run_expert_jobs_pool(layer, jobs, inputs);
        }
        let mut classes: [(Vec<usize>, bool); 2] = [(Vec::new(), true), (Vec::new(), false)];
        for (i, (kind, expert, _)) in jobs.iter().enumerate() {
            let class = if self.expert_pinned[layer][*kind][*expert] { 0 } else { 1 };
            classes[class].0.push(i);
        }
        let mut result: Vec<Option<Vec<Vec<f32>>>> = vec![None; jobs.len()];
        for (members, pinned) in classes.iter() {
            if members.is_empty() {
                continue;
            }
            let mut groups = Vec::with_capacity(members.len());
            for &i in members {
                let (kind, expert, _) = &jobs[i];
                let tensor = self.expert_meta(&slab_name(layer, *kind), *expert)?;
                groups.push(MatVecGroup {
                    tensor,
                    inputs: inputs[i].clone(),
                });
            }
            let source = if *pinned {
                &self.pinned
            } else {
                &self.streamed
            };
            let outs = Self::groups_matvec_on(
                &mut self.planner,
                &self.mvp,
                &mut self.counters,
                source,
                &groups,
                *pinned,
            )?;
            for (i, out) in members.iter().copied().zip(outs.into_iter()) {
                result[i] = Some(out);
            }
        }
        Ok(result
            .into_iter()
            .map(|o| o.expect("every job is assigned to exactly one class"))
            .collect())
    }

    /// The whole MoE block for one layer, routed tokens grouped so every
    /// expert slab is read once and multiplied against all the tokens that
    /// selected it. `routed` maps expert -> [(token index, routing weight)];
    /// returns the accumulated MoE output per token index.
    fn expert_ffn_grouped(
        &mut self,
        layer: usize,
        routed: &std::collections::BTreeMap<usize, Vec<(usize, f32)>>,
        h2s: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, InferenceError> {
        let cfg = self.cfg;
        let phase = std::env::var_os("STRATUM_PHASE_STATS").is_some();
        let prefilling = PREFILLING.load(std::sync::atomic::Ordering::Relaxed);
        self.prefetch_experts(layer, routed.keys().copied());
        let t_prep = std::time::Instant::now();
        let mut matvec_us = 0u64;
        let mut moe = vec![vec![0f32; cfg.n_embd]; h2s.len()];

        for (expert, members) in routed {
            self.expert_hits[layer][*expert] += members.len() as u64;
        }

        // Gate and up share the normalized inputs; their slabs are separate
        // tensors, so each expert contributes two jobs.
        let mut jobs: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        for (expert, members) in routed {
            let toks: Vec<usize> = members.iter().map(|(ti, _)| *ti).collect();
            jobs.push((0, *expert, toks.clone()));
            jobs.push((1, *expert, toks));
        }
        let job_inputs: Vec<Vec<&[f32]>> = jobs
            .iter()
            .map(|(_, _, toks)| toks.iter().map(|ti| h2s[*ti].as_slice()).collect())
            .collect();
        let t_matvec = std::time::Instant::now();
        let outs = self.run_expert_jobs(layer, &jobs, &job_inputs)?;
        matvec_us += t_matvec.elapsed().as_micros() as u64;

        // Activations, then the down projection over the same grouping.
        let mut down_jobs: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        let mut acts: Vec<Vec<Vec<f32>>> = Vec::with_capacity(routed.len());
        for (k, (expert, members)) in routed.iter().enumerate() {
            let gate = &outs[2 * k];
            let up = &outs[2 * k + 1];
            acts.push(
                gate.iter()
                    .zip(up.iter())
                    .map(|(g, u)| {
                        g.iter()
                            .zip(u.iter())
                            .map(|(g, u)| silu(*g) * u)
                            .collect()
                    })
                    .collect(),
            );
            down_jobs.push((2, *expert, members.iter().map(|(ti, _)| *ti).collect()));
        }
        let down_inputs: Vec<Vec<&[f32]>> = down_jobs
            .iter()
            .enumerate()
            .map(|(k, (_, _, _))| acts[k].iter().map(|a| a.as_slice()).collect())
            .collect();
        let t_matvec = std::time::Instant::now();
        let down_outs = self.run_expert_jobs(layer, &down_jobs, &down_inputs)?;
        matvec_us += t_matvec.elapsed().as_micros() as u64;

        for (k, (_expert, members)) in routed.iter().enumerate() {
            let downs = &down_outs[k];
            for (mi, (ti, weight)) in members.iter().enumerate() {
                for (m, d) in moe[*ti].iter_mut().zip(downs[mi].iter()) {
                    *m += weight * d;
                }
            }
        }
        if phase {
            let prep_us = t_prep.elapsed().as_micros() as u64 - matvec_us;
            if prefilling {
                MOE_MATVEC_PREFILL_US.fetch_add(matvec_us, std::sync::atomic::Ordering::Relaxed);
            } else {
                MOE_MATVEC_US.fetch_add(matvec_us, std::sync::atomic::Ordering::Relaxed);
                MOE_PREP_US.fetch_add(prep_us, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(moe)
    }

    /// Start the kernel reading the routed experts' slabs into the page
    /// cache. The call returns immediately; the pool's reads then land on
    /// pages already in flight or resident, and - fault-around being off -
    /// nothing beyond the routed slabs is read, so the cache keeps exactly
    /// the hot set between tokens.
    fn prefetch_experts(&self, layer: usize, experts: impl Iterator<Item = usize>) {
        let experts: Vec<usize> = experts.collect();
        if experts.is_empty() {
            return;
        }
        for kind in 0..3 {
            let name = slab_name(layer, kind);
            let Some(t) = self.pinned.tensor_info(&name) else {
                continue;
            };
            if t.dims.len() != 3 {
                continue;
            }
            let Ok(dtype) = dtype_of(t.dtype, &name) else {
                continue;
            };
            let (bs, bb) = dtype.block();
            let (cols, rows) = (t.dims[0], t.dims[1]);
            if cols % bs != 0 {
                continue;
            }
            let slab = rows * (cols / bs * bb);
            for e in experts.iter() {
                if !self.expert_pinned[layer][kind][*e] {
                    self.streamed
                        .advise_willneed(t.offset + *e as u64 * slab, slab);
                }
            }
        }
    }

    /// Read one whole 1-D tensor (a norm) as f32 from the pinned source.
    fn vector(&self, name: &str) -> Result<Vec<f32>, InferenceError> {
        let meta = self
            .pinned
            .tensor_info(name)
            .ok_or_else(|| AdapterError::UnknownTensor(name.to_string()))?;
        let n = meta.dims.iter().product::<u64>() as usize;
        let mut bytes = vec![0u8; meta.n_bytes as usize];
        self.pinned
            .source()
            .read_exact_at(meta.offset, &mut bytes)
            .map_err(SliceError::Storage)?;
        decode_values(&bytes, meta.dtype, n, name)
    }

    fn embedding(&self, token: usize) -> Result<Vec<f32>, InferenceError> {
        let meta = self
            .pinned
            .tensor_info("token_embd.weight")
            .ok_or_else(|| AdapterError::UnknownTensor("token_embd.weight".into()))?;
        let n_embd = self.cfg.n_embd;
        if token >= meta.dims[1] as usize {
            return Err(InferenceError::Unsupported(format!(
                "token id {token} outside the embedding table"
            )));
        }
        let row_bytes = meta.dtype.bytes_for(n_embd as u64);
        let mut bytes = vec![0u8; row_bytes as usize];
        self.pinned
            .source()
            .read_exact_at(meta.offset + token as u64 * row_bytes, &mut bytes)
            .map_err(SliceError::Storage)?;
        decode_values(&bytes, meta.dtype, n_embd, "token_embd.weight")
    }

    /// The router: softmax over every expert, then the top-k weights,
    /// renormalised to sum to one.
    fn route(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        let mut probs = logits.to_vec();
        math::softmax(&mut probs, 1.0);
        let mut ranked: Vec<(usize, f32)> =
            probs.iter().copied().enumerate().collect();
        ranked.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let k = self.cfg.experts_used.min(ranked.len());
        let mut picked = ranked[..k].to_vec();
        let sum: f32 = picked.iter().map(|(_, p)| *p).sum();
        for p in picked.iter_mut() {
            p.1 /= sum;
        }
        picked
    }
}

/// The expert slab tensor name for a layer and slab kind: 0 gate, 1 up,
/// 2 down — the same order the RAM budget's pin map uses.
fn slab_name(layer: usize, kind: usize) -> String {
    match kind {
        0 => format!("blk.{layer}.ffn_gate_exps.weight"),
        1 => format!("blk.{layer}.ffn_up_exps.weight"),
        _ => format!("blk.{layer}.ffn_down_exps.weight"),
    }
}

/// Causal attention for one head over a layer's KV cache: reads positions
/// 0..=pos and returns the head's output vector. Shared by the single-token
/// and batched forward passes of both adapters, which must produce
/// identical results.
pub(crate) fn attend_head(
    kv_k: &[f32],
    kv_v: &[f32],
    kv_dim: usize,
    kv_head: usize,
    qh: &[f32],
    head_dim: usize,
    pos: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; head_dim];
    let mut scores = Vec::with_capacity(pos + 1);
    for p in 0..=pos {
        let kh = &kv_k[p * kv_dim + kv_head * head_dim..][..head_dim];
        let mut dot = 0f32;
        for (a, b) in qh.iter().zip(kh.iter()) {
            dot += a * b;
        }
        scores.push(dot / (head_dim as f32).sqrt());
    }
    math::softmax(&mut scores, 1.0);
    for (p, s) in scores.iter().enumerate() {
        let vh = &kv_v[p * kv_dim + kv_head * head_dim..][..head_dim];
        for (o, vi) in out.iter_mut().zip(vh.iter()) {
            *o += s * vi;
        }
    }
    out
}

impl Qwen3MoeRuntime {
    /// One decode step: token and position in, logits out.
    pub fn forward(&mut self, token: usize, pos: usize) -> Result<Vec<f32>, InferenceError> {
        let cfg = self.cfg;
        if pos >= self.kv_context {
            return Err(InferenceError::Unsupported(format!(
                "position {pos} past the runtime context limit of {}",
                cfg.context
            )));
        }
        let mut x = self.embedding(token)?;
        let kv_dim = cfg.kv_dim();
        let group = cfg.n_heads / cfg.n_kv_heads;
        let phase = std::env::var_os("STRATUM_PHASE_STATS").is_some();
        let t0 = std::time::Instant::now();
        let mut attn_us = 0u64;
        let mut moe_us = 0u64;

        for layer in 0..cfg.layers {
            let t_attn = std::time::Instant::now();
            let mut h = x.clone();
            {
                let w = self.vector(&format!("blk.{layer}.attn_norm.weight"))?;
                math::rms_norm(&mut h, &w, cfg.rms_eps);
            }

            let mut attn_matvec_us = 0u64;
            let t_m = std::time::Instant::now();
            let mut qkv = self.pool_matvec_multi(
                &[
                    &format!("blk.{layer}.attn_q.weight"),
                    &format!("blk.{layer}.attn_k.weight"),
                    &format!("blk.{layer}.attn_v.weight"),
                ],
                &h,
            )?;
            attn_matvec_us += t_m.elapsed().as_micros() as u64;
            let mut q = std::mem::take(&mut qkv[0]);
            let mut k = std::mem::take(&mut qkv[1]);
            let v = std::mem::take(&mut qkv[2]);

            {
                let q_norm = self.vector(&format!("blk.{layer}.attn_q_norm.weight"))?;
                let k_norm = self.vector(&format!("blk.{layer}.attn_k_norm.weight"))?;
                for head in 0..cfg.n_heads {
                    math::rms_norm(
                        &mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                        &q_norm,
                        cfg.rms_eps,
                    );
                }
                for head in 0..cfg.n_kv_heads {
                    math::rms_norm(
                        &mut k[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                        &k_norm,
                        cfg.rms_eps,
                    );
                }
            }
            for head in 0..cfg.n_heads {
                math::rope(
                    &mut q[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                    pos,
                    cfg.rope_dim,
                    cfg.rope_base,
                );
            }
            for head in 0..cfg.n_kv_heads {
                math::rope(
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

            // Head width times heads, not n_embd: 32 heads of 128 project
            // back to 2048 through attn_output.
            let mut attn = vec![0f32; cfg.n_heads * cfg.head_dim];
            for head in 0..cfg.n_heads {
                let kv_head = head / group;
                let qh = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                let oh = attend_head(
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

            let t_m = std::time::Instant::now();
            let attn_out =
                self.pool_matvec_one(&format!("blk.{layer}.attn_output.weight"), &attn)?;
            attn_matvec_us += t_m.elapsed().as_micros() as u64;
            ATTN_MATVEC_US.fetch_add(attn_matvec_us, std::sync::atomic::Ordering::Relaxed);
            for (xi, ai) in x.iter_mut().zip(attn_out.iter()) {
                *xi += ai;
            }
            if phase {
                attn_us += t_attn.elapsed().as_micros() as u64;
            }
            let t_moe = std::time::Instant::now();

            let mut h2 = x.clone();
            {
                let w = self.vector(&format!("blk.{layer}.ffn_norm.weight"))?;
                math::rms_norm(&mut h2, &w, cfg.rms_eps);
            }

            let router = self.matvec_inline(&format!("blk.{layer}.ffn_gate_inp.weight"), &h2)?;
            let experts = self.route(&router);
            let routed: std::collections::BTreeMap<usize, Vec<(usize, f32)>> = experts
                .into_iter()
                .map(|(expert, weight)| (expert, vec![(0usize, weight)]))
                .collect();
            let moe = self.expert_ffn_grouped(layer, &routed, std::slice::from_ref(&h2))?;
            for (xi, mi) in x.iter_mut().zip(moe[0].iter()) {
                *xi += mi;
            }
            if phase {
                moe_us += t_moe.elapsed().as_micros() as u64;
            }
        }
        if phase {
            let total = t0.elapsed().as_micros() as u64;
            PHASE_ATTN_US.fetch_add(attn_us, std::sync::atomic::Ordering::Relaxed);
            PHASE_MOE_US.fetch_add(moe_us, std::sync::atomic::Ordering::Relaxed);
            PHASE_GLUE_US.fetch_add(total - attn_us - moe_us, std::sync::atomic::Ordering::Relaxed);
        }

        let mut h = x;
        {
            let w = self.vector("output_norm.weight")?;
            math::rms_norm(&mut h, &w, cfg.rms_eps);
        }
        // Qwen3-MoE ships an untied output head.
        if self.pinned.tensor_info("output.weight").is_some() {
            self.pool_matvec_one("output.weight", &h)
        } else {
            self.pool_matvec_one("token_embd.weight", &h)
        }
    }

    /// Batched prefill: a whole run of prompt tokens in one pass over the
    /// weights. Always-active weights are multiplied against every token
    /// per tile read, and expert slabs are read once per prompt and shared
    /// by every token routed to them, so a prompt of N tokens costs close
    /// to one pass instead of N. KV entries land at positions
    /// `pos0..pos0+tokens.len()`, exactly as the same tokens would in N
    /// [`Self::forward`] calls, and the logits match those calls.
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
        let _n_embd = cfg.n_embd;
        let kv_dim = cfg.kv_dim();
        let group = cfg.n_heads / cfg.n_kv_heads;
        PREFILLING.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut xs: Vec<Vec<f32>> = Vec::with_capacity(tokens.len());
        for &t in tokens {
            xs.push(self.embedding(t)?);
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

            {
                let q_norm = self.vector(&format!("blk.{layer}.attn_q_norm.weight"))?;
                let k_norm = self.vector(&format!("blk.{layer}.attn_k_norm.weight"))?;
                for qi in qs.iter_mut() {
                    for head in 0..cfg.n_heads {
                        math::rms_norm(
                            &mut qi[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                            &q_norm,
                            cfg.rms_eps,
                        );
                    }
                }
                for ki in ks.iter_mut() {
                    for head in 0..cfg.n_kv_heads {
                        math::rms_norm(
                            &mut ki[head * cfg.head_dim..(head + 1) * cfg.head_dim],
                            &k_norm,
                            cfg.rms_eps,
                        );
                    }
                }
            }
            for (i, qi) in qs.iter_mut().enumerate() {
                let pos = pos0 + i;
                for head in 0..cfg.n_heads {
                    math::rope(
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
                    math::rope(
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
                    let mut attn = vec![0f32; cfg.n_heads * cfg.head_dim];
                    for head in 0..cfg.n_heads {
                        let kv_head = head / group;
                        let qh = &q[head * cfg.head_dim..(head + 1) * cfg.head_dim];
                        let oh = attend_head(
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
            let router_logits =
                self.matvec_batch(&format!("blk.{layer}.ffn_gate_inp.weight"), &h2_refs)?;
            let routes: Vec<Vec<(usize, f32)>> =
                router_logits.iter().map(|l| self.route(l)).collect();

            // Group the tokens by chosen expert: each slab is read once and
            // multiplied against every token that selected it.
            let mut routed: std::collections::BTreeMap<usize, Vec<(usize, f32)>> =
                std::collections::BTreeMap::new();
            for (ti, route) in routes.iter().enumerate() {
                for (expert, weight) in route {
                    routed.entry(*expert).or_default().push((ti, *weight));
                }
            }
            let moe = self.expert_ffn_grouped(layer, &routed, &h2s)?;
            for (x, m) in xs.iter_mut().zip(moe.into_iter()) {
                for (xi, mi) in x.iter_mut().zip(m.iter()) {
                    *xi += mi;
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
        let h_refs: Vec<&[f32]> = hs.iter().map(|h| h.as_slice()).collect();
        PREFILLING.store(false, std::sync::atomic::Ordering::Relaxed);
        // Qwen3-MoE ships an untied output head.
        if self.pinned.tensor_info("output.weight").is_some() {
            self.matvec_batch("output.weight", &h_refs)
        } else {
            self.matvec_batch("token_embd.weight", &h_refs)
        }
    }

    /// Greedy generation with a cancellation check called before every
    /// generated token.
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
        self.repin_by_frequency();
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
            if out.len() % 32 == 0 {
                self.repin_by_frequency();
            }
        }
        self.counters.decode_tokens += out.len() as u64;
        self.counters.decode_us += t_decode.elapsed().as_micros() as u64;
        Ok(out)
    }

    pub fn generate_ids(&mut self, prompt: &[usize], max_tokens: usize) -> Result<Vec<usize>, InferenceError> {
        self.generate_ids_checked(prompt, max_tokens, &|| false)
    }

    /// Turn on environment-configured sampling unless the caller pinned
    /// greedy decoding with `STRATUM_GREEDY=1`.
    pub fn enable_default_sampling(&mut self) {
        enable_default_sampling(&mut self.sampling);
    }

    /// Encode, generate, decode: the engine's user-visible behaviour.
    pub fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String, InferenceError> {
        enable_default_sampling(&mut self.sampling);
        let ids = self.tokenizer.chat_prompt(prompt);
        let new = self.generate_ids(&ids, max_tokens)?;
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
        let new = self.generate_ids(&ids, max_tokens)?;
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
    const EXPERTS: usize = 3;
    const EXPERTS_USED: usize = 2;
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

    /// (dims, data) for every tensor in the synthetic qwen3moe file.
    fn tensor_set() -> Vec<(String, Vec<u64>, Vec<f32>)> {
        let mut t: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        t.push((
            "token_embd.weight".into(),
            vec![N_EMBD as u64, VOCAB as u64],
            weights(1, N_EMBD * VOCAB),
        ));
        t.push(("output_norm.weight".into(), vec![N_EMBD as u64], weights(2, N_EMBD)));
        t.push((
            "output.weight".into(),
            vec![N_EMBD as u64, VOCAB as u64],
            weights(3, N_EMBD * VOCAB),
        ));
        for l in 0..LAYERS {
            let seed = 100 + l as u64 * 20;
            t.push((
                format!("blk.{l}.attn_q.weight"),
                vec![N_EMBD as u64, (N_HEADS * HEAD_DIM) as u64],
                weights(seed, N_EMBD * N_HEADS * HEAD_DIM),
            ));
            t.push((
                format!("blk.{l}.attn_k.weight"),
                vec![N_EMBD as u64, (N_KV * HEAD_DIM) as u64],
                weights(seed + 1, N_EMBD * N_KV * HEAD_DIM),
            ));
            t.push((
                format!("blk.{l}.attn_v.weight"),
                vec![N_EMBD as u64, (N_KV * HEAD_DIM) as u64],
                weights(seed + 2, N_EMBD * N_KV * HEAD_DIM),
            ));
            t.push((
                format!("blk.{l}.attn_output.weight"),
                vec![N_EMBD as u64, (N_HEADS * HEAD_DIM) as u64],
                weights(seed + 3, N_EMBD * N_HEADS * HEAD_DIM),
            ));
            t.push((
                format!("blk.{l}.attn_norm.weight"),
                vec![N_EMBD as u64],
                weights(seed + 4, N_EMBD),
            ));
            t.push(("blk.{l}.attn_q_norm.weight".replace("{l}", &l.to_string()), vec![HEAD_DIM as u64], weights(seed + 9, HEAD_DIM)));
            t.push(("blk.{l}.attn_k_norm.weight".replace("{l}", &l.to_string()), vec![HEAD_DIM as u64], weights(seed + 10, HEAD_DIM)));
            t.push((
                format!("blk.{l}.ffn_norm.weight"),
                vec![N_EMBD as u64],
                weights(seed + 8, N_EMBD),
            ));
            // Router, stored transposed: [n_embd, experts].
            t.push((
                format!("blk.{l}.ffn_gate_inp.weight"),
                vec![N_EMBD as u64, EXPERTS as u64],
                weights(seed + 5, N_EMBD * EXPERTS),
            ));
            // Expert slabs: 3-D tensors, expert index slowest. In GGUF dim
            // order a gate/up slab is [n_embd, ffn, experts], a down slab
            // is [ffn, n_embd, experts].
            let mut gate = Vec::new();
            let mut up = Vec::new();
            let mut down = Vec::new();
            for e in 0..EXPERTS {
                gate.extend(weights(seed + 100 + e as u64 * 3, N_EMBD * FFN));
                up.extend(weights(seed + 101 + e as u64 * 3, N_EMBD * FFN));
                down.extend(weights(seed + 102 + e as u64 * 3, FFN * N_EMBD));
            }
            t.push((
                format!("blk.{l}.ffn_gate_exps.weight"),
                vec![N_EMBD as u64, FFN as u64, EXPERTS as u64],
                gate,
            ));
            t.push((
                format!("blk.{l}.ffn_up_exps.weight"),
                vec![N_EMBD as u64, FFN as u64, EXPERTS as u64],
                up,
            ));
            t.push((
                format!("blk.{l}.ffn_down_exps.weight"),
                vec![FFN as u64, N_EMBD as u64, EXPERTS as u64],
                down,
            ));
        }
        t
    }

    pub(crate) fn write_qwen3moe_gguf(path: &std::path::Path) -> HashMap<String, Vec<f32>> {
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
            b.extend_from_slice(&("qwen3moe".len() as u64).to_le_bytes());
            b.extend_from_slice(b"qwen3moe");
            b
        });
        kv_n += 1;
        for (k, v) in [
            ("qwen3moe.block_count", u32kv(LAYERS as u32)),
            ("qwen3moe.embedding_length", u32kv(N_EMBD as u32)),
            ("qwen3moe.attention.head_count", u32kv(N_HEADS as u32)),
            ("qwen3moe.attention.head_count_kv", u32kv(N_KV as u32)),
            ("qwen3moe.attention.key_length", u32kv(HEAD_DIM as u32)),
            ("qwen3moe.expert_count", u32kv(EXPERTS as u32)),
            ("qwen3moe.expert_used_count", u32kv(EXPERTS_USED as u32)),
            ("qwen3moe.expert_feed_forward_length", u32kv(FFN as u32)),
            ("qwen3moe.rope.dimension_count", u32kv(HEAD_DIM as u32)),
            ("qwen3moe.context_length", u32kv(CONTEXT as u32)),
            ("qwen3moe.attention.layer_norm_rms_epsilon", f32kv(1e-6)),
            ("qwen3moe.rope.freq_base", f32kv(10_000.0)),
            ("tokenizer.ggml.bos_token_id", u32kv(2)),
            ("tokenizer.ggml.eos_token_id", u32kv(1)),
        ] {
            kv(&mut out, k, &v);
            kv_n += 1;
        }
        let pieces: Vec<String> = (0..VOCAB).map(|i| format!("tok{i}")).collect();
        let piece_refs: Vec<&str> = pieces.iter().map(|s| s.as_str()).collect();
        kv(&mut out, "tokenizer.ggml.tokens", &str_arr(&piece_refs));
        kv_n += 1;
        kv(&mut out, "tokenizer.ggml.scores", &f32_arr(&vec![0.0; VOCAB]));
        kv_n += 1;
        kv(&mut out, "tokenizer.ggml.token_type", &i32_arr(&vec![1; VOCAB]));
        kv_n += 1;
        out[kv_count_offset..kv_count_offset + 8].copy_from_slice(&kv_n.to_le_bytes());

        let mut rel = 0u64;
        for (name, dims, _data) in &tensors {
            let bytes: u64 = dims.iter().product::<u64>() * 4;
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
    /// correctness reference, written from the Qwen3-MoE definition (per-head
    /// QK-norm before RoPE, router softmax over all experts with the top-k
    /// weights renormalised, untied head) — not from the runtime.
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
                rms(&mut h, &g("attn_norm.weight"), 1e-6);
                let mut q = mv(&g("attn_q.weight"), &h, N_HEADS * HEAD_DIM, N_EMBD);
                let mut k = mv(&g("attn_k.weight"), &h, kv_dim, N_EMBD);
                let v = mv(&g("attn_v.weight"), &h, kv_dim, N_EMBD);
                // Per-head QK-norm, then RoPE.
                let qn = g("attn_q_norm.weight");
                let kn = g("attn_k_norm.weight");
                for head in 0..N_HEADS {
                    let mut qh = q[head * HEAD_DIM..(head + 1) * HEAD_DIM].to_vec();
                    rms(&mut qh, &qn, 1e-6);
                    rope(&mut qh, pos, HEAD_DIM, 10_000.0);
                    q[head * HEAD_DIM..(head + 1) * HEAD_DIM].copy_from_slice(&qh);
                }
                for head in 0..N_KV {
                    let mut kh = k[head * HEAD_DIM..(head + 1) * HEAD_DIM].to_vec();
                    rms(&mut kh, &kn, 1e-6);
                    rope(&mut kh, pos, HEAD_DIM, 10_000.0);
                    k[head * HEAD_DIM..(head + 1) * HEAD_DIM].copy_from_slice(&kh);
                }
                for head in 0..N_KV {
                    kv[l][pos][head * HEAD_DIM..(head + 1) * HEAD_DIM]
                        .copy_from_slice(&k[head * HEAD_DIM..(head + 1) * HEAD_DIM]);
                    kv[l][pos][kv_dim + head * HEAD_DIM..kv_dim + (head + 1) * HEAD_DIM]
                        .copy_from_slice(&v[head * HEAD_DIM..(head + 1) * HEAD_DIM]);
                }
                let mut attn = vec![0.0; N_HEADS * HEAD_DIM];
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
                        let vh =
                            &kv[l][p][kv_dim + kv_head * HEAD_DIM..kv_dim + (kv_head + 1) * HEAD_DIM];
                        for (o, vi) in attn[head * HEAD_DIM..(head + 1) * HEAD_DIM]
                            .iter_mut()
                            .zip(vh.iter())
                        {
                            *o += s * vi;
                        }
                    }
                }
                let attn_out = mv(&g("attn_output.weight"), &attn, N_EMBD, N_HEADS * HEAD_DIM);
                for (xi, ai) in x.iter_mut().zip(attn_out.iter()) {
                    *xi += ai;
                }

                let mut h2 = x.clone();
                rms(&mut h2, &g("ffn_norm.weight"), 1e-6);
                // Router: row-major [experts, n_embd] over the stored
                // transposed [n_embd, experts].
                let router_w = g("ffn_gate_inp.weight");
                let mut router_logits: Vec<f64> = (0..EXPERTS)
                    .map(|e| {
                        (0..N_EMBD)
                            .map(|c| router_w[e * N_EMBD + c] as f64 * h2[c])
                            .sum::<f64>()
                    })
                    .collect();
                let mx = router_logits
                    .iter()
                    .cloned()
                    .fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = router_logits.iter().map(|s| (s - mx).exp()).sum();
                for s in router_logits.iter_mut() {
                    *s = (*s - mx).exp() / sum;
                }
                let mut ranked: Vec<(usize, f64)> =
                    router_logits.iter().copied().enumerate().collect();
                ranked.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                let picked = &ranked[..EXPERTS_USED];
                let wsum: f64 = picked.iter().map(|(_, p)| *p).sum();
                let mut moe = vec![0.0; N_EMBD];
                for &(e, p) in picked {
                    let weight = p / wsum;
                    let gate = mv(
                        &g("ffn_gate_exps.weight")[e * N_EMBD * FFN..(e + 1) * N_EMBD * FFN],
                        &h2,
                        FFN,
                        N_EMBD,
                    );
                    let up = mv(
                        &g("ffn_up_exps.weight")[e * N_EMBD * FFN..(e + 1) * N_EMBD * FFN],
                        &h2,
                        FFN,
                        N_EMBD,
                    );
                    let act: Vec<f64> = gate
                        .iter()
                        .zip(up.iter())
                        .map(|(a, b)| a / (1.0 + (-a).exp()) * b)
                        .collect();
                    let down = mv(
                        &g("ffn_down_exps.weight")[e * FFN * N_EMBD..(e + 1) * FFN * N_EMBD],
                        &act,
                        N_EMBD,
                        FFN,
                    );
                    for (m, d) in moe.iter_mut().zip(down.iter()) {
                        *m += weight * d;
                    }
                }
                for (xi, mi) in x.iter_mut().zip(moe.iter()) {
                    *xi += mi;
                }
            }
            let mut h = x.clone();
            rms(&mut h, &w["output_norm.weight"], 1e-6);
            logits = mv(&w["output.weight"], &h, VOCAB, N_EMBD);
        }
        logits
    }

    fn open_synthetic(
        tag: &str,
    ) -> (std::path::PathBuf, Qwen3MoeRuntime, HashMap<String, Vec<f32>>) {
        let dir = std::env::var_os("STRATUM_TEST_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(std::path::PathBuf::from))
            })
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("stratum-qwen3moe-{}-{}.gguf", std::process::id(), tag));
        let w = write_qwen3moe_gguf(&p);
        let rt = Qwen3MoeRuntime::open_with(&p, usize::MAX, 0, false, u64::MAX).unwrap();
        (p, rt, w)
    }

    #[test]
    fn config_matches_the_written_model() {
        let (p, rt, _w) = open_synthetic("cfg");
        assert_eq!(rt.cfg.layers, LAYERS);
        assert_eq!(rt.cfg.n_embd, N_EMBD);
        assert_eq!(rt.cfg.head_dim, HEAD_DIM);
        assert_eq!(rt.cfg.kv_dim(), N_KV * HEAD_DIM);
        assert_eq!(rt.cfg.experts, EXPERTS);
        assert_eq!(rt.cfg.experts_used, EXPERTS_USED);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn router_picks_top_k_and_renormalises() {
        let (p, rt, _w) = open_synthetic("route");
        let picked = rt.route(&[1.0, 3.0, 2.0]);
        assert_eq!(picked.len(), EXPERTS_USED);
        let ids: Vec<usize> = picked.iter().map(|(i, _)| *i).collect();
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1], 2);
        let sum: f32 = picked.iter().map(|(_, p)| *p).sum();
        assert!((sum - 1.0).abs() < 1e-5, "weights sum to {sum}");
        assert!(picked[0].1 > picked[1].1);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn expert_slab_metadata_addresses_each_expert() {
        let (p, rt, _w) = open_synthetic("slab");
        let gate0 = rt.expert_meta("blk.0.ffn_gate_exps.weight", 0).unwrap();
        let gate1 = rt.expert_meta("blk.0.ffn_gate_exps.weight", 1).unwrap();
        assert_eq!(gate0.rows, FFN as u64);
        assert_eq!(gate0.cols, N_EMBD as u64);
        assert_eq!(
            gate1.offset - gate0.offset,
            (FFN * N_EMBD * 4) as u64,
            "expert slabs are contiguous"
        );
        let down2 = rt.expert_meta("blk.0.ffn_down_exps.weight", 2).unwrap();
        assert_eq!(down2.rows, N_EMBD as u64);
        assert_eq!(down2.cols, FFN as u64);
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
    fn forward_batch_matches_sequential_forward() {
        let (p, mut rt, _w) = open_synthetic("batch");
        let tokens = vec![5usize, 2, 9, 2, 5, 11];
        let mut sequential: Vec<Vec<f32>> = Vec::new();
        for (i, &t) in tokens.iter().enumerate() {
            sequential.push(rt.forward(t, i).unwrap());
        }
        let (p2, mut rt2, _w2) = open_synthetic("batch2");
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
    fn forward_batch_never_reads_more_than_sequential() {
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
    fn kv_state_advances_across_positions() {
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
    fn counters_track_the_planned_path() {
        let (p, mut rt, _w) = open_synthetic("counters");
        let out = rt.generate_ids(&[3usize, 7, 1], 4).unwrap();
        let c = rt.counters;
        assert!(c.matvecs > 0);
        assert!(c.tiles >= c.matvecs);
        assert!(c.bytes_read > 0);
        assert_eq!(c.decode_tokens, out.len() as u64);
        std::fs::remove_file(p).ok();
    }

    #[test]
    fn ram_budget_pins_experts_round_robin() {
        let dir = std::env::var_os("STRATUM_TEST_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(std::path::PathBuf::from))
            })
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!(
            "stratum-qwen3moe-{}-pin.gguf",
            std::process::id()
        ));
        let w = write_qwen3moe_gguf(&p);
        // Tiny model: each expert slab is 1536 bytes (24 rows x 64). The
        // always-active weights are every non-expert tensor; the budget
        // covers them first, then whole slabs round-robin by expert index
        // so every layer keeps the same experts pinned.
        let always: u64 = w
            .iter()
            .filter(|(n, _)| !n.contains("exps"))
            .map(|(_, d)| d.len() as u64 * 4)
            .sum();
        // Default for a MoE model: no slab pinning, the page cache keeps
        // the hot set.
        let rt =
            Qwen3MoeRuntime::open_with_pinning(&p, usize::MAX, 0, false, always + 6144, None)
                .unwrap();
        assert_eq!(rt.pinned_slabs, 0);
        assert_eq!(rt.pinned_bytes, always);
        // Asked for the budget fill: whole slabs round-robin by expert
        // index so every layer keeps the same experts pinned.
        let rt =
            Qwen3MoeRuntime::open_with_pinning(&p, usize::MAX, 0, false, always + 6144, Some(true))
                .unwrap();
        assert_eq!(rt.pinned_slabs, 4);
        assert_eq!(rt.total_slabs, LAYERS * 3 * EXPERTS);
        assert!(rt.expert_pinned[0][0][0], "layer 0 gate e0 pinned");
        assert!(rt.expert_pinned[1][0][0], "layer 1 gate e0 pinned");
        assert!(rt.expert_pinned[0][1][0], "3rd slab: layer 0 up e0 pinned");
        assert!(rt.expert_pinned[1][1][0], "4th slab: layer 1 up e0 pinned");
        assert!(!rt.expert_pinned[0][2][0], "5th slab beyond budget");
        assert!(!rt.expert_pinned[0][0][1], "e1 is after e0 in round-robin order");
        // Everything fits: every slab pinned.
        let full = Qwen3MoeRuntime::open_with_pinning(
            &p,
            usize::MAX,
            0,
            false,
            u64::MAX,
            Some(true),
        )
        .unwrap();
        assert_eq!(full.pinned_slabs, full.total_slabs);
        assert!(full.expert_pinned[LAYERS - 1][2][EXPERTS - 1]);
        // Forward still matches the reference with a partial pin: the pin
        // changes where bytes come from, never the math.
        let mut part =
            Qwen3MoeRuntime::open_with(&p, usize::MAX, 0, false, always + 6144).unwrap();
        let last = part.forward(5, 0).unwrap();
        let expected = reference_logits(&w, &[5]);
        for (a, b) in last.iter().zip(expected.iter()) {
            assert!(((*a as f64) - b).abs() < 5e-3);
        }
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn position_past_context_is_rejected() {
        let (p, mut rt, _w) = open_synthetic("ctx");
        let err = rt.forward(1, CONTEXT).unwrap_err();
        assert!(matches!(err, InferenceError::Unsupported(_)));
        std::fs::remove_file(p).ok();
    }
}

/// The container's memory limit, when one is set: the cgroup v2 `max`
/// value, falling back to cgroup v1. `None` when unlimited or unknown.
fn system_memory_limit_bytes() -> Option<u64> {
    if let Ok(txt) = std::fs::read_to_string("/sys/fs/cgroup/memory.max") {
        let txt = txt.trim();
        if txt != "max" {
            return txt.parse::<u64>().ok();
        }
    }
    if let Ok(txt) = std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes") {
        let v: u64 = txt.trim().parse().unwrap_or(u64::MAX);
        if v < (1 << 60) {
            return Some(v);
        }
    }
    None
}
