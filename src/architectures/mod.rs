//! Model families served by the runtime. Each architecture maps its graph
//! onto the planner, pool, and endpoint contracts; nothing here reads
//! storage directly except through a `WeightSource`.
pub mod llama;
pub mod qwen3_moe;

use crate::accounting::{MemoryReport, PerfCounters};
use crate::buffer_pool::PoolCounters;
use crate::gguf::Gguf;
use crate::tokenizer::Tokenizer;
use std::path::Path;

/// Which runtime a model file opens as, chosen from its stored
/// `general.architecture`. Every command drives the model through this
/// dispatch; the graph behind each variant is the architecture's own.
pub enum AnyRuntime {
    Llama(llama::LlamaRuntime),
    Qwen3Moe(qwen3_moe::Qwen3MoeRuntime),
}

impl AnyRuntime {
    /// Open a GGUF model with the shared runtime knobs, dispatching on the
    /// architecture it declares. `ram_budget` bytes of weights are pinned
    /// through the page cache when the architecture can use it (MoE models
    /// split the budget between always-active weights and expert slabs).
    pub fn open_with(
        path: &Path,
        max_context: usize,
        threads: usize,
        cached: bool,
        ram_budget: u64,
    ) -> Result<Self, String> {
        let gguf = Gguf::open(path).map_err(|e| format!("reading {path:?}: {e}"))?;
        let arch = gguf
            .meta_str("general.architecture")
            .ok_or_else(|| format!("{path:?} declares no general.architecture"))?
            .to_string();
        drop(gguf);
        match arch.as_str() {
            "llama" | "qwen2" | "mistral" => {
                llama::LlamaRuntime::open_with(path, max_context, threads, cached, ram_budget)
                    .map(Self::Llama)
                    .map_err(|e| e.to_string())
            }
            "qwen3moe" => {
                qwen3_moe::Qwen3MoeRuntime::open_with(
                    path,
                    max_context,
                    threads,
                    cached,
                    ram_budget,
                )
                .map(Self::Qwen3Moe)
                .map_err(|e| e.to_string())
            }
            other => Err(format!(
                "architecture {other} has no runtime yet (supported: llama, qwen2, mistral, qwen3moe)"
            )),
        }
    }

    /// What the RAM budget covers, for the perf banner.
    pub fn pin_summary(&self) -> String {
        match self {
            Self::Llama(rt) => {
                if rt.cached {
                    "all weights pinned in page cache".into()
                } else {
                    format!(
                        "{:.2} GiB pinned, rest streams",
                        rt.pinned_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    )
                }
            }
            Self::Qwen3Moe(rt) => rt.pin_summary(),
        }
    }

    /// Per layer, per expert: token-routing counts collected this run.
    pub fn expert_hits(&self) -> &[Vec<u64>] {
        match self {
            Self::Llama(_) => &[],
            Self::Qwen3Moe(rt) => rt.expert_hits(),
        }
    }

    /// Decode-phase wall-clock split (attention, MoE, glue), for
    /// `STRATUM_PHASE_STATS=1`.
    pub fn phase_stats(&self) -> (u64, u64, u64) {
        match self {
            Self::Llama(_) => (0, 0, 0),
            Self::Qwen3Moe(_rt) => qwen3_moe::phase_stats(),
        }
    }

    /// One-line description of the model geometry, for command banners.
    pub fn model_summary(&self) -> String {
        match self {
            Self::Llama(rt) => format!(
                "{} layers, {} embd, {} heads ({} kv), ctx {}",
                rt.cfg.layers, rt.cfg.n_embd, rt.cfg.n_heads, rt.cfg.n_kv_heads, rt.cfg.context
            ),
            Self::Qwen3Moe(rt) => format!(
                "{} layers, {} embd, {} heads ({} kv), {} experts ({} used), ctx {}",
                rt.cfg.layers,
                rt.cfg.n_embd,
                rt.cfg.n_heads,
                rt.cfg.n_kv_heads,
                rt.cfg.experts,
                rt.cfg.experts_used,
                rt.cfg.context
            ),
        }
    }

    pub fn prompt_tokens(&self, prompt: &str) -> usize {
        match self {
            Self::Llama(rt) => rt.prompt_tokens(prompt),
            Self::Qwen3Moe(rt) => rt.prompt_tokens(prompt),
        }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        match self {
            Self::Llama(rt) => &rt.tokenizer,
            Self::Qwen3Moe(rt) => &rt.tokenizer,
        }
    }

    pub fn kv_context(&self) -> usize {
        match self {
            Self::Llama(rt) => rt.kv_context(),
            Self::Qwen3Moe(rt) => rt.kv_context(),
        }
    }

    pub fn threads(&self) -> usize {
        match self {
            Self::Llama(rt) => rt.threads,
            Self::Qwen3Moe(rt) => rt.threads,
        }
    }

    pub fn cached(&self) -> bool {
        match self {
            Self::Llama(rt) => rt.cached,
            Self::Qwen3Moe(rt) => rt.cached,
        }
    }

    pub fn memory_report(&self) -> MemoryReport {
        match self {
            Self::Llama(rt) => rt.memory_report(),
            Self::Qwen3Moe(rt) => rt.memory_report(),
        }
    }

    pub fn pool_counters(&self) -> PoolCounters {
        match self {
            Self::Llama(rt) => rt.pool_counters(),
            Self::Qwen3Moe(rt) => rt.pool_counters(),
        }
    }

    pub fn counters(&self) -> &PerfCounters {
        match self {
            Self::Llama(rt) => &rt.counters,
            Self::Qwen3Moe(rt) => &rt.counters,
        }
    }

    pub fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<String, String> {
        match self {
            Self::Llama(rt) => rt.generate(prompt, max_tokens).map_err(|e| e.to_string()),
            Self::Qwen3Moe(rt) => rt.generate(prompt, max_tokens).map_err(|e| e.to_string()),
        }
    }

    pub fn generate_raw(&mut self, prompt: &str, max_tokens: usize) -> Result<String, String> {
        match self {
            Self::Llama(rt) => rt.generate_raw(prompt, max_tokens).map_err(|e| e.to_string()),
            Self::Qwen3Moe(rt) => rt.generate_raw(prompt, max_tokens).map_err(|e| e.to_string()),
        }
    }

    pub fn generate_ids_checked(
        &mut self,
        prompt: &[usize],
        max_tokens: usize,
        stop: &dyn Fn() -> bool,
    ) -> Result<Vec<usize>, String> {
        match self {
            Self::Llama(rt) => rt
                .generate_ids_checked(prompt, max_tokens, stop)
                .map_err(|e| e.to_string()),
            Self::Qwen3Moe(rt) => rt
                .generate_ids_checked(prompt, max_tokens, stop)
                .map_err(|e| e.to_string()),
        }
    }

    /// Greedy speculative decoding with a llama-arch draft model. Only the
    /// llama architecture implements it today; the draft must declare the
    /// same vocabulary as the target.
    pub fn generate_speculative_raw(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        draft: &mut AnyRuntime,
        draft_tokens: usize,
    ) -> Result<String, String> {
        match (self, draft) {
            (Self::Llama(target), Self::Llama(draft)) => target
                .generate_speculative_raw(prompt, max_tokens, draft, draft_tokens)
                .map_err(|e| e.to_string()),
            _ => Err("speculative decoding needs llama-architecture models".into()),
        }
    }

    /// Turn on environment-configured sampling for runtimes that default to
    /// greedy. Server request paths call this once per runtime.
    pub fn enable_default_sampling(&mut self) {
        match self {
            Self::Llama(rt) => rt.enable_default_sampling(),
            Self::Qwen3Moe(rt) => rt.enable_default_sampling(),
        }
    }
}
