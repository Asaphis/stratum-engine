# Stratum

**Storage-first LLM inference.** Stratum runs models larger than RAM by reading
only the weights each token actually needs from disk.

The premise: storage is cheap and plentiful, RAM is not. A GPU box is limited by
VRAM — if the model does not fit, it does not run. Stratum treats storage as the
memory that holds the model and RAM as a small working buffer, so the ceiling
becomes disk size instead of memory size.

> **Status: the storage-to-compute architecture is built and tested end to end.**
> Every weight read goes through one path — planner → buffer-pool lease → ranged
> read → compute → release — and a real llama model generates coherent text with
> no weights resident. The older Gemma prototype (`model.rs`, `pipeline.rs`,
> `tier.rs`) still exists alongside the new runtime and is clearly separate.

## What exists

| Component | What it is |
|---|---|
| `storage/` | The storage contract: a source reports its length and fills caller buffers at a byte offset — nothing more. `FileWeightSource` (O_DIRECT, 4096-byte alignment), a GGUF adapter, and a mock source for tests. |
| `buffer_pool.rs` | A fixed pool of aligned buffers with a declared byte bound, leased per read, with backpressure when exhausted. Dropped leases release their slot on every path, including errors and cancellation. |
| `planner.rs` | Turns a matvec over a stored tensor into bounded byte-range tiles that each fit one pool slot. |
| `executor.rs` | Runs a planned matvec tile by tile: lease, read, compute, release. Tiles are split across parallel workers — one leased slot each, disjoint accumulators summed in deterministic order. Reports tiles, bytes read, storage time, compute time. |
| `architectures/llama.rs` | The full llama graph on the new runtime: GQA, RoPE, SwiGLU, per-layer KV cache, greedy decode. Correctness is gated by an independent f64 reference implementation of the whole forward pass. |
| `accounting.rs` | Memory budget by category (weight pool, KV state, activations, metadata) and performance counters with prefill and decode kept separate. |
| `scheduler.rs` | A bounded request queue feeding one runtime, with per-request cancellation between tokens. Requests execute one at a time; cross-request batching is deliberately not claimed. |
| `server.rs` + `json.rs` | A std-only OpenAI-compatible HTTP API over the same scheduler. |

## Measured

From the new end-to-end path, decoding `stories260K` (a real llama model, F32)
from this repository's CI-style sandbox storage with O_DIRECT:

| | |
|---|---|
| Storage share of decode time | 97.7% |
| Bytes read per generated token | 1.23 MB (all weights, once per token) |
| Average tile read | 3,885 bytes |
| Decode speed | 68–77 tok/s (sandbox NVMe) |

These are measurements of this path on this hardware, not constants. Reproduce
with `stratum perf` — it prints the memory budget and the counters for your
disk. Historical figures from earlier machines (≈500–740 MB/s cold O_DIRECT)
set the ceiling; they are not predictions of engine speed.

The memory budget is computed from geometry, not observed after the fact: a
run of `stories260K` declares 2.52 MiB total (0.01 weight pool, 2.50 KV state,
~0 activations, 0.01 metadata) — the model file is 1.1 MB, and a multi-GB model
would still cost only its KV state plus the small pool.

## Usage

```bash
cargo build --release

# Storage ceiling for a file: sets the budget everything else must live in.
./target/release/stratum bench /path/to/model.gguf

# Inspect a GGUF
./target/release/stratum meta /path/to/model.gguf

# Generate with the storage-to-compute runtime (llama-family GGUF)
./target/release/stratum infer /path/to/model.gguf --prompt "Once upon a time" --tokens 32

# Memory budget + measured performance for one run
./target/release/stratum perf /path/to/model.gguf --tokens 32

# Interactive chat (same scheduler)
./target/release/stratum chat /path/to/model.gguf

# OpenAI-compatible API, loopback only
./target/release/stratum serve /path/to/model.gguf --port 8080
#   POST /v1/chat/completions   GET /v1/models   GET /stats
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":16}'
```

## Design

| Component | Approach |
|---|---|
| **Storage** | One small contract (`WeightSource`): length plus exact byte ranges into caller-owned buffers. Local O_DIRECT today; any backing store can sit behind the same contract. |
| **Memory** | A declared byte bound for the weight pool, set at open, never grown. Leases carry the bound; the pool applies backpressure. KV cache and activations are accounted separately and explicitly limited. |
| **Compute** | Tile-by-tile matvec with fused decode+reduce (no full-tile f32 scratch), executed by parallel workers — reads and compute both scale with the worker count (`--threads`, default: cores capped at 8). One leased slot per worker keeps the pool bound `slots × 4 MiB`, constant as the model grows. |
| **Scheduling** | Bounded queue, per-request state, cancellation between tokens. Batching comes only when requests can be aligned so one read serves several of them without corrupting any output. |
| **Server** | OpenAI-compatible HTTP as a thin wrapper over the scheduler — no second inference path. |

## Roadmap

- [x] Storage contract, O_DIRECT file source, GGUF adapter, mock source
- [x] Buffer pool with declared byte bound, leases, backpressure
- [x] Tile planner and matvec executor
- [x] Llama model graph with an independent-reference correctness gate
- [x] Memory accounting and measured performance (`stratum perf`)
- [x] Bounded scheduler with cancellation and concurrency measurements
- [x] CLI chat and OpenAI-compatible API
- [ ] Read/compute overlap and prefetch-depth tuning from the baseline counters
- [ ] Cross-request batching aligned by layer
- [x] Quantized tensor types: Q8_0, Q4_K, Q5_K, Q6_K (verified bit-exact against the llama.cpp reference on real models)
- [x] Qwen3-MoE graph: top-k router over streamed expert slabs, per-head QK-norm, untied head — Qwen3-30B-A3B Q4_K_M runs end-to-end (17.4 GB file, ~1.8 GiB of RAM)
- [ ] MoE routing → expert prefetch lists (where the architecture pays off most)
- [ ] More model families (the old Gemma prototype is the first candidate to port)
- [ ] `stratum pull` — fetch a model into a directory

## Model support

The engine ships **without weights**. Support is bounded by **architecture**,
not size or brand: each model family has its own graph shape and must be
implemented against the same storage contract. Llama-family GGUF (F32/F16/BF16,
plus the K-quants) and Qwen3-MoE (`qwen3moe`) are complete paths; the memory
cost is bounded by context length, not model size, which is the point of the
architecture. On a MoE model the always-active weights go through the page
cache and the selected expert slabs stream from storage, so a 30B-A3B model
runs in under 2 GiB of RAM.

## Licence

MIT.
