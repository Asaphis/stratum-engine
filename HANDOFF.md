# Stratum: storage-to-compute inference architecture and implementation handoff

**Purpose:** This is the working specification for rebuilding Stratum in this repository. A new AI or engineer should be able to start from this document, inspect the listed source files, and implement the next milestone without asking the owner to repeat the project goal.

**Repository:** [`Asaphis/stratum-engine`](https://github.com/Asaphis/stratum-engine)  
**Source of truth:** `main`  
**Repository revision inspected for this handoff:** `e35c96a922dc2fa1be5ecde6ce82a1f38a508de1`  
**Written:** 2026-12-18  
**Owner:** Husse Ferix (`Asaphis` on GitHub)

This handoff replaces an older, model-debugging-focused `HANDOFF.md`. The old document mixed useful model facts with outdated GitHub state, unresolved numerical hypotheses, and stale instructions to continue expensive runs against the prototype. This document re-centres the work on the requested storage-to-compute architecture. It distinguishes facts in the repository from goals, proposed design, and work that has not been done.

## Read this first: the goal and the implementation rule

Stratum is the owner's own inference engine. Its defining goal is to make a model usable even when the complete model weights do not fit in RAM. The model's durable weights live in storage. Stratum plans the byte ranges needed for computation, transfers bounded tiles into reusable working buffers, and sends those tiles to a compute endpoint. RAM is a managed working resource, not the only place the complete model can live.

The rebuild must change the system's architecture, not just improve the current Gemma output or wrap the current CLI in a chat UI. Keep the work in `Asaphis/stratum-engine`. The end state must be integrated on `main`; do not leave the actual rebuild stranded in a disconnected local workspace or an unmerged branch. Keep the repository buildable at each milestone and publish progress in small, understandable commits.

Start with a mock weight source and synthetic operations. Do not begin by downloading a huge model, rerunning the long Gemma generation, tuning its tokenizer again, or spending time on the old forward-pass fault. Those tasks do not prove that the new storage, planning, buffer, and compute contracts work. The old inference path is a prototype to learn from and selectively reuse, not the architecture that the new design must preserve.

When reporting progress, say plainly which files changed, which tests ran, what is on GitHub, and what remains. Never describe a plan as an implemented feature. Never call token IDs an answer. Do not quote performance as an engine result unless it was measured on the stated engine path and hardware.

## What the owner is trying to build

The owner wants an inference engine that lets a person use a model larger than the machine's RAM by keeping model weights in abundant storage and moving only the needed portions through a controlled working set. The user should be able to ask a normal question and receive decoded natural-language output. Stratum is the engine that loads and runs models; a terminal chat command or HTTP API is a client interface to that engine, not the engine itself.

The intended trade is storage capacity for model residency. A machine with modest RAM should be able to host a larger model file than would fit in that RAM. More or faster RAM can improve caching and working-set capacity. Storage characteristics, transfer planning, compute throughput, and reuse influence response time. A large storage device by itself does not make weights arrive instantly, and the engine must measure the actual system rather than assume a speed.

The owner has repeatedly asked that the system process complex or long questions correctly, including arithmetic and prompts containing contradictions. For example, a response to “If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets? Explain step by step” should reason from the stated production rate and explain that it remains 5 minutes under the same assumptions. The inference engine must faithfully execute the selected model and return usable text. Storage architecture does not by itself add knowledge or guarantee a model's reasoning quality; quality must be evaluated separately from I/O correctness.

The owner's ideas, retained as requirements, are:

1. Build and own an inference engine rather than abandon the desired model just because it is large.
2. Let storage hold weights that do not fit in RAM; do not make full-model residency in RAM a prerequisite for execution.
3. Use RAM and storage together. Use RAM where it accelerates active work, while keeping the full model in storage.
4. Give the engine a predictable, configurable amount of working memory. A throttled or slower storage provider should affect service time, not corrupt execution or cause unbounded memory growth.
5. Make storage, memory, planning, and computation parts of one inference architecture. Do not treat a chat interface as a substitute for the engine.
6. Return decoded answers in plain language at the user-facing layer, not only token IDs.
7. Investigate and measure bottlenecks before claiming a limit or promising a speed.
8. Explain what is being built, why each step advances the architecture, and what has actually been completed.
9. Build and test inexpensive synthetic paths before costly full-model runs.
10. Keep the selected GitHub repository as the source of truth and get the completed rebuild onto `main`.

## Important boundaries and clarifications

“Storage-to-compute” means that storage is the durable source of model weight bytes and the engine streams planned ranges into bounded memory used by a compute device. It does not mean that an ordinary storage device performs neural-network arithmetic without data movement. CPU instructions, and any later accelerator, operate on data available to them through their memory interface. The design goal is to control and minimize the resident working set, schedule movement, reuse data, and overlap useful I/O and compute.

The design must not silently assume that RAM is irrelevant. RAM is still used for bounded transfer buffers, current activations, temporary compute state, tokenizer and runtime state, and key/value (KV) cache. Some of these may later gain paging or storage-backed policies. The point is that the complete weights need not all be resident at once. A working tile that is too large for the configured buffer must be subdivided by the planner or fail with a clear error; it must not trigger an untracked allocation.

The engine can increase throughput by batching compatible work and reusing fetched tiles across requests. That does not mean a single request's autoregressive output tokens can all be computed at once: later tokens depend on earlier tokens. Prompt prefill can process multiple prompt positions together when the kernels support it. Separate requests can be scheduled together. Measure latency and throughput separately.

No “few milliseconds per answer” promise is established. End-to-end time depends on model architecture, bytes actually moved, storage latency and bandwidth, cache hits, tile sizes, compute kernels, prompt length, output length, KV-cache policy, and concurrency. A small storage-backed memory footprint is the first design objective; low latency is an optimization objective that must be demonstrated with benchmarks.

Mixture-of-Experts (MoE) routing can reduce weight traffic only for models that actually have expert routing and only when the router's chosen expert ranges can be identified and fetched efficiently. The current 12B Gemma 4 test model is not evidence for an MoE implementation. Do not describe MoE as already supported. First prove the storage and execution contracts with a dense, synthetic operation; add expert-aware planning as a later model-family capability.

## What is in `main` today

The inspected tree at `e35c96a` contains `Cargo.toml`, `README.md`, `HANDOFF.md`, `src/bench.rs`, `src/gguf.rs`, `src/io.rs`, `src/main.rs`, `src/math.rs`, `src/model.rs`, `src/pipeline.rs`, `src/tier.rs`, `src/tokenizer.rs`, and `tools/probe_norms.py`.

This is more than an I/O-only stub. The repository has a GGUF parser, direct-file reader, RAM-tier planner, a layer-oriented prefetch pipeline, a CPU Gemma 4 forward pass, a tokenizer/chat-template path, and CLI commands for inspecting and generating. Those are prototype components and useful evidence. Their existence does not mean the requested architecture is complete.

| Current path | What it does at the inspected revision | Rebuild relevance |
|---|---|---|
| `src/io.rs` | Unix `O_DIRECT` file reader, 4096-byte alignment, aligned allocation, unaligned-read staging | Keep as a low-level local-file implementation behind a storage abstraction. Do not make all backends depend on a local path or a particular filesystem. |
| `src/gguf.rs` | Parses GGUF metadata and tensor entries; exposes tensor offsets and reads | Reuse as an initial format/index adapter. The parser should identify ranges without loading the complete weight payload. |
| `src/tier.rs` | Chooses complete transformer layers in file order for a RAM budget; loads chosen tensors into per-tensor `Vec<u8>` allocations. The embedding remains streamed. | This is a basic static residency policy, not the target reusable buffer pool or operation planner. Evolve or replace it behind explicit budgets. |
| `src/pipeline.rs` | Groups tensors into embed/layer/output steps; a `sync_channel(depth)` bounds the number of queued chunks. The reader allocates a fresh `Vec<u8>` for all disk tensors in a whole step. | It has producer/consumer plumbing, but no explicit total byte budget or reusable leased tile pool. Replace its layer-sized dynamic chunks incrementally. |
| `src/model.rs` | Parses Gemma 4 geometry, caches small vectors, stores an f32 KV cache, and runs a token-at-a-time CPU forward pass using the pipeline | Keep as a prototype adapter and eventual integration target. Separate model-family graph logic from storage, planner, scheduler, and executor contracts. |
| `src/math.rs` | CPU decoding and kernels for F32/F16/BF16, including normalization, RoPE, matvec, softmax, and GELU | Reuse only after each kernel's inputs and model semantics are validated. First CPU endpoint can call an intentionally small representative kernel. |
| `src/tokenizer.rs` | SentencePiece-style encoding, decoding, and the current Gemma 4 chat template | The latest commit honors `tokenizer.ggml.add_space_prefix`; the commit message reports matching token IDs for raw “Hello” and the full chat prompt. This does not verify generated answer correctness. |
| `src/bench.rs` | Cold storage benchmark | Retain and extend for source/backend and end-to-end measurements. A storage benchmark is not an inference benchmark. |
| `src/main.rs` | CLI entry point for `bench`, `info`, `inspect`, `meta`, `layers`, `stream`, `generate`, and `tiers` | Keep interface glue out of core architecture. Add or adapt commands only when library milestones work. |
| `tools/probe_norms.py` | Diagnostic GGUF inspection/probe script | Optional diagnostic for the old Gemma numerical path. It is not a prerequisite for the storage architecture milestone. |

The present pipeline's channel capacity counts messages, not a configured global byte allowance for all live transfers. Each message owns a dynamically allocated chunk sized to a complete step. This is bounded in count but is not the explicit, reusable, byte-accounted memory pool specified below. Similarly, `RamTier` pins whole layers at startup; it is not a general cache, range planner, or admission controller.

The README is out of sync with the source tree. It says the inference pipeline is not built and marks several existing prototype parts as future work. It also describes a proposed file format and MoE scheduler that are not implemented in the inspected files. Update `README.md` after the architecture milestone is agreed in code; do not mistake its roadmap for the actual current implementation.

### What the latest tokenizer commit does and does not establish

`e35c96a` is on `main`. Its commit message says the tokenizer now respects the GGUF `tokenizer.ggml.add_space_prefix` flag and that the raw “Hello” input and full Gemma 4 chat prompt match reference token IDs. This is a tokenizer correctness change.

The previous handoff recorded a long run that emitted the same Arabic token repeatedly. That run predates `e35c96a`. This handoff does not claim that generation was rerun after the tokenizer change, that the repeated-token symptom is fixed, or that the complete forward pass matches a reference implementation. Defer further old-path numerical diagnosis until the storage/planner/buffer/endpoint milestone is implemented with mocks. Later, run a targeted correctness comparison as a separate, explicitly scoped task.

## Target architecture

The runtime should be divided into contracts that can be tested independently. The first implementation can be synchronous and CPU-only. The interfaces should not assume that storage, computation, or model metadata are tied to one file or one architecture.

### 1. Model metadata and weight source

A model artifact has metadata describing architecture, tensors, shapes, dtypes, and storage locations. A `WeightSource` exposes exact byte ranges from a backing store. The first implementations should be:

- `MockWeightSource`: deterministic in-memory/synthetic bytes for tests; no large model or network required.
- `FileWeightSource`: local file ranges, initially adapted from `DirectFile` and/or a buffered implementation where needed.
- `GgufWeightSource`: maps GGUF tensor metadata to source offsets and lengths without loading the complete weight payload.

A future object/cloud storage adapter can implement the same contract. Do not implement a provider integration until the target provider, its range-read semantics, credentials, retry rules, and deployment environment are known. The interface must report short reads, timeouts, missing ranges, and provider errors. Retry policy must be bounded and cancellation-aware.

A Rust-shaped starting contract, to refine during implementation, is:

```rust
pub trait WeightSource: Send + Sync {
    fn len(&self) -> Result<u64, StorageError>;
    fn read_exact_at(&self, offset: u64, out: &mut [u8]) -> Result<(), StorageError>;
}
```

The trait contract must state whether concurrent reads are safe, whether reads may block, how cancellation is handled, and whether range alignment is required. Prefer a request/cancellation context or an async interface only when the chosen runtime requires it; do not add an async ecosystem by assumption. The mock must implement the same observable semantics as production sources.

### 2. Operation and tile planner

The planner translates model operations into the exact weight ranges and scratch requirements for a computation. It must not assume that one whole transformer layer is the smallest schedulable unit. An operation plan should record, at minimum:

- stable operation ID and operation kind;
- model/tensor identity and input/output shapes;
- byte ranges required, including quantization scales or metadata when applicable;
- chosen tile dimensions and any alignment constraints;
- dependencies and execution order;
- expected workspace bytes and output bytes;
- whether a range may be reused by another operation/request.

The planner's first supported operation can be a tiled matrix-vector multiply with synthetic dimensions. For a tile larger than the configured buffer, split it into smaller ranges while preserving mathematical results. Reject an impossible plan with a typed, actionable error; never hide the problem by allocating an arbitrarily large vector.

Keep the planner independent of storage implementation. It receives metadata and a budget, and produces a deterministic plan. A local-file source and a future object-store source should be able to execute the same plan.

### 3. Bounded reusable buffer pool and backpressure

A `BufferPool` owns a fixed number of reusable buffers of a configured maximum size. A caller obtains a lease before starting a read. The lease gives exclusive access to its buffer and returns the slot to the pool on drop, including error or cancellation paths.

The total pool allocation must be explicit: `buffer_count × aligned_buffer_capacity`, plus documented metadata. Track actual aligned capacity, not only requested payload length. If there are `N` slots, at most `N` leases can exist. A producer with no available lease waits, yields, or returns cancellation; it does not allocate a second untracked buffer. This is backpressure. Pool exhaustion is normal flow control, not a crash.

The first implementation should have a fixed-size pool. If variable-sized slabs or multiple size classes are later needed, each class must have a declared maximum and all classes must roll up to one enforceable byte budget. A request larger than a slot must be tiled or refused explicitly. Do not return `Vec<u8>` allocations from each pipeline step as the new steady state.

Buffer safety rules:

- A leased mutable buffer has one owner at a time.
- Do not let an executor retain a view past lease release.
- Release the lease after compute has consumed the tile, not merely after I/O completes.
- I/O errors, executor errors, dropped requests, and shutdown all release leases.
- Provide counters for capacity, leased slots, waiters, wait time, bytes read, and high-water mark.

### 4. Compute endpoint

An `ExecutionEndpoint` consumes a plan, input activations, and one or more leased weight tiles, then produces output activations or logits. It must not decide where the weights are stored or bypass the planner and silently read an entire model.

Implement a simple CPU endpoint first. Its purpose is to prove the interface and result correctness against a small deterministic reference, not to optimize the full Gemma implementation. Future CPU kernels, accelerators, or remote execution can implement the same contract if required. Keep storage failures distinct from compute failures so they can be diagnosed and tested separately.

### 5. Runtime pipeline

The initial execution loop is:

1. Load bounded model metadata and an index. Do not read every weight into RAM during model open.
2. Encode the prompt using the selected model's tokenizer/template.
3. Ask the planner for the next operation and its weight tiles.
4. Acquire a buffer lease before issuing I/O. If no slot is free, apply backpressure.
5. Read the exact planned byte range into the lease. Validate the requested byte count.
6. Pass the tile and current activations to the compute endpoint.
7. Store the resulting activation/KV state under its own explicit policy.
8. Release the weight lease as soon as the compute endpoint no longer needs the tile.
9. Continue in dependency order. For decode, sample from the final logits, decode the token, and then plan the next autoregressive step.
10. Propagate cancellation and errors without leaking buffers or leaving a request in an invalid state.

The planner may schedule a later tile early when it can do so without exceeding the pool budget. Prefetch must be controlled by available leases and a bounded queue. A larger prefetch depth may improve overlap but must never cause hidden memory growth.

### 6. Memory accounting

Define budgets separately and report them. At minimum, distinguish:

- model bytes resident in durable storage;
- optional weight cache or pinned-weight budget;
- I/O/compute buffer-pool budget;
- activations and kernel scratch;
- KV-cache budget;
- metadata, tokenizer, and runtime overhead.

A configured buffer-pool cap is not the same as a total process-RAM cap. The runtime should report estimated and observed use for each category, and enforce caps for categories it owns. Do not claim “only one screen of RAM is required” or that RAM is unused. Do not make a full weight copy in RAM just to simplify the first implementation.

A later cache can retain frequently reused tiles or whole tensors when memory is available. Caching is an optimization, not the definition of the engine. Eviction must not invalidate a live lease. Any cache must have a declared byte budget and measurable hit rate.

### 7. Scheduling and batching

Single-request correctness comes before multi-request throughput. The first scheduler can process one request deterministically. A later scheduler can group compatible requests at the same model operation so a fetched tile is used for several requests. It must retain per-request activation/KV state, preserve output ordering, and handle cancellation/fairness.

Do not claim that adding users is “almost free.” It may amortize weight reads, but computation, activations, KV storage, and queueing still grow. Measure throughput and per-request latency across batch sizes. Define limits for queued requests and retained request state.

### 8. User-facing generation and API

CLI chat and an OpenAI-compatible HTTP endpoint are delivery layers on top of a correct engine. They are important eventual outcomes, but they do not replace the storage/planner/executor work. Keep token IDs internally for sampling and debugging; user-facing output must decode tokens to text and show a clear completion/error status.

The current CLI's `generate` command is one-shot. An interactive `chat` command and a server may be added after the engine can run a mock end-to-end path and a selected model path. Do not start the rebuild by writing a web UI or server wrapper.

## Proposed file-by-file implementation map

Preserve small, validated pieces of the current prototype where practical. Introduce the new contracts in a way that allows old and new paths to coexist during migration. Avoid a one-commit rewrite that makes it impossible to identify which layer broke.

| File or module | Planned responsibility |
|---|---|
| `src/storage/mod.rs` (new) | Public storage contract, range type, storage errors, shared source API. |
| `src/storage/mock.rs` (new) | Deterministic mock source and fault injection for short read, delay, and failure tests. |
| `src/storage/file.rs` (new) | Local-file range source; uses direct I/O when appropriate and normalizes exact-read semantics. |
| `src/storage/gguf.rs` (new, after basic source) | Adapter from `Gguf` tensor metadata to byte ranges. |
| `src/buffer_pool.rs` (new) | Fixed byte-accounted pool, aligned buffers where required, leases, backpressure, cancellation-safe return, counters. |
| `src/planner.rs` (new) | Operation/tile planning, range validation, workspace estimates, deterministic tiling. |
| `src/executor.rs` (new) | `ExecutionEndpoint` contract and initial reference CPU endpoint. |
| `src/scheduler.rs` (later) | Bounded request queue, fairness/cancellation, compatible operation batching, tile reuse. Do not implement before the one-request path. |
| `src/gguf.rs` | Retain GGUF parser and tests; expose stable metadata/range APIs as needed. Avoid a full parser rewrite unless tests reveal a concrete gap. |
| `src/io.rs` | Keep low-level direct I/O and alignment mechanics behind the file-source adapter. Review the assumptions and errors; it is not the public storage API. |
| `src/pipeline.rs` | Migrate from whole-layer `Vec<u8>` chunks to planner tasks and leased tiles. Remove old path only after equivalent tests pass. |
| `src/tier.rs` | Replace or reframe static sequential whole-layer pinning as a bounded cache/residency policy. Keep it out of the core storage-source contract. |
| `src/model.rs` | Gradually separate Gemma 4 graph execution from core runtime. Do not let this file own storage setup, global memory limits, scheduling, and API behavior. |
| `src/architectures/gemma4.rs` (new, later) | Gemma 4 metadata/operation mapping and validated graph semantics, isolated from generic runtime. |
| `src/math.rs` | Preserve CPU reference kernels and test them with known small inputs. Kernel optimization follows correctness. |
| `src/tokenizer.rs` | Preserve tokenizer/chat-template behavior and the `add_space_prefix` regression tests from `e35c96a`. Do not reopen this issue without new contrary evidence. |
| `src/bench.rs` | Retain storage microbenchmarks; add repeatable buffer/pipeline/end-to-end measurements with clear labels. |
| `src/main.rs` | Keep CLI routing thin. Add commands only after library interfaces exist. |
| `Cargo.toml` | Add dependencies only when a specific requirement needs one. The current project is a small Rust binary with `libc`; do not add a runtime stack by default. |
| `README.md` | Reconcile its stale status/roadmap after a new milestone lands. It currently contradicts the source tree. |
| `tools/probe_norms.py` | Leave as an optional diagnostic. It is not part of the first architecture milestone. |

Names are proposals for clean boundaries, not permission to move every file before the first test. The existing repository is small. First establish the contracts with minimal new modules. Refactor model-specific code only as the vertical slice requires.

## Build plan: small vertical slices with a clear purpose

Each milestone must leave `main` buildable. Every task below advances the requested architecture. No task requires a full model download or a long inference run.

### Milestone 0 — record the current baseline

- Confirm the working tree is clean and `main` is at the current GitHub commit.
- Record the existing test/build result if the Rust toolchain is available.
- Preserve the existing source and behavior; do not use model output as the success criterion for this architecture-only baseline.
- Keep this handoff as the specification and update it when implementation decisions change.

**Purpose:** Start from the selected repository and avoid mixing local-only edits or stale facts into the rebuild.

### Milestone 1 — storage contract plus deterministic mock

- Add the `WeightSource` contract, a range type, and typed errors.
- Implement a mock source backed by a small byte array with exact range reads.
- Test a normal read, a boundary read, an invalid range, a short/failing source, and concurrent reads if concurrency is part of the trait contract.
- Keep GGUF and the current pipeline untouched in this milestone.

**Purpose:** Prove that storage can be replaced and failure-tested without a real model or machine-specific path.

### Milestone 2 — reusable pool and hard bound

- Add a configurable fixed pool with leases and automatic slot return.
- Have the mock source fill a lease; do not allocate per operation.
- Test that no more than the configured number of leases can be live.
- Test that a waiter blocks or returns the documented backpressure result when the pool is exhausted and proceeds after a lease is dropped.
- Inject read errors, cancellation, and executor errors. Verify all paths return leases.
- Test memory high-water stays at or below the declared aligned capacity as the synthetic input size grows. Larger inputs must create more planned tiles, not larger untracked buffers.

**Purpose:** Demonstrate the core promise that input/model growth cannot make the transfer-buffer memory grow without bound.

### Milestone 3 — operation planner and tile limits

- Define a minimal operation description and exact weight ranges.
- Plan one representative tiled operation from synthetic metadata.
- Verify deterministic plans, no gaps or overlaps in required ranges, alignment behavior, and explicit failure if metadata is inconsistent.
- Test an operation larger than one buffer and confirm it is split into bounded tiles.

**Purpose:** Replace “read a layer because it is a layer” with “read the ranges this computation needs.”

### Milestone 4 — CPU endpoint and one complete synthetic vertical slice

- Implement one representative CPU operation through `WeightSource → planner → pool lease → read → ExecutionEndpoint → release`.
- Compare output to a tiny independently computed reference with exact or documented floating-point tolerance.
- Add counters for planned/read bytes, pool occupancy, waiting/backpressure, execution time, and result status.
- Keep the existing Gemma model path separate. Do not claim model inference works because a synthetic matvec works.

**Purpose:** Prove the new architecture's data flow end to end without spending credits or minutes on a large model.

### Milestone 5 — GGUF/file adapter and compatibility layer

- Adapt current `Gguf` tensor offsets to `WeightSource` ranges.
- Keep the current `DirectFile` implementation as one backend and validate exact reads against a regular test fixture.
- Add tests for tensor range mapping, alignment edges, EOF, and adapter errors.
- Port one existing model operation through the new pipeline while leaving the old path available for comparison.

**Purpose:** Connect the mock-proven architecture to the repository's actual model storage without another broad rewrite.

### Milestone 6 — model graph integration and correctness gate

- Choose a model path available to the owner and map its operations into the planner. Start with one operation at a time.
- Compare logits or intermediate outputs against a known reference using identical token IDs and identical model weights. State which exact stage is compared.
- Keep the old repeated-token issue as a separate correctness work item. Do not present the architecture milestones as fixing it unless the comparison proves that.
- Add prompt-prefill batching only after one-token execution is validated through the new runtime.

**Purpose:** Integrate a real model safely, with a small, actionable discrepancy if something is wrong.

### Milestone 7 — bounded inference state, cache, and performance work

- Account for weight pool, scratch, activations, KV state, optional cache, and metadata separately.
- Add explicit context and KV-cache limits. Investigate paged/sliding-window KV only with architecture-specific correctness tests.
- Measure cold and warm sources, tile size, read overlap, pool occupancy, compute share, request latency, and tokens per second.
- Tune cache policy and prefetch depth from those measurements.

**Purpose:** Make performance claims from the new end-to-end path, not from disk bandwidth alone.

### Milestone 8 — scheduler, multi-request batching, and API

- Add a bounded request queue and per-request state.
- Batch compatible operations only when the scheduler can preserve each request's outputs and cancellation behavior.
- Measure both aggregate throughput and per-request latency at several concurrency levels.
- Add interactive CLI chat and then an OpenAI-compatible API as wrappers over the same runtime.
- Add model downloading/management only after model artifact format and storage adapters are stable.

**Purpose:** Deliver the usable service after the engine's memory, correctness, and single-request behavior are proven.

## Acceptance criteria for the first architecture milestone

The first meaningful implementation is complete only when all of these are true in the selected GitHub repository:

1. A mock source can provide arbitrary requested ranges without loading a real model.
2. The planner turns a synthetic operation into bounded byte ranges/tiles.
3. The pool has a declared upper bound in bytes and buffer count.
4. A held set of leases prevents additional reads from allocating more buffers; the producer applies backpressure.
5. Every success, error, cancellation, and dropped-work path releases its lease.
6. Increasing synthetic model size increases the number of tiles or runtime, not the configured maximum pool memory.
7. At least one CPU operation executes through the same planned/read/leased path and matches a small reference result.
8. Tests exercise limits and failures, not only the happy path.
9. The old pipeline and model path are not silently described as having been replaced before migration is complete.
10. The changes and tests are committed and visible in `Asaphis/stratum-engine`; the final rebuild is integrated on `main`.

Do not make tokens-per-second an acceptance criterion for the mock milestone. Do not infer end-to-end speed from a storage-only benchmark.

## Performance model and measurements to keep separate

For a dense model, a decode step may need weight values from across many layers. The amount fetched depends on the model representation, what is cached, which operation tiles are needed, and whether work is batched. The lower bound from storage time is related to bytes transferred divided by measured throughput. Actual response time also includes queueing, request setup, compute, synchronization, token sampling, and any storage latency not overlapped with useful work.

Report these separately:

- storage-only sequential and random range throughput, read-size distribution, and latency percentiles;
- bytes planned and bytes actually read per operation and token;
- cache hits and misses, if a cache exists;
- buffer count, aligned capacity, live bytes, high-water mark, and backpressure wait;
- time waiting for storage, time in compute, total request wall time;
- prompt-prefill latency separately from decode latency;
- generated tokens per second and total answer latency on a named model/hardware;
- batch throughput and per-request latency separately.

Historical measurements in the old handoff are not automatically current. The previous document listed cold I/O rates around 737–740 MB/s and page-cache reads around 5.1 GB/s on a four-vCPU, 16-GB machine, plus a 23.8-GB GGUF model. Treat those as historical measurements for that machine and setup, not universal constants or proof that the new architecture has the same speed. Re-run a measurement only when it helps answer a concrete design decision and the required environment is available.

## Model and inference facts worth carrying forward

The old handoff described a Gemma 4 12B instruction-tuned BF16 GGUF test file, 48 layers, a 262,144-token vocabulary, 3,840 embedding width, and 667 tensors. It recorded a file size of 23,832,066,272 bytes. Those facts are useful when the owner chooses to integrate that model; they are not prerequisites for Milestones 1–4.

The old implementation only accepts F32/F16/BF16 tensor types in `Model::open_full`. It does not implement quantized GGUF tensor types, MoE expert routing, an OpenAI server, or multiple model families. The current `model.rs` allocates an f32 KV cache sized by context and advances one token per forward call. The old handoff measured prompt prefill by invoking a full forward pass per prompt token. These are known limits of the current prototype, not requirements to retain in the new core.

A former handoff listed hypotheses about RoPE, attention geometry, tied K/V, and RMSNorm for the repeated-token output. Those were hypotheses for the old Gemma forward path, not established root causes. Do not copy them into the new storage-architecture task list as confirmed bugs. If that numerical issue is revisited later, require a reference comparison with identical token IDs and report the first verified divergence. It is not a blocker for mock-backed storage architecture work.

## Work discipline for every AI or engineer

Before coding, read this document and the current GitHub files it names. Then state the next bounded task in plain language: what will change, why it advances the requested architecture, which files are involved, and which tests will prove it. Do not ask the owner to restate the goal or repeat choices already recorded here.

During implementation:

- Work in `Asaphis/stratum-engine`; fetch the latest `main` before editing.
- Keep each change small enough to review and test.
- Do not overwrite concurrent commits. Check the latest remote revision before publishing; resolve conflicts rather than force-pushing.
- Avoid modifying production systems or unrelated repositories.
- Do not store credentials, tokens, private SSH keys, machine usernames, hostnames, or private infrastructure access details in this document or the repository.
- Do not spend model-run credits on a diagnostic that is not required for the current milestone.
- Do not silently change the target architecture because a quick prototype is easier.

After each task, report:

1. The exact repository and branch.
2. The commit SHA before and after, if a commit was made.
3. The files changed.
4. The commands/tests actually run and their results.
5. Whether the work is on GitHub and whether it is on `main`.
6. What remains, in terms of the acceptance criteria above.

## Decision log

- **Selected repository:** `Asaphis/stratum-engine`; its `main` branch is the source of truth.
- **Current design direction:** rebuild around storage-backed weights, an operation/tile planner, bounded reusable buffers with backpressure, and an execution endpoint. Add request scheduling and API later.
- **First test environment:** synthetic mock source and CPU reference endpoint. No large-model inference run is needed to establish the first architecture contracts.
- **Current prototype:** keep only where it cleanly serves the new contracts. It is acceptable to replace old implementation pieces when they conflict with the target, while retaining a buildable progression and tests.
- **Performance:** measure after correctness and bounded memory are established; no unsupported speed guarantee.
- **Status of this document:** architecture and implementation plan. It is not evidence that the new interfaces or milestones have been implemented.
