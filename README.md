# Stratum

**Storage-first LLM inference.** Stratum runs models larger than RAM by reading
only the weights each token actually needs from disk.

The premise: storage is cheap and plentiful, RAM is not. A GPU box is limited by
VRAM — if the model does not fit, it does not run. Stratum treats storage as the
memory that holds the model and RAM as a small working buffer, so the ceiling
becomes disk size instead of memory size.

> **Status: early.** The I/O layer and storage benchmark exist and are tested.
> The inference pipeline is not built yet. See [Roadmap](#roadmap).

## Why this can work

A generated token costs **bytes read from storage**. Everything in the design
serves one goal: reduce that number, and overlap the reads with compute so
neither waits.

Two things make it tractable:

1. **Mixture-of-Experts models.** A dense model needs every weight for every
   token. An MoE model routes each token through a small subset of experts — for
   Gemma 4 26B A4B that is 8 of 128 experts per token, so roughly 3.8B active
   parameters out of 25.2B total. Less to read, and a better model.
2. **Batching aligned by layer.** When several requests are in flight, the
   scheduler holds them at the same layer, reads that layer's experts once, and
   applies them to all of them. More concurrent users costs almost nothing extra
   per layer — throughput rises with concurrency, which is the opposite of the
   usual memory-bound problem.

## Measured

On a CPU-only cloud box (4 vCPU, 16 GB RAM, no GPU), reading a 23.8 GB model
file with `O_DIRECT` so the page cache is bypassed:

| | Throughput |
|---|---|
| Cold sequential | 502 MB/s |
| Cold random | 521 MB/s |
| p99 single read (8 MiB block) | 35.9 ms |

Random reads being as fast as sequential means scattered expert fetches are not
penalised on this hardware — the storage is NVMe-backed.

Those figures set the **ceiling** for tokens per second at a given
bytes-per-token. They are not predictions of engine speed; real throughput will
be lower once compute and imperfect overlap are counted. The benchmark prints
the ceiling so it can be compared against what the engine later achieves.

## Usage

```bash
cargo build --release

# What can this storage do? Sets the budget for everything else.
./target/release/stratum bench /path/to/model.gguf

# File geometry
./target/release/stratum info /path/to/model.gguf
```

## Design

| Component | Approach |
|---|---|
| **I/O** | `O_DIRECT`, page cache bypassed. When the working set exceeds RAM the kernel page cache thrashes — evicting pages needed next. Stratum manages its own aligned buffers instead. |
| **Format** | One file per layer, experts contiguous, index header. A prefetch becomes one sequential read at a known offset. Not GGUF — a flat blob cannot be seeked into efficiently. |
| **Pipeline** | Prefetch thread loads layer N+1 while compute runs layer N. Compute never waits on I/O. |
| **Scheduling** | Requests aligned to the same layer; one read serves the whole batch. Prefill and decode get separate paths — prefill amortises weight reads across the prompt, decode does not. |
| **KV cache** | Always resident in RAM. Small, read every token, never streamed. |
| **Quantisation** | Per-expert, to cut bytes read per token. Dequantise into a scratch buffer that stays in CPU cache. |
| **Server** | OpenAI-compatible HTTP, so existing backends work unchanged. |

## Roadmap

- [x] Direct I/O layer with aligned buffers, tested
- [x] Cold storage benchmark
- [ ] Layer/expert index and prefetch pipeline
- [ ] Layer-synchronised batch scheduler
- [ ] MoE routing → expert prefetch list
- [ ] Compute kernels (matrix multiply, attention, quant/dequant)
- [ ] Tokeniser and sampling
- [ ] OpenAI-compatible server
- [ ] `stratum pull` — fetch a model into a directory
- [ ] Multiple model architectures

## Model support

The engine ships **without weights**. `stratum pull` fetches whichever supported
model you want into a directory you choose, so the repository stays small and no
model licence travels with the code.

Support is bounded by **architecture**, not size or brand: every model family has
its own graph shape, and each must be implemented. MoE families come first,
because that is where the design pays off.

## Licence

MIT.
