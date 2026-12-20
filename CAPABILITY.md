# Stratum capability statement

Stratum is a storage-first LLM inference engine: it treats RAM and storage as
one memory pool, pinning what it can and streaming the rest straight from
disk. The claim it is built and measured against:

> **No matter the hardware, no matter the size of the model — Stratum can run
> it. It may take time, and we work on making that time smaller.**

All numbers below were measured on the same machine, a 4-core EPYC with
15 GiB RAM, no GPU, ~700 MB/s storage.

## What stock llama.cpp cannot run here

DeepSeek-R1-Distill-Llama-70B Q4_K_M (40 GB file):

```
llama.cpp: ggml_backend_buft_alloc_buffer_n_default: failed to allocate
           CPU_REPACK buffer of size 32841400320
llama.cpp: llama_model_load: error loading model: unable to allocate
           CPU_REPACK buffer
```

Stock llama.cpp refuses to load this model on 15 GiB: its loader requires a
single 32.8 GB allocation. Stratum loads and generates with the same file.

## The model ladder: capability first, then speed

Every model tested with the same prompt, same server, 16 generated tokens.
llama.cpp numbers use a rebuild with repacking disabled (its best possible
chance on this machine; the stock build additionally refuses the 70B at
load).

| Model (file size) | stock llama.cpp | llama.cpp (rebuild) | Stratum | Verdict |
|---|---|---|---|---|
| DeepSeek-R1-Distill-Llama-70B Q4_K_M (42.5 GB) | **refuses to load** (32.8 GB buffer) | runs, ~87 s/token (0.011 tok/s) | runs, **41 s/token (0.024 tok/s)** | **Stratum-only capability; 2.1x faster** |
| Qwen3-30B-A3B Q4_K_M (18 GB) | runs | runs, 5.9 tok/s | runs, 3.23 tok/s | both run; llama.cpp 1.8x faster on MoE |
| Llama-3.2-8B Q4_K_M (4.9 GB) | runs | runs, 4.70 tok/s | runs, 4.00 tok/s | comparable |

Reading: as models grow past the RAM, Stratum's advantage grows — it is the
only stock engine that runs them, and on the far side of the RAM wall it is
faster than mmap streaming. On models that fit comfortably, llama.cpp's
mature MoE kernels are ahead; closing that gap is the current speed work.

## Where both engines run, the honest comparison

Llama-3.2-8B Q4_K_M, fully pinned in RAM (compute-bound):

| Engine | Speed |
|---|---|
| llama.cpp | 4.70 tok/s |
| Stratum | 4.00 tok/s |

## The speed lever for oversized models: MoE

Dense models must read every weight every token; the disk sets the floor.
Mixture-of-Experts models activate only a few experts per token, so the
bytes-per-token collapse: Qwen3-30B-A3B (18 GB file, ~116 MB streamed/token)
runs at 3.16 tok/s on the same machine that gives the 70B 0.024 tok/s.

## Methods

- Storage ceiling measured with O_DIRECT sequential reads: ~739 MB/s.
- The 70B streams ~28 GB/token after pinning 11.7 GiB: 28 GB / 739 MB/s
  gives the ~40 s/token floor; measured 41.3 s/token.
- Stratum's speculative decoding (`--draft`) amortizes the stream across
  tokens: measured 21.9 s/token on the 70B with a mismatched 1B draft.
