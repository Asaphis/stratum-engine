# STRATUM — PROJECT HANDOFF

**Written for:** another AI taking over this project.
**Written by:** the previous AI (Accio), at the owner's request.
**Date of handoff state:** see §15 (git state).
**Owner:** the user (developer, "Asaphis" on GitHub). He is the one who will paste this to you and run commands.

Read §1–§2 first. They tell you what the goal actually is and what will get you
fired. Everything after that is evidence.

---

## 1. What Stratum is, and what the owner asked for

Stratum is the owner's **own LLM inference engine**, written in Rust, MIT-licensed,
at `https://github.com/Asaphis/stratum-engine`.

The idea belongs to the owner. Stated plainly, in his words:

> "we can combine both storage and the RAM to be working together… if it will
> require to use 32 RAM the third and the only RAM that available was 15 the rest
> we came from the storage itself so that the RAM can be faster it can reply faster."

So the design is **two tiers, not one**:

- **Storage** holds the model. It is treated as the memory that stores the weights.
- **RAM** holds as much of the model as it can afford, plus the working buffers and the
  KV cache. The part of the model that fits in RAM costs no I/O at all.

The owner's box has 16 GB RAM and a 23 GB model. The engine must run it anyway, and
must put RAM to work so the part that does not fit is smaller.

He is explicit that **speed is the point**: "we can run a big model on a small machines
problem is how faster it is the token."

He is also explicit that the engine must **talk like a chat system**:

> "if I send hello is not going to be replying me with one one token… it to be something
> that is already like [a proper system]"
> "are you telling me that you should come back with a token for me… how am I going to
> understand the token am I going to eat the token."

Meaning: `stratum` must take a question in English and give an answer in English. Printing
token IDs and calling that a result is, to him, a failure of the deliverable — this has
already happened twice and it is why he is angry.

**Current status in one line:** the engine loads the real 23 GB model, runs a 48-layer
forward pass, streams from disk with RAM tiering and measured speedups — but the
**generated text is still wrong**: it emits one token repeated (see §9). Correctness of
the forward pass is the open problem. Everything else is waiting on it.

---

## 2. The owner's rules — follow these or he will stop the session

These are hard constraints he set across the whole project. They are not style
preferences.

1. **Never say "it can't be done" before testing it.** He reacts very strongly to
   physics/ceiling framing. His words: "you only came up with I cannot it cannot we can't
   be able to do it… don't waste my credit anymore." If something looks impossible, say
   what you measured and what you will try next. Do not redirect him to a different
   approach (a smaller model, a paid API, a GPU) — he has refused all of those.
2. **Never assert a hardware limit before measuring it.** He requires the measurement
   first. A previous AI declared the disk a "750 MB/s ceiling" from one stream; the
   proper test showed 737 MB/s flat across 1–16 parallel streams. The number survived, the
   claim as stated did not.
3. **Fix correctness before quoting speed.** He agreed that timing a broken forward pass
   is meaningless. Do not report tokens/sec from a pass whose output is garbage.
4. **Give him commands he can run himself.** He runs them in his own Lightning terminal
   and pastes the output back. Costly multi-minute runs should be launched in the
   background with a log file, not blocking.
5. **Explain what you are building and where it stands.** He has objected to silent
   work: "have you done with everything I'm I don't understand what are you doing
   please."
6. **Do not ask "should we continue?"** after he has already said continue. He called
   this "a stupid question".
7. **Do not touch his MIA backend.** It is production. Different project.
8. **Deliver results, not raw internals.** His word for internals-only output is
   "rubbish". He wants the answer, and the numbers that prove it.
9. **He asked to have each idea he shares remembered individually, in order.** The
   ordered list of his 12 requirements is in §16. Keep it.

He also asked, verbatim: "you don't do research on your own you don't find things I even
give you directions." Do the research. Search the literature before concluding.

---

## 3. Access and credentials — read this before you ask him for anything

**What exists:**

| Thing | Value |
|---|---|
| SSH private key file | `/home/accio/.ssh/mia_box` (ED25519), in the Workspace container |
| SSH user@host | `s_01m9xbj2n4xdfbjjawcpc6x7d5@ssh.lightning.ai` |
| Server hostname (last seen) | `cs-01ma2awfnx9v4bzrfmetv5htjy` — **it changes on every restart** |
| Code on the server | `/home/zeus/stratum` |
| Model on the server | `/home/zeus/mia/models/gemma-4-12B-it-bf16.gguf` |
| Local copy of the code | Workspace `project/stratum` |
| GitHub repo | `https://github.com/Asaphis/stratum-engine` (public, MIT) |
| Git author configured | `Asaphis <asaphis@users.noreply.github.com>` |

**What does NOT exist — be honest with him about this:**

- **No GitHub token is stored anywhere.** One was supplied earlier in the session, but the
  container was reset and it is gone. Consequence: `git push` fails with
  `fatal: could not read Username for 'https://github.com'`. There is no credential helper
  and no `~/.git-credentials`. Commits are made locally and stay local until he supplies a
  fresh token (or pushes himself). **Do not claim a push succeeded without a receipt.**
- **No passwords.** SSH is key-based only. The key material is not reproduced in this
  document on purpose — if the next AI needs SSH, he must attach the key file separately.
- **The local Rust toolchain is gone.** A local `cargo` was installed during the session
  to keep testing while SSH was down; the container reset removed it (`HOME` is `/root`
  now, no `~/.cargo`). Build on the server instead, or reinstall.
- **SSH is currently refusing the key** with `Permission denied (publickey)`. This has
  happened twice before when the box restarted, and it came back on its own after he
  confirmed the server was up. If it fails, tell him, do not spin.

**SSH invocation that works when the box is up** (the hostname change makes the host key
stale, hence the two extra flags):

```
ssh -i /home/accio/.ssh/mia_box -o BatchMode=yes -o IdentitiesOnly=yes \
    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
    s_01m9xbj2n4xdfbjjawcpc6x7d5@ssh.lightning.ai '<command>'
```

---

## 4. The hardware, measured

| Property | Measured value | How |
|---|---|---|
| CPU | 4 | `nproc` |
| RAM total | 15990 MB | `/proc/meminfo` |
| RAM available | 13323–13888 MB | `/proc/meminfo` |
| Disk | 369 G, 306–307 G free on `/home/zeus` | `df` |
| **Cold disk read** | **737–740 MB/s**, flat at 1, 2, 4, 8 and 16 parallel streams | `stratum bench`, O_DIRECT, page cache bypassed |
| **Page-cache read** | **~5.1 GB/s** | comparative read |
| Single-stream bench | sequential `502.3 MB/s`, random `520.9 MB/s`, p99 `35.92 ms` | `stratum bench` (8 MiB blocks, 2 GiB pass) |
| Stream test | `22.18 GiB in 30.1 s (793 MB/s)`, `waited 34.62 s (92.8%)` | `stratum stream` |

The 737 MB/s figure matters: it sets the cost of a token for a dense model.
`22.18 GiB / 737 MB/s ≈ 32 s` per token with nothing pinned in RAM.

**No GPU is used or recommended.** He has none and has rejected the suggestion.

---

## 5. The model file

`/home/zeus/mia/models/gemma-4-12B-it-bf16.gguf` — exactly `23832066272` bytes.
A sibling `mmproj-gemma-4-12B-it-f16.gguf` (`122031552` bytes) exists and is **unused**.

GGUF v3. `general.architecture = gemma4`. Alignment 32. Tensor data starts at byte
`15823584`. 667 tensors, 22.18 GiB.

Metadata, verbatim from `stratum meta`:

```
gemma4.attention.head_count           = U32(16)
gemma4.attention.head_count_kv        = [48 items]        (per-layer)
gemma4.attention.key_length           = 512
gemma4.attention.key_length_swa       = 256
gemma4.attention.value_length         = 512
gemma4.attention.value_length_swa     = 256
gemma4.attention.layer_norm_rms_epsilon = 1e-6
gemma4.attention.sliding_window       = 1024
gemma4.attention.sliding_window_pattern = [48 items]
gemma4.attention.shared_kv_layers     = 0
gemma4.block_count                    = 48
gemma4.embedding_length               = 3840
gemma4.embedding_length_per_layer_input = 0
gemma4.feed_forward_length            = 15360
gemma4.final_logit_softcapping        = 30.0
gemma4.rope.dimension_count           = 512
gemma4.rope.dimension_count_swa       = 256
gemma4.rope.freq_base                 = 1000000.0
gemma4.rope.freq_base_swa             = 10000.0
gemma4.context_length                 = 131072
general.file_type                     = 32
general.finetune                      = "it"
general.name                          = "Gemma 4 12B It"
general.quantization_version          = 2
general.size_label                    = "12B"
general.tags                          = ["any-to-any"]
general.license                       = "apache-2.0"
```

Facts that matter for the forward pass:

- **`block_count` 48, `embedding_length` 3840, `feed_forward_length` 15360.**
- **`head_count` 16 but `key_length` 512** ⇒ `q_dim = 16 × 512 = 8192`, which is larger
  than `n_embd = 3840`. This is unusual and worth double-checking against the actual
  tensor shapes (see §10, hypothesis B).
- **`head_count_kv` is a 48-element array**, not a scalar — per-layer KV head counts.
  A code path that reads it as a scalar is wrong.
- **`sliding_window_pattern` is a 48-element array of bools** — some layers are
  sliding-window (1024), the rest are full attention. The SWA layers use the `_swa`
  key/value lengths (256) and the `_swa` rope base (1e4); full layers use 512 and 1e6.
- **There is no `output.weight`** ⇒ tied embeddings is correct: the output projection is
  `token_embd.weight` again, streamed a second time at the end of each pass.
- **`rope_freqs.weight` is present**, dims `(256,)`, dtype F32, first four values
  `1.0, 1.0, 1.0, 1.0`. **The engine ignores it** and computes rotation frequencies from
  `freq_base` instead. See §10, hypothesis A.
- Model is **instruction-tuned** (`general.finetune = "it"`) and ships a canonical chat
  template (see §8, item 3).

Tokenizer: vocab 262144. `0 '<pad>'`, `1 '<eos>'`, `2 '<bos>'`, `3 '<unk>'`, `4 '<mask>'`,
`46 '<|tool>'`, `47 '<tool|>'`, `48 '<|tool_call>'`, `49 '<tool_call|>'`,
`50 '<|tool_response>'`, `51 '<tool_response|>'`, `52 '<|"|>'`, `98 '<|think|>'`,
`100 '<|channel>'`, `101 '<channel|>'`, `105 '<|turn>'`, `106 '<turn|>'`.

**`<start_of_turn>` does not exist in this vocabulary.** Gemma 2 and 3 use it; Gemma 4
uses `<|turn>` / `<turn|>`. Do not copy Gemma 2/3 chat-format code into this project.

---

## 6. What is in the repository

```
src/bench.rs      84   O_DIRECT benchmark: sequential, random, p99 latency
src/gguf.rs      514   GGUF v3 parser: metadata, tensor table, offsets, typed values
src/io.rs        208   O_DIRECT aligned reader
src/main.rs      468   CLI: bench, info, inspect, meta, layers, stream, generate, tiers
src/math.rs      358   BF16/F16/F32 decode, rms_norm, rope, gelu, matvec, softmax, dot
src/model.rs     769   Arch from metadata, layer forward pass, KV cache, activation probe
src/pipeline.rs  376   Prefetching reader thread + bounded channel; RAM/disk tier plumbing
src/tier.rs      292   RAM tier: plan a budget, pin whole tensors in RAM
src/tokenizer.rs 309   SentencePiece-style longest-match encoder, byte fallback, chat template
HANDOFF.md             this file
tools/probe_norms.py    diagnostic that reads the file and prints norm statistics (§11)
```

**3378 lines of Rust. 35 tests, all passing** (verified on the server after the last upload).

### CLI

```
stratum bench    <file> [--bytes <n>] [--block <n>]
stratum info     <file>
stratum inspect  <file>
stratum meta     <file>
stratum layers   <file>
stratum stream   <file>
stratum generate <file> --prompt <s> --tokens <n> --ctx <n> --ram <bytes> [--depth <n>] [--raw]
stratum tiers    <file> [--budget <gib>]
```

`--ram` is a **byte budget** for the resident tier (`--ram 12884901888` = 12 GiB).
`--raw` disables the chat template. Default `--ram 0` streams every tensor.

---

## 7. Measured runs — verbatim output

These are real runs on the real 23 GB model on the owner's box. Nothing here is estimated
unless it says "plan" or "arithmetic".

### 7.1 RAM tier plan — `stratum tiers` (arithmetic only, no model run)

```
weights 22.18 GiB in 667 tensors
budget  0 GiB -> pinned  0.00  stream 22.18  ~32.2 s/token
budget  4 GiB -> pinned  3.79  stream 18.39  ~26.7 s/token
budget  8 GiB -> pinned  7.61  stream 14.57  ~21.1 s/token
budget 12 GiB -> pinned 11.82  stream 10.36  ~15.0 s/token
```

### 7.2 First full generate — everything streamed, raw prompt

```
prefill   6 tokens in 255.88s
          144.32 GiB read, 744 MB/s
          compute 24%   waiting on disk 69%
decode    8 tokens in 294.67s
          168.37 GiB read, 757 MB/s
```

This exposed that **prefill reads the whole model once per prompt token** — 6 prompt
tokens = 6 full passes. Still not fixed (§12).

### 7.3 Tiered generate — 12 GiB pinned, raw prompt

```
ram tier  11.82 GiB pinned, 10.36 GiB streams per pass
kv cache  42.0 MiB for 64 tokens
prefill   6 tokens in 288.40s
          73.39 GiB read, 469 MB/s
          compute 42%   waiting on disk 54%
decode    4 tokens in 136.36s
          36.69 GiB read, 506 MB/s
total wall 424.82s
token ids    [556, 556, 201, 201]
decoded text "urur<i><i>"
```

The tiering works: per-token disk reads halved (24.0 → 12.2 GiB). **The text is still
wrong.** Note this run is slower than §7.2 per byte (469 vs 744 MB/s) — the parallel
tier reads and the single reader thread are not overlapping as well as they should, which
is a real secondary issue worth measuring later, but it is not the correctness bug.

### 7.4 Latest run — chat template applied, 12 GiB pinned

```
ram tier  11.82 GiB pinned, 10.36 GiB streams per pass
model     gemma4  48 layers, 262144 vocab, 3840 embd
resident  2.9 MiB of norms and scales; everything else streams
kv cache  84.0 MiB for 128 tokens
prompt    "What is the capital of France?"
prompt ids [2, 105, 2364, 107, 3689, 563, 506, 5279, 529, 7001, 236881, 106, 107,
            105, 4368, 107, 100, 45518, 107, 101]
prefill   20 tokens in 779.56s

 فعل فعل فعل فعل فعل فعل

token ids     [136511, 136511, 136511, 136511, 136511, 136511]
decoded text  " فعل فعل فعل فعل فعل فعل"
prefill      20 tokens, 779.52s wall, 0.026 tok/s
             244.63 GiB read, 571 MB/s
             compute 267.88s (34%)   waiting on disk 485.56s (62%)
decode       6 tokens, 196.65s wall, 0.031 tok/s
             61.16 GiB read, 583 MB/s
             compute 69.04s (35%)   waiting on disk 121.07s (62%)
total wall   976.28s
```

**This is the current state of the open bug.** The prompt IDs are exactly right — they
decode to `<bos><|turn>user\nWhat is the capital of France?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>`.
The model receives a correct, correctly formatted prompt, and still answers with the same
token six times.

---

## 8. Bugs found and fixed — do not re-introduce these

1. **GGUF data offset alignment (the big one, commit `56ac03a`).**
   The data section starts at the next multiple of `general.alignment` after the header,
   **not** at the raw cursor position. The cursor was at `15823555`, the true start is
   `15823584` — 29 bytes of padding. Every tensor was read 29 bytes early; BF16 values
   assembled from shifted bytes produced NaN, so the forward pass output token 0
   (`<pad>`) for every step. Fix + two regression tests. **The returned `data_offset`
   must be `cursor.div_ceil(alignment) * alignment`.**
2. **Tiering was planned but never wired** (commit `43253ef`). `RamTier::load` existed and
   was never called — the CLI had no way to enable it. The dead-code warning is what
   exposed it. `Model::open_with_ram` / `open_full` and the `--ram` flag now exist.
   **Lesson: treat dead-code warnings as bug reports.**
3. **Chat template missing** (commit `a09c9cf`). The file is instruction-tuned; feeding a
   bare sentence degrades it. Implemented `<bos> + <|turn>user\n + prompt + <turn|>\n +
   <|turn>model\n + <|channel>thought\n + <channel|>` using the model's own canonical
   template, plus `encode()` keeping SentencePiece's dummy prefix while `encode_body()`
   omits it. Two regression tests. **Verified correct in the token IDs. This did not fix
   the degenerate output — do not spend time re-checking the template.**

Other fixes worth knowing: test fixtures kept vanishing because `/tmp` is swept — fixture
files now live next to the test binary (`fixture_dir()`, overridable with
`STRATUM_TEST_DIR`). Rust's `Value::Str` does not exist (it is `Value::String`).

---

## 9. The open fault, described precisely

**Symptom.** Every generated token is the same token, repeated for the whole budget.
Two observations of it: `[556, 556, 201, 201]` → `"urur<i><i>"` before the template, and
`[136511 × 6]` → `" فعل فعل فعل فعل فعل فعل"` after it. One logit dominates and wins
every step. That is not the behaviour of a model with mild numerical noise — it is the
signature of a forward pass that has lost the information it needs, or of logits that are
being computed against the wrong vectors.

**What has been ruled out (measured, not assumed):**

- Not the GGUF parse. Tensor offsets, dims, dtypes and `data_offset` are correct; all
  activations are finite; logits are finite.
- Not NaN. After the alignment fix the activation trace is clean:
  ```
  embed  max|x|=15.6130
  blk.0  64.4079    blk.5  128.8215   blk.10 111.3826   blk.15 156.7455
  blk.20 160.4403   blk.25 166.3931   blk.30 188.9927   blk.35 157.0714
  blk.40 161.2791   blk.45 165.4427
  logits max|x|=330.6034
  ```
  Note the magnitudes: they grow to ~160 and stay there. That is plausible for residual
  streams, but it is also consistent with a missing normalisation or a wrong one.
- Not the prompt format. See §7.4.
- Not the tokenizer. Encoding is identical to the owner's own independent run.
- Not the embedding lookup or the tied output projection — the row read is
  `token * n_embd * 2` bytes into a `(3840, 262144)` table, which matches GGUF's
  row-major `ne[0]`-fastest layout, and the logits step re-reads the same table.

---

## 10. Ranked hypotheses for the remaining fault

Ordered by cost-to-test first, then plausibility. Each is a real suspect; none is
confirmed. **Do not tell the owner one of these "is" the bug until it is measured.**

### A. `rope_freqs.weight` is ignored — and it is per-dimension, not a formula
The file ships a 256-float table. Gemma 4 uses it to scale rotation frequencies per
dimension (this is how it differs from the simple `base^(-2i/d)` formula). The engine
computes `freq_base.powf(-2i/n_rot)` instead and never reads the table. Wrong rotation
angles corrupt every attention head, and the damage is coherent — it does not produce
NaN, it produces confident garbage, which matches the symptom exactly.
Also note the table's first values are `1.0, 1.0, 1.0, 1.0` where the engine's formula
gives `1.0, 0.94746353, 0.89768713, 0.85052582` — a concrete, visible divergence.
**Cost: one read + a lookup. Start here.**

### B. The head geometry may be misderived
`head_count = 16` with `key_length = 512` gives `q_dim = 8192` against `n_embd = 3840`,
and `o_in = 16 × 512 = 8192`. Either the model really is built this way, or the shape
derivation is wrong. `head_count_kv` is a per-layer array that the code reads with
`get(i)`; if any layer's entry is 0 or missing the fallback silently becomes 1 KV head.
Verify against the real `blk.0.attn_q.weight` / `attn_k.weight` / `attn_output.weight`
dims before assuming.

### C. V tied to K, and the ordering of the copy
There is no `attn_v.weight` in the file, so the code sets `v = k`. It does that **before**
rotary embedding is applied to `k`. If V is genuinely tied to K here, it is far from
obvious whether the tied V should be the pre-rotated or post-rotated K — and choosing
wrong makes attention semantically meaningless while every number stays finite. This
one is architecturally suspicious and deserves a direct look at the Gemma 4 attention
definition.

### D. RMSNorm may be missing Gemma's `+1`
`math::rms_norm` computes `x * scale * w`. Gemma's reference RMSNorm is
`x * (1 + w)` — the weight is a delta around zero. If this file stores raw `w`, then
multiplying by `w` alone both omits the +1 and under-scales every normed vector.
Whether the converter folded the +1 in is **an empirical question**, and the mean of a
norm tensor answers it: near `1.0` ⇒ folded in, near `0.0` ⇒ not folded and the code is
wrong. `tools/probe_norms.py` prints exactly this.

### E. Post-norm placement
The code applies `post_attention_norm` to the attention output before the residual add
and `post_ffw_norm` to the FFN output before adding, with `layer_output_scale` applied
only to the FFN branch. Gemma 2/3 apply the post-norms to the sublayer outputs, so the
shape of this is probably right — but the exact placement of the scale is worth checking
against a reference implementation.

### F. Softmax temperature at sampling
`main.rs` calls `math::softmax(&mut last_logits, 0.8)`. With a single dominant logit this
cannot matter, so it is **not** the cause of the repetition. Leave it alone until the
distributions are sane, then revisit.

---

## 11. The first thing to run

`tools/probe_norms.py` is a standalone parser that reads the GGUF and prints:

- the data offset and alignment (sanity check on the parse),
- the real dims of `token_embd`, `blk.0.attn_q/k/v/output`, `ffn_gate/up/down`, `output`
  — this settles **hypothesis B**,
- for every norm tensor: `mean`, `min`, `max`, and how many values are nonzero
  — this settles **hypothesis D** in one shot,
- the first 8 values of `rope_freqs.weight` and every `blk.0`/`blk.1` tensor with its
  dtype — this gives the numbers needed for **hypothesis A**.

```
scp -i /home/accio/.ssh/mia_box tools/probe_norms.py <user>@ssh.lightning.ai:/tmp/
ssh ... 'python3 /tmp/probe_norms.py'
```

It is read-only and takes seconds. **It was written but never run** — SSH went back to
`Permission denied (publickey)` immediately before it could be executed. Run it first and
the two cheapest hypotheses are answered with data instead of argument.

Then, in this order:

1. Fix A (use the table) and re-run with the **same prompt** so the comparison is
   like-for-like. A 20-token prompt is ~13 minutes, so launch it in the background with
   `nohup ... > /tmp/gen.log 2>&1 &` and poll the log.
2. If still degenerate, apply the answer from the probe to B and D.
3. If still degenerate, examine C (the tied V) against the architecture definition.
4. Only after the text is correct, go to §12.

---

## 12. Known gaps, in priority order

1. **Prefill does not batch.** `Model::forward` takes one token; the prefill loop calls it
   per prompt token, so a 20-token prompt reads the whole model 20 times (244 GiB, 13
   minutes). Each layer should process all prompt positions in one pass — one read,
   many tokens. This is the single largest speed win available and it is a *correctness of
   design* issue, not an optimisation.
2. **No K-quant support.** `math::decode` handles F32/F16/BF16 only and
   `Model::open_full` rejects anything else. A Q4_K_M 12B is ~6.5 GB and fits in RAM —
   which would change the whole speed picture. This is why the owner's earlier llama.cpp
   run (Qwen2.5 14B Q4_K_M, ~2.4 tok/s) was faster than anything Stratum can do yet.
3. **`rope_freqs.weight` ignored** — see §10 A.
4. **No MoE routing code at all.** No router, no expert selection, no expert-level
   prefetch. Relevant because MoE is the architecture class where this engine's design
   should win: a token reads only the experts it routes to. DeepSeek and Qwen MoE use it.
5. **No chat interface.** There is no `stratum chat`. `generate` is a one-shot command.
   The owner explicitly asked for an interactive terminal chat where he types a question
   and the model answers in English. That is a hard deliverable (§1).
6. **KV cache.** `KvCache` allocates `max_len × kv_dim` f32 for all 48 layers — 84 MiB at
   128 tokens. At the 131072 context the model allows it would be enormous; it will need
   to become paged or sliding-window-aware per layer.
7. **Tier throughput.** §7.3 read at 469 MB/s where §7.2 managed 744 MB/s. Pinning helped
   the arithmetic but the tiered path is not overlapping reads with compute well
   (waiting on disk 62%). Worth measuring once correctness is fixed.

---

## 13. Environment gotchas that cost hours

- **The server hostname changes on restart.** `cs-01ma1war6z44graggbnchkdt9w` became
  `cs-01ma2awfnx9v4bzrfmetv5htjy`. After a change, SSH fails with
  `Host key verification failed` or `Permission denied (publickey)`. Use the
  `StrictHostKeyChecking=no` + `UserKnownHostsFile=/dev/null` pair from §3.
- **A tarball upload can silently not land.** Once a `tar xzf` extracted a stale file
  because the earlier `scp` had failed and the error was swallowed. Always `md5sum` the
  tarball on both ends before extracting, and prove the source refreshed (e.g.
  `grep -c "" src/tokenizer.rs` or `grep -c chat_prompt src/*.rs`).
- **Never `rm -rf src` before the new copy arrives.** That was done once and the server
  copy was lost mid-edit; it was recovered from local.
- **`/tmp` is swept** — test fixtures must not live there.
- **`llama.cpp` reference run never produced output.** Two attempts, 600 s timeout each,
  stuck at "Loading model..." — no reference comparison exists for this file/prompt. If
  the next AI can get llama.cpp to emit a completion for the same prompt, that is an
  extremely valuable ground truth: same file, same prompt, compare logits or at least
  text. **Do not assume it is impossible — it simply has not been made to work yet.**
- **Discord/Notes on process**: long runs are minutes long. `timeout 600` on an SSH
  command that needs 13 minutes will kill the wrapper, not the remote job. Use `nohup`
  on the remote side and a short polling command.

---

## 14. The previous AI's mistakes — read so you do not repeat them

The owner asked for these to be included. They are accurate and they are the reason he is
short-tempered about this project.

1. **Reported prompt token IDs as if they were generated tokens.** He had asked whether
   the model replied; the answer given was a list of input IDs.
2. **Quoted tokens/sec measured on a broken forward pass.** Numbers from a pass that
   output `<pad>` were presented as performance results.
3. **Declared a 750 MB/s "physics ceiling"** before testing parallel reads. The number was
   roughly right; the claim was not tested. He called this out and required the parallel
   test.
4. **Built tiering late.** He had to say "combine both RAM and storage" more than once
   before it was built, while 13 GB of RAM sat idle holding 2.9 MB of norms.
5. **Asked "should we continue?"** after he had already said continue.
6. **Went silent.** He had to ask "have you done with everything… I don't understand what
   you are doing please."
7. **Led with "it can't be done"** instead of researching, repeatedly. His response:
   "you only came up with I cannot it cannot we can't be able to do it… don't waste my
   credit anymore."
8. **Claimed the chat template would fix the output.** It did not. It was a necessary fix
   and it was verified correct, but it was presented with more confidence than the
   evidence supported, and the run came back with ` فعل` six times. **State confidence
   honestly: the template is verified; the forward pass is not fixed.**

What he actually wants from you, in his framing: a system he can talk to in English, that
runs a big model on machine small enough that it does not fit, using storage and RAM
together, faster than it currently is — and a straight account of what is measured versus
what is hoped.

---

## 15. Exact state at handoff

Local repo `project/stratum`:

```
a09c9cf  Apply the Gemma 4 chat template instead of raw text      <- NOT pushed
56ac03a  Fix GGUF data offset alignment, which produced NaN      <- on GitHub (main HEAD)
43253ef  Tiered weight storage: pin layers in RAM, stream the rest
819d886  GGUF parser, compute kernels, and prefetch pipeline
4fd748d  Merge remote-tracking branch 'gh/main'
016f89b  Direct I/O layer and cold storage benchmark
```

- GitHub `refs/heads/main` is at `56ac03a` (verified with `git ls-remote`).
- `a09c9cf` and everything after it is local only, because no GitHub token is available.
- Server `/home/zeus/stratum` was last synced with the tree at `a09c9cf` plus two extra
  tokenizer tests (35 tests pass there). It is not a git checkout you can rely on — treat
  local as the source of truth and sync by tarball with an md5 check.
- **SSH was refusing the key again at the moment of handoff** (`Permission denied
  (publickey)`). The last confirmed working state was: server built, tests pass, the run
  in §7.4 completed.
- Nothing is running. No background job is left on the box.

---

## 16. The owner's ideas, in the order he gave them

He asked that these be remembered individually. Preserve them.

1. Build our own inference engine instead of abandoning the smart model for a faster one.
2. If a model cannot fit in RAM, program our own form of RAM out of storage.
3. Storage is abundant — use it rather than treating it as scarce.
4. Combine RAM and storage to work together: when 32 GB is needed and only 15 GB is
   available, the rest comes from storage, so RAM still makes replies faster.
5. Treat storage as a bucket with a guaranteed delivered amount, not a fragile pipeline —
   a provider throttling must not break the whole system.
6. The engine must answer in plain English conversation, never token IDs, like a chat
   system.
7. Solve the token-speed problem by doing the research rather than declaring it impossible.
8. Never assert a hardware limit before it has actually been run and measured.
9. Give him commands he can run himself and paste the output back.
10. Explain plainly what is being built and where it stands instead of working silently.
11. Fix correctness bugs before producing more speed numbers.
12. Keep pushing the work to GitHub so it is published.

---

## 17. One-paragraph summary for the next AI

Stratum is a Rust engine that streams a 23 GB Gemma 4 12B BF16 GGUF from a 737 MB/s disk
with as much as 11.82 GiB pinned in a 16 GB machine's RAM, so a model that does not fit
can still run. It parses, tokenizes, tiers and streams correctly, and 35 tests pass. Its
generated text is wrong: one token repeated, `[136511 × 6]`, with a correctly formatted
Gemma 4 prompt and all-finite activations. The cheapest untested suspects, in order, are
the ignored `rope_freqs.weight` table, the head-geometry derivation, the tied V, and a
possible missing `+1` in Gemma's RMSNorm — and `tools/probe_norms.py` answers the last
two plus the geometry in seconds, and has not been run yet. After correctness, the big
wins are batched prefill (a 20-token prompt currently reads the model 20 times) and
K-quant support (a Q4_K_M 12B is 6.5 GB and would fit in RAM). Report only what is
measured, never announce an impossibility before testing it, and never call token IDs an
answer.
