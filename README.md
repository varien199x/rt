# `qwen4-rt` — Minimal, Cache-Aware Local Inference Runtime & Freehand Workspace

A lightweight, Rust-native CUDA/Blackwell inference engine and Freehand-compatible agent runtime targeting **`Qwen/Qwen4-35B-A3B`** (`Q4_K_M` GGUF) on NVIDIA RTX 5090 (32 GB VRAM) under Linux / WSL2.

## Design Goals

1. **Model-directed, cache-aware context management:** The model inspects and edits its own `transcript.json` via a single `bash` tool. At generation boundaries (and mid-turn), the runtime validates edits transactionally, applies the exact Qwen4 chat template and 248,320-token BPE tokenizer, finds the longest identical token prefix, restores the latest compatible bounded hybrid inference-state checkpoint (`~66.16 MiB` fixed-size recurrent state + `O(1)` QSA KV/indexer truncation), replays only the changed suffix, and exposes real measured replay costs without prescribing compaction.
2. **Observable Unix-utility terminal workspace:** Single stripped `4.6 MiB` executable (`qwen4-rt`) with interactive Ratatui TUI (`F1 Chat`, `F2 Context`, `F3 Shell`, `F4 Stats`), persistent stdio JSONL worker (`worker --jsonl`), CLI subcommands, and zero HTTP/localhost networking.
3. **Controlled experimental rigor:** Dual-backend architecture separating the inference core (`rust-cuda-native` vs pinned `llama.cpp-ref` bridge) from the agent runtime (`freehand`, `freehand-no-edit`, `conventional`), enabling apples-to-apples fidelity, throughput, and end-to-end compute-per-solved-task measurement.

## Pinned Authority Revisions (`pins.json`)

| Artifact | Authority | Pinned Revision / Hash |
|---|---|---|
| Model & tokenizer | `Qwen/Qwen4-35B-A3B` | `849378c8db0d4537b7c6731738147378729d8920` |
| GGUF (`Q4_K_M`, 3 shards, 32.90 GB) | `ggml-org/Qwen4-35B-A3B-GGUF` | Shard 1 `3541f3a4…`, Shard 2 `5adee87d…`, Shard 3 `70d8ede7…` |
| Freehand reference | `microsoft/FreeHand` | `a60d2bf0c0f1d26d81b2767942be0ee86b394fa9` ([paper](https://arxiv.org/html/2612.02442v1)) |
| Reference inference engine | `ggml-org/llama.cpp` | `e86f02bcd58974baba75cc1f404486c0c7c7a111` (PR #33626 `qwen4exp`) |

## Architecture

```text
qwen4-rt (Ratatui TUI / CLI / JSONL stdio worker)
        │
  qwen4-agent (Transactional session/, Freehand & Conventional loops, POSIX-setsid bash, compute meter)
        │
  qwen4-core (GGUF mmap, 248K BPE tokenizer, Qwen4 Jinja serializer & XML tool parser, hybrid checkpoints)
        ├── NativeCudaEngine (Blackwell sm_120 CUDA kernels + host-mmap IQ4_NL PLE table)
        └── LlamaRefEngine   (persistent stdio JSONL bridge to pinned libllama / llama-ref-worker)
```

### Qwen4-35B-A3B Hybrid State & 32 GB VRAM Budget

- **40 layers** = `10 × (3 × Gated DeltaNet + 1 × Qwen Sparse Attention)`, `n_embd = 2048`, Hyper-Connections `hc = 4`, `hc_low_rank = 256`, `256` routed experts (`top-8`), shared gated expert, `vocab_size = 248,320`.
- **Host-resident mmap PLE table:** `per_layer_token_embd.weight` (`160,003,086 × 128`, `IQ4_NL`, `~11.5 GiB`) stays memory-mapped on host ext4 with 64-bit XOR n-gram hashing + EOS resets, leaving the `~21 GiB` trunk + experts resident inside 32 GB RTX 5090 VRAM.
- **Fixed-size recurrent checkpoints (`66.16 MiB` total):** 30 DeltaNet layers (`S [32×128×128]` + conv1d `[3×8192]`) + 1 PLE dilated conv1d (`[9×8192]`).
- **O(1)-truncatable QSA state (10 layers):** FP16 KV cache (`2` KV heads × `256`) + raw/4-token-pooled Lightning Indexer keys (`128` dim, partial NeoX RoPE `64` dim, `top_k = 2048`). Truncating back to any checkpoint prefix costs zero replay work on QSA caches.

## Build & Setup (WSL2 Ubuntu + CUDA 13.3 / Blackwell `sm_120`)

```bash
# 1. Build Rust-native CUDA runtime & run workspace tests
bash scripts/build_rust.sh --cuda

# 2. Build pinned llama.cpp CUDA (sm_120a) + persistent llama-ref-worker bridge
bash scripts/build_llamacpp.sh

# 3. Download & SHA-256 verify pinned Qwen4-35B-A3B tokenizer + Q4_K_M GGUF shards (32.9 GB)
bash scripts/download_model.sh
```

## CLI Entrypoints

```bash
qwen4-rt                                          # Interactive Ratatui TUI
qwen4-rt doctor --json                            # GPU, VRAM, model, and backend diagnostics
qwen4-rt models --json                            # Discover local GGUF models
qwen4-rt inspect <model.gguf> --json              # Full Qwen4 hparams & PRD Sec. 5 memory breakdown
qwen4-rt chat -m <model.gguf> --backend native-cuda
qwen4-rt run  -m <model.gguf> --backend native-cuda -p "Explain QSA pooling."
qwen4-rt agent -m <model.gguf> --harness freehand --cache-policy checkpoint-aware --meter compute-aware -p "<task>"
qwen4-rt worker -m <model.gguf> --jsonl           # Persistent versioned stdio JSONL worker
qwen4-rt bench -m <model.gguf> --json --prompt-lens 128,512,2048,8192,32768 --gen-tokens 64
qwen4-rt eval -m <model.gguf> --suite fidelity    # Pinned llama.cpp vs NativeCudaEngine logits + tokenizer
qwen4-rt eval -m <model.gguf> --suite context     # 9 transcript-edit reconstruction cases vs fresh prefill
python3 evals/agent_suite.py --model <model.gguf> --conditions A,B,C,D,E,F --out results/agent_eval.json
```

## Verified Results (RTX 5090, WSL2 Ubuntu 26.04, CUDA 13.3)

### 1. Real 248,320-Token Vocabulary & Hparams (Shard 1 GGUF)
- Exact header/hparams parsing on `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (`40` layers, `248,320` vocab, `ignore_merges = true`, `16` PLE heads × `128`).
- **100% token-for-token parity** (`11/11` diverse English/code/JSON/SQL/URL/Unicode/CJK/emoji/bash inputs) against pinned Hugging Face `Qwen/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json`.
- Anti-injection verification: literal `<|im_end|>`, `<tool_call>`, `</think>` in user text never emit control token IDs.
- Single-shot vs chunked PLE n-gram hashing identity verified.

### 2. Quantized CUDA Kernel & Differential Numerical Fidelity
- Exact CPU-vs-GPU verification (`< 1e-3` max error) on RTX 5090 for `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` GEMV, Hyper-Connections (`< 1e-5`), and Gated DeltaNet checkpoint save/restore/replay (`< 1e-6`).
- End-to-end differential logits comparison (`llama.cpp-ref` @ `e86f02bc` vs `rust-cuda-native`) on architecture-complete 4-layer `qwen4exp` test GGUF exercising HC + PLE + 3×DeltaNet + sparse QSA (`top_k = 16` blocks) + 16-expert MoE + shared expert:
  - Prompt 0 (`105 tok`): **`KL = 4.25e-8`**, `RMSE = 2.91e-4`, `max_abs = 1.14e-3`, **`top1 = exact`**, **`top10 = 10/10`**.
  - Prompt 1 (`116 tok`, exact 4-tok block boundary): **`KL = 3.56e-8`**, `RMSE = 2.61e-4`, `max_abs = 8.44e-4`, **`top1 = exact`**, **`top10 = 10/10`**.

### 3. Context-Edit State Reconstruction Invariance (9 Transcript Edit Cases + 3 Session Tests)
- All 9 transcript-edit patterns (append, tail removal, large tool-log summarization, first-user edit, message reordering, revision restore, cross-4-token QSA block boundary edit, cross-checkpoint edit, non-prefix token shift) matched fresh prefill with **`0.0` max absolute logit diff (`KL = 0.0`, `RMSE = 0.0`)** on `NativeCudaEngine` (`0.31–0.97 ms` restore, **32×–100× faster replay** on tail appends/removals/edits vs ordinary prefix cache).
- Session layer tests verify malformed JSON rejection + atomic rollback, revision restoration, mid-turn `$FREEHAND_TRANSCRIPT` edits from live Bash, and POSIX process-group (`setsid` / `killpg`) timeout reaping.

### 4. CUDA Prefill/Decode Optimization (Measured on RTX 5090, 4-Layer `qwen4exp`)
Replacing host `cudaMemcpy` split loops with fused kernels (`k_split_hc_lo_inject_silu`, `k_pack_gdn_ba`), adding on-GPU 31-step binary-search QSA top-K selection (`k_qsa_select_topk_blocks`, zero per-layer D2H sync), and adding `T_TILE = 8` quantized GEMM (`k_qmatvec_tiled<8>`):
- `512 tok` prefill: `77.22 ms` (`6,630 tok/s`) → **`8.46 ms` (`60,504 tok/s`, 9.1× faster)**
- `1024 tok` prefill: `141.04 ms` (`7,260 tok/s`) → **`17.56 ms` (`58,321 tok/s`, 8.0× faster)**
- Decode: `620 tok/s` → **`777 tok/s` (+25%)**

### 5. Minimalism Audit (`scripts/minimalism_audit.sh`)
- Stripped CUDA-linked release binary: **`4.6 MiB`** (`4,764,064` bytes)
- Dynamic runtime dependencies beyond libc/libstdc++: **`libcudart.so.13` only**
- Total SLOC (Rust + CUDA + C++ ref bridge): **`11,909` lines**
- Direct Cargo workspace dependencies: **`18`** (`115` transitive locked crates)
- Model-facing tools in Freehand mode: **`1` (`bash`)**; external services required: **`0`**
