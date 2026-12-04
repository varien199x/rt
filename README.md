# `qwen4-rt` — Minimal, Cache-Aware Local Inference Runtime & Freehand Workspace

A lightweight, Rust-native CUDA/Blackwell inference engine and Freehand-compatible agent runtime targeting **`Qwen/Qwen4-35B-A3B`** (`Q4_K_M` GGUF) on NVIDIA RTX 5090 (32 GB VRAM) under Linux / WSL2.

> **Milestone Status:**
> - **Implementation milestone:** Complete and frozen.
> - **Experimental validation milestone (production 40-layer `Qwen4-35B-A3B`):** Pending completion of the 32.9 GB GGUF download (Shards 2 & 3). All numerical, throughput, and context-edit measurements reported below are **explicitly labeled** as either **Real Shard-1 Artifact Verification** or **Reduced 4-Layer Test Model Measurements** — never extrapolated to production 35B claims.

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
  qwen4-agent (Transactional session/, Freehand & Conventional loops, bwrap-isolated bash, compute meter)
        │
  qwen4-core (GGUF mmap, 248K BPE tokenizer, Qwen4 Jinja serializer & XML tool parser, hybrid checkpoints)
        ├── NativeCudaEngine (Blackwell sm_120 CUDA kernels + host-mmap IQ4_NL/Q5_0/Q4_K PLE/embd)
        └── LlamaRefEngine   (persistent stdio JSONL bridge to pinned libllama / llama-ref-worker)
```

- **Hybrid state layout (`Qwen4-35B-A3B`):** 40 layers = `10 × (3 × Gated DeltaNet + 1 × QSA)`. Destructive recurrent state is fixed-size (`66.16 MiB` total across 30 DeltaNet layers + 1 PLE dilated conv1d); append-only QSA FP16 KV + raw/4-token-pooled Lightning Indexer caches truncate in `O(1)` time for any prefix; `per_layer_token_embd.weight` (`~11.5 GiB`) remains host-mmap'd.
- **Evaluation isolation:** `evals/agent_suite.py` enforces `QWEN4_SANDBOX=bwrap` by default (`bwrap --unshare-all --die-with-parent --clearenv`), providing kernel-enforced filesystem, PID-namespace, and network isolation independently of Bash `setsid`/`killpg` process-group management.

## Build & Run

```bash
# Build Rust-native CUDA runtime & run workspace tests
bash scripts/build_rust.sh --cuda

# Build pinned llama.cpp CUDA (sm_120a) + persistent llama-ref-worker bridge
bash scripts/build_llamacpp.sh

# Download & verify pinned Qwen4-35B-A3B Q4_K_M shards (32.9 GB)
bash scripts/download_model.sh

# Run the complete prioritized 40-layer Qwen4-35B-A3B validation suite (once all 3 shards are present)
bash scripts/run_full_35b_eval.sh
```

---

## Verification Evidence (Strictly Separated by Scope)

### A. Production Artifact Verification (Real `Qwen4-35B-A3B` Shard 1 + Official Tokenizer)
- Verified exact 40-layer `qwen4exp` hparams from `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (`n_embd=2048`, `hc=4`, `hc_low_rank=256`, `256` routed experts `top-8`, `30` DeltaNet + `10` QSA, `16` PLE heads × `128`, `248,320` vocab).
- **100% token-for-token parity** (`11/11` diverse English/code/JSON/SQL/URL/Unicode/CJK/emoji/bash inputs) between Rust `Qwen4Tokenizer` and pinned official Hugging Face `Qwen/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json`.
- Anti-injection verification: literal `<|im_end|>`, `<tool_call>`, `</think>` in user text never emit special control IDs.
- PLE n-gram hashing continuity verified identical between single-shot and chunked prefill.

### B. Reduced 4-Layer `qwen4exp` Test Model Measurements (RTX 5090, WSL2 Ubuntu 26.04, CUDA 13.3)
> **Scope note:** Measurements in Section B use a miniature 4-layer `qwen4exp` test model (`n_embd=256`, `3×DeltaNet + 1×QSA`, `top_k=16` sparse blocks, `16` MoE experts `top-4`, `8×32` PLE) in both `F32` (78.5 MB) and `llama-quantize Q4_K_M` (12.8 MB: `Q4_K`, `Q6_K`, `Q5_0`, `F16`, `F32`). They validate kernel math, state invariance, and synchronization only; they do **not** measure production 35B speed or quality.

1. **Differential Numerical Fidelity (`pinned llama.cpp @ e86f02bc` vs `NativeCudaEngine`, `differential_reduced.rs`):**
   - **Reduced `F32` (`64..1024 tok`):** `KL = 7.28e-8..5.25e-7`, `RMSE = 3.88e-4..1.03e-3`, `top1 = 5/5`, `top10 = 10/10` at every length. Free-running 32-step greedy decode: **`32/32` exact token match** (`post-decode KL = 7.83e-8`, `vs_fresh_max = 4.56e-6`). 6-step repeated live context edits: `vs_fresh_max ≤ 1.19e-7`, `vs_llama_kl ≤ 5.36e-6`, `top1 = 6/6`.
   - **Reduced `Q4_K_M` (`64..1024 tok`):** `KL = 1.92e-5..7.03e-5`, `RMSE = 6.27e-3..1.18e-2`, `top1 = 5/5`, `top10 = 10/10` at every length (residual `~7e-3` RMSE reflects `llama.cpp`'s 8-bit `Q8_1`/`Q8_K` activation quantization vs our FP32-activation dequant). Teacher-forced 32-step incremental decode: `vs_fresh_max = 5.30e-6`, `vs_llama_kl = 3.33e-5`, `top1 = true`, `top10 = 9/10`. 6-step repeated live edits: `vs_fresh_max = 0.00e0` on all 6 steps, `top1 = 6/6`.
   - **Standalone GPU vs CPU quant kernel tests (`cuda_kernels_verify.rs`):** `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` GEMV (`< 1e-3`), HC (`< 1e-5`), DeltaNet save/restore (`< 1e-6`).

2. **Audited Context-Edit State Reconstruction (Reduced 4-Layer Model, Unbiased `OrdinaryPrefix`, GPU-Synced):**
   `toks_before` represents the completed prior turn (`add_generation_prompt = false`), so pure appends reuse 100% of `OrdinaryPrefix` directly without artificial penalty:
   - `append_new_message` (pure append): `OrdinaryPrefix = 41 tok / 1.33 ms (fresh=false)` vs `CheckpointAware = 41 tok / 1.43 ms` (**0.93× parity**, `max_diff = 0.00e0`).
   - Late-history backward edits (`remove_final_message`, `edit_across_checkpoint_boundary`): `OrdinaryPrefix = 29.1–32.1 ms (fresh=true)` vs `CheckpointAware = 1.46–2.09 ms` (**15.4×–20.0× faster**, `max_diff = 0.00e0`).
   - Short log summarization / revision restore (`replace_large_log_with_summary`, `restore_earlier_revision`): **2.44×–2.49× faster** (`max_diff = 0.00e0`).
   - Early-history edits (`edit_first_user_message`, `reorder_historical_messages`, `edit_across_qsa_4tok_block_boundary`, `edit_causing_non_prefix_token_shift`): **0.85×–1.27×** (`max_diff = 0.00e0`) — demonstrating directly that early edits invalidate most of the suffix.

3. **GPU-Synced Warm Throughput (Reduced 4-Layer `F32` Model, Explicit `cuda_sync` / `llama_synchronize`):**
   - `rust-cuda-native` (warm `128/512/1024 tok`, `gen=32`): prefill `68.1k / 70.8k / 69.3k tok/s` (`1.88 / 7.23 / 14.77 ms`), decode `833–838 tok/s` (`p50 ITL = 1.09–1.14 ms`), cold warmup `11.6 ms`.
   - `llama.cpp-ref` (warm `128/512/1024 tok`, `gen=32`): prefill `6.2k / 42.8k / 131.5k tok/s` (`20.54 / 11.96 / 7.79 ms`), decode `1,662–1,753 tok/s` (`p50 ITL = 0.46 ms`), cold warmup `449.2 ms`.

### C. Agent Isolation, Session Integrity & Minimalism Audit
- **Kernel-enforced eval isolation (`sandbox_isolation.rs`):** Verified live under `QWEN4_SANDBOX=bwrap` that host filesystem read/write escapes, outbound network sockets, host env secret leaks, and detached `setsid` background daemons (escaping Bash process groups) are all blocked/reaped independently of Bash process-group management, while workspace writes and `$FREEHAND_TRANSCRIPT` edits succeed. `Conventional` `read_file`/`write_file` path and symlink escapes are explicitly rejected.
- **Minimalism audit (`scripts/minimalism_audit.sh`):** Stripped CUDA release binary `4.7 MiB`, only non-system dynamic lib `libcudart.so.13`, `9` root `[workspace.dependencies]` entries, `11` unique direct external crate dependencies across all 4 workspace crates (`qwen4-core`: 7, `qwen4-agent`: 5, `qwen4-tui`: 5, `qwen4-cli`: 4), `115` total packages in `Cargo.lock` (`111` resolved external crates + `4` workspace members), `1` exposed tool (`bash`) in Freehand mode, `0` external services.

### D. Production 40-Layer `Qwen4-35B-A3B` Measurements
- **Not yet measured.** Run `bash scripts/run_full_35b_eval.sh` once Shards 2 & 3 are available locally (see [LIMITATIONS.md](LIMITATIONS.md)).
