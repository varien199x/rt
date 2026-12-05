# `qwen4-rt` — Minimal, Cache-Aware Local Inference Runtime & Freehand Workspace

A lightweight, Rust-native CUDA/Blackwell inference engine and Freehand-compatible agent runtime targeting **`Qwen/Qwen4-35B-A3B`** (`Q4_K_M` GGUF) on NVIDIA RTX 5090 (32 GB VRAM) under Linux / WSL2.

> **Milestone Status:**
> - **Implementation milestone:** Complete (base commit `30affc8` preserved; evaluation-rigor & 40-layer CUDA fixes layered on top).
> - **Experimental validation milestone (production 40-layer `Qwen4-35B-A3B-Q4_K_M`):** **Complete.** All three pinned GGUF shards (`32.90 GB`, SHA-256 verified) executed through `NativeCudaEngine`, pinned `llama.cpp` (`e86f02bc`), the interactive Ratatui terminal workspace (`qwen4-rt`), and the 7-condition × 20-task `bwrap`-isolated agent suite (`140` episodes). Reduced 4-layer measurements (Section B) and production 40-layer measurements (Section D) are strictly separated below.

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

# Package stripped distribution: `lite` (default, host CUDA) or `standalone` (bundled CUDA)
python3 scripts/package_dist.py --profile lite --dist-dir dist-lite
python3 scripts/package_dist.py --profile standalone --dist-dir dist-standalone

# Check GPU, model, worker, and shared-library health (reports missing/incompatible CUDA libs)
./dist-lite/qwen4-rt doctor --json

# Run default practical configuration (llama-ref + FreehandNoEdit + OrdinaryPrefix + Basic)
./dist-lite/qwen4-rt
./dist-lite/qwen4-rt agent --workspace ./project --task "..."

# Explicitly select the experimental Rust-native CUDA backend
./dist-lite/qwen4-rt --backend native-cuda agent --workspace ./project --task "..."

# Run the complete prioritized 40-layer Qwen4-35B-A3B validation suite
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

### D. Production 40-Layer `Qwen4-35B-A3B-Q4_K_M` Measurements (RTX 5090 32 GB, WSL2 Ubuntu 26.04, CUDA 13.3)

All raw machine-readable outputs are archived under [`results/35b_final/`](results/35b_final/).

#### 1. Model Loading, Memory Residency & Interactive Terminal Workspace
- **Verified GGUF artifact (`01_inspect_35b.json`):** `32,897,838,496 B` (`30.64 GiB`) across 3 SHA-256-verified shards, `882` tensors (`133 BF16`, `324 F32`, `1 IQ4_NL`, `120 Q4_K`, `304 Q8_0`), `19.90 GiB` GPU-resident weights (`16.87 GiB` routed experts, `2.41 GiB` main LM, `0.49 GiB` hyper-connections, `0.12 GiB` shared experts), `10.73 GiB` host-mmap `per_layer_token_embd.weight` (`IQ4_NL`), `66.16 MB` (`63.09 MiB`) fixed recurrent state (`30×` DeltaNet + `1×` PLE conv1d), `840 MiB` QSA KV + Lightning Indexer at `32K` context (`fits_32gb_vram: true`).
- **248K tokenizer parity (`01d_tokenizer_parity_35b.log`):** `12/12` exact token-for-token match between Rust `Qwen4Tokenizer` and pinned `llama.cpp` (`e86f02bc`) on the full 3-shard model (`0.76 s`).
- **Smoke inference & interactive TUI (`01b_smoke_native.json`, `01c_tui_native_35b.json`, `01e_smoke_llamaref.json`):** Both `native-cuda` (`21.65 GiB` VRAM) and `llama-ref` (`25.35 GiB` VRAM) loaded and generated exact `"4"` on `"What is 2 + 2?"`. Live PTY verification of the interactive Ratatui terminal workspace (`qwen4-rt --backend native-cuda`) confirmed `exit_code = 0`, `12.61 s` load, `1.70 s` response (`"4"`), header/backend rendering, and `F4 Stats` tab switching on the real 40-layer model.

#### 2. Full 40-Layer Numerical Fidelity & 128-Token Autoregressive MoE Trajectories (`02_fidelity_35b.json`)
Comparing `NativeCudaEngine` (FP32 activations) against pinned `llama.cpp` (`e86f02bc`, `Q8_1` GPU activation quantization) on the identical `Q4_K_M` GGUF:
- **Tokenization (`4/4`):** `100%` exact token match (including anti-injection control markers).
- **Single-step prefill (`35–37 tok`):** `top1 = 2/2`, `top5 = 4/5 & 5/5`, `top10 = 10/10 & 9/10`, `KL = 3.68e-5 & 2.19e-2`, `RMSE = 0.455–0.509`.
- **128-token greedy autoregressive trajectories (MoE routing sensitivity):**
  - `code_explanation_128` (`48`-tok prompt): **`43` consecutive exact greedy tokens** (first divergence at step 43: `" implementation"` vs `" design"`); teacher-forced end-of-trajectory logits (`176 tok`): **`KL = 3.09e-6`**, `top1 = true`, `top5 = 5/5`, `top10 = 9/10`, `RMSE = 0.394`.
  - `algorithm_derivation_128` (`43`-tok prompt): **`42` consecutive exact greedy tokens** (first divergence at step 42: `"/st"` vs `"/set"`); teacher-forced end-of-trajectory logits (`171 tok`): **`KL = 1.87e-6`**, `top1 = true`, `top5 = 5/5`, `top10 = 10/10`, `RMSE = 0.273`.
- **Note on 8-warp kernel bugs caught at 35B scale (`b9e2112`):** Production 40-layer testing exposed two 8-warp `__shared__` memory race conditions in `k_qsa_sparse_gqa_gated` and `k_moe_router_topk` (`qwen4_kernels.cu`) that were invisible on the 4-layer reduced model (`1–2` warps). Fixing them eliminated `max_abs = 15.32` non-determinism (to exact `0.00e0`) and improved greedy prefix agreement from `7–25` tokens to `42–43` tokens.

#### 3. GPU-Synced Throughput, Latency, Memory & IPC (`03_bench_*.json`, `gen=64`, `gpu_synced=true`)

| Backend | Prompt Len | Prefill (tok/s) | TTFT (ms) | Decode (tok/s) | p50 / p95 ITL (ms) | VRAM Used (GB) | Host RSS (GB) | IPC Overhead (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp-ref` | 128 | 287.1 | 446.9 | 168.7 | 5.56 / 6.28 | 27.89 | 1.70 | 3.35 |
| `llama.cpp-ref` | 512 | 6,568.7 | 79.0 | 162.7 | 5.77 / 6.97 | 27.90 | 1.70 | 3.27 |
| `llama.cpp-ref` | 2,048 | 8,088.3 | 254.2 | 158.8 | 5.97 / 6.92 | 27.88 | 1.71 | 3.43 |
| `llama.cpp-ref` | 8,192 | 8,381.0 | 979.1 | 166.0 | 5.66 / 6.31 | 27.88 | 1.71 | 5.06 |
| `llama.cpp-ref` | 32,768 | 7,375.2 | 4,444.5 | 155.4 | 6.04 / 7.21 | 27.80 | 1.71 | 10.44 |
| `rust-cuda-native` | 128 | 69.3 | 1,847.4 | 50.0 | 16.44 / 18.07 | 24.02 | 21.29 | 0.00 |
| `rust-cuda-native` | 512 | 204.6 | 2,503.7 | 53.9 | 18.57 / 19.26 | 24.02 | 21.29 | 0.00 |
| `rust-cuda-native` | 2,048 | 200.8 | 10,199.3 | 28.5 | 35.30 / 36.18 | 24.02 | 21.29 | 0.00 |
| `rust-cuda-native` | 8,192 | 191.2 | 42,850.0 | 24.2 | 35.77 / 82.30 | 23.43 | 21.29 | 0.00 |

- **Model load times:** `llama.cpp-ref` `21.27–21.97 s` (cold warmup `758–961 ms`); `rust-cuda-native` `13.20–18.69 s` (cold warmup `2,373–2,386 ms`).
- **32,768-token native-cuda note:** Deferred on `rust-cuda-native` because unbatched MoE/GEMV prefill at `~191 tok/s` takes `~171 s` for a single 32K prompt; VRAM residency at `32K` is verified (`24.02 GB` allocated at `ctx=32768` in `03_bench_native_35b_p1.json`, `3.8–4.4 GB` below `llama.cpp`). Host RSS (`21.29 GB`) reflects memory-mapped GGUF pages resident in OS page cache.

#### 4. Full 40-Layer Context Reconstruction Invariance & Checkpoint Costs (`04_context_*.json`, `ckpt_budget=2048 MiB`)

| Case (`~628 tok` base) | `native-cuda` `max_abs` / `KL` | `native-cuda` Ordinary (ms) | `native-cuda` Ckpt Edit-Only (ms) | `native-cuda` Ckpt Incl. Saves (ms) | `native-cuda` Net Speedup | `llama-ref` Ordinary (ms) | `llama-ref` Ckpt Edit-Only (ms) | `llama-ref` Ckpt Incl. Saves (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `append_new_message` | `0.0` / `0.0` | 108.3 | 112.8 | 313.0 (`5` saves) | **0.35×** (overhead) | 41.8 | 29.1 | 324.2 |
| `remove_final_message` | `0.0` / `0.0` | 3,146.9 | 62.9 | 299.7 (`5` saves) | **10.50×** (`50.0×` edit-only) | 88.8 | 65.9 | 353.8 |
| `edit_across_checkpoint_boundary` | `0.0` / `0.0` | 3,210.1 | 119.0 | 393.6 (`7` saves) | **8.16×** (`27.0×` edit-only) | 86.1 | 39.9 | 396.4 |
| `replace_large_log_with_summary` | `0.0` / `0.0` | 430.9 | 192.2 | 396.2 (`5` saves) | **1.09×** (`2.24×` edit-only) | 43.8 | 45.9 | 228.1 |
| `restore_earlier_revision` (`57 tok`) | `0.0` / `0.0` | 288.8 | 57.1 | 314.3 (`5` saves) | **0.92×** (`5.05×` edit-only) | 37.5 | 32.7 | 197.0 |
| `edit_first_user_message` | `0.0` / `0.0` | 3,237.4 | 3,137.6 | 3,359.9 (`5` saves) | **0.96×** | 90.8 | 109.5 | 366.1 |
| `reorder_historical_messages` | `0.0` / `0.0` | 3,206.9 | 3,033.9 | 3,292.3 (`5` saves) | **0.97×** | 88.6 | 106.1 | 329.3 |
| `edit_across_qsa_4tok_block_boundary` | `0.0` / `0.0` | 3,111.4 | 2,731.0 | 2,981.7 (`5` saves) | **1.04×** | 86.2 | 104.0 | 261.9 |
| `edit_causing_non_prefix_token_shift` | `0.0` / `0.0` | 3,116.8 | 2,929.0 | 3,183.3 (`5` saves) | **0.98×** | 86.6 | 112.9 | 271.3 |

- **`native-cuda` invariance:** **9/9 cases bit-exact** (`max_abs_logit_diff = 0.0`, `RMSE = 0.0`, `KL = 0.0`, `top1 = 9/9`, `top5 = 5/5`); `66.16 MB/ckpt` (`330.8–463.1 MB` retained, `0` evictions), `5.93–6.69 ms` restore, `40–52 ms` save.
- **`llama-ref` break-even & batch drift:** On `~630`-token histories where fresh `llama.cpp` prefill takes `86–91 ms`, saving `5–7` checkpoints (`158–357 ms`, `~73 MB/ckpt`, `10.8–14.4 ms` restore) makes checkpointing **net slower (`0.22×–0.25×`)** despite `1.35×–2.16×` edit-only gains; break-even on `llama.cpp` requires multi-thousand-token prefixes. `llama.cpp`'s own incremental vs fresh-prefill logits also drifted (`KL = 0.045–0.405`, `2/9` `top1` flips) due to batch-size-dependent `Q8_1` activation quantization.

#### 5. Controlled 20-Task × 7-Condition Production Agent Evaluation (`05_agent_*.json`, `bwrap`, `ctx=16384`, `ckpt_budget=2048 MiB`, `effort=low`, `temp=0.0`, `max_turns=12`, `budget=120s`, `trials=1`)

All failed and timed-out attempts (with session `metrics.jsonl` recovery) and all checkpoint save/restore costs are billed into `Total Infer (s)` and `Infer / Success`.

| Cond | Backend | Harness | Cache Policy | Meter | Solved | Failed (TO) | Total Infer (s) | Failed Infer (s) | Ckpt Save / Restore (s) | IPC (s) | Context Edits | Median Infer (s) | **Infer / Success** |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | `llama-ref` | Conventional | `OrdinaryPrefix` | `Basic` | 20/20 | 0 (0) | 94.85 | 0.00 | 0.00 / 0.00 | 0.42 | 0 | 4.04 | **4.74 s** |
| `B` | `llama-ref` | Freehand | `OrdinaryPrefix` | `Basic` | 20/20 | 0 (0) | 116.47 | 0.00 | 0.00 / 0.00 | 0.51 | 0 | 2.62 | **5.82 s** |
| `B_noedit` | `llama-ref` | FreehandNoEdit | `OrdinaryPrefix` | `Basic` | 20/20 | 0 (0) | 63.74 | 0.00 | 0.00 / 0.00 | 0.28 | 0 | 2.66 | **3.19 s** |
| `C` | `native-cuda` | Conventional | `OrdinaryPrefix` | `Basic` | 20/20 | 0 (0) | 687.68 | 0.00 | 0.00 / 0.00 | 0.00 | 0 | 27.77 | **34.38 s** |
| `D` | `native-cuda` | Freehand | `OrdinaryPrefix` | `Basic` | 20/20 | 0 (0) | 412.88 | 0.00 | 0.00 / 0.00 | 0.00 | 0 | 16.03 | **20.64 s** |
| `E` | `native-cuda` | Freehand | `CheckpointAware` | `Basic` | 18/20 | 2 (1) | 666.43 | 341.51 | 5.67 / 0.34 | 0.00 | 0 | 15.68 | **37.02 s** |
| `F` | `native-cuda` | Freehand | `CheckpointAware` | `ComputeAware` | 19/20 | 1 (1) | 416.87 | 8.28 | 6.28 / 0.36 | 0.00 | 0 | 16.80 | **21.94 s** |

#### 6. Research Hypothesis Verdicts (PRD Section 15.1)

- **H1 (*Freehand's minimal harness reduces computational expenditure without materially degrading task success*): PARTIALLY SUPPORTED — strong win for Bash-only minimalism; single-trial outlier on `B`.**
  - On `native-cuda`, `D` (Freehand) cut compute per success by **`-40.0%`** vs `C` (Conventional) (`20.64 s` vs `34.38 s`, both `20/20`, `D` faster on `19/20` tasks, `-52.8%` prefill tokens).
  - On `llama-ref`, `B_noedit` (Bash-only Freehand) cut compute per success by **`-32.8%`** vs `A` (`3.19 s` vs `4.74 s`, both `20/20`, faster on `19/20` tasks, `-59.8%` prefill tokens). Full Freehand (`B`) beat `A` on `16/20` tasks (`median 2.62 s` vs `4.04 s`; `-26.5%` total across the other 19 tasks) but hit one 12-turn retry outlier on `tdd_03_expr_eval` (`56.08 s`), making aggregate `B` `+22.8%` slower than `A`.
  - Crucially, `Qwen4-35B-A3B` executed **`0` transcript edits across all 80 Freehand episodes (`B, D, E, F`)**; the efficiency gains came from filtering files/logs via Bash on disk rather than editing `transcript.json`.
- **H2 (*Cache-aware context reconstruction reduces the computational cost of model-directed memory editing*): SUPPORTED IN MICROBENCHMARKS ON LATE EDITS (SLOW PREFILL); NEGATIVE END-TO-END WHEN EDITS DO NOT OCCUR.**
  - In controlled 40-layer edits (`04_context_native_35b.json`), `CheckpointAware` achieved bit-exact invariance (`0.00e0`) and **`8.16×–10.50×` net speedup** on late backward edits even after billing all `5–7` saves (`237–275 ms`), though pure appends paid a **`2.89×`** overhead penalty (`0.35×`) and fast `llama.cpp` prefill (`~88 ms` at 630 tok) was net slower (`0.22×–0.25×`).
  - End-to-end (`D` vs `E`), because `0` edits occurred, `CheckpointAware` paid `5.67 s` (`182` unused saves) + a post-hoc-diagnosed exact-match branch-ordering bug in `native/mod.rs:1504–1533` (`+0.34 s` restores, `+23%` redundant prefill on pure appends) and suffered 2 failed/timed-out tasks (`fix_04` `160.70 s`, `sci_03` `180.81 s` TO), degrading `infer/success` from `20.64 s` (`D`) to `37.02 s` (`E`).
- **H3 (*Giving the model accurate local computational feedback changes its memory-management behavior beneficially*): NEGATIVE ON THIS 20-TASK 16K SUITE.**
  - Exposing `ComputeAware` telemetry (`F`) induced **`0` context edits**, solved `19/20` (`21.94 s/success`, `1` wall timeout on `fix_02_lru_cache`), and was slower than `D` on `14/20` tasks (`+3.3%` on `19` mutually solved tasks, `+49.4%` prefill tokens) and slower than `E` on `12/20` (`+7.6%` on `17` mutually solved tasks). Within a `16,384`-token window (peak active context `≤ 5,633` tokens), Qwen4-35B-A3B did not alter its memory strategy in response to local compute feedback.
- **Engine contribution (`A` vs `C`):** `native-cuda` (`34.38 s/success`, `0.00 s` IPC) was **`7.25×`** slower than `llama-ref` (`4.74 s/success`, `0.42 s` IPC) due to unbatched MoE/GEMV prefill (`~200` vs `~8,000 tok/s`) and decode (`24–54` vs `155–169 tok/s`), while using `1.2–4.4 GB` less VRAM.

### E. Footprint Taxonomy, Distribution Profiles & Default Verification (`results/dist_profiles/`, `results/dist_default/`)

`qwen4-cli` defaults to the practical winner from Section D (`--backend llama-ref`, `--harness freehand-no-edit`, `--cache-policy ordinary-prefix`, `--meter basic`), keeping `--backend native-cuda` explicitly selectable as an experimental backend and leaving `qwen4-tui`, Bash execution, the JSONL worker, and session management unchanged. `qwen4-rt doctor --json` inspects `ldd` resolution for both `qwen4-rt` and `llama-ref-worker`, classifies bundled vs host libraries, detects the active profile (`lite` / `standalone` / `dev`), and reports missing or ABI-incompatible libraries explicitly.

#### 1. Footprint Breakdown (Strictly Separated by Category)

| Category | What Is Measured | Measured Footprint |
|---|---|---|
| **Application footprint** | Stripped executables only (`qwen4-rt` `4.73 MiB` + `llama-ref-worker` `0.23 MiB`); `9` root workspace deps, `11` unique direct crate deps, `111` external crates in `Cargo.lock` | **`4.96 MiB`** (`5,200,376 B`) |
| **Distribution footprint — `lite` (default)** | Application executables (`4.96 MiB`) + 5 stripped `llama.cpp`/`ggml` libs (`85.53 MiB`); resolves compatible CUDA 13.x runtime from host (`/usr/local/cuda/lib64` / `ld.so.cache`) | **`90.49 MiB`** stripped (`7` files; **`59.35 MiB`** `.tar.gz`) |
| **Distribution footprint — `standalone`** | Everything in `lite` (`90.49 MiB`) + 3 bundled NVIDIA CUDA 13.3 runtime libs (`libcudart` `0.75` + `libcublas` `52.79` + `libcublasLt` `492.67 MiB`, fatbins unmodified) | **`636.69 MiB`** stripped (`10` files; **`450.77 MiB`** `.tar.gz`) |
| **Model storage (on disk)** | Pinned 3-shard `Qwen4-35B-A3B-Q4_K_M` GGUF (`882` tensors; stored separately from distribution). Reference full BF16 checkpoint is `~111 GB` | **`32.90 GB`** (`30.64 GiB`) |
| **Runtime memory consumption** | Active GPU VRAM & host RAM while executing `Qwen4-35B-A3B-Q4_K_M` at `16K–32K` context (includes `66.16 MB` fixed recurrent state; optional `2048 MiB` checkpoint budget only under `checkpoint-aware`) | **`llama-ref`:** `27.38–27.90 GB` VRAM, `1.70–1.71 GB` host RSS<br>**`native-cuda` (exp.):** `23.43–24.02 GB` VRAM, `21.29 GB` host RSS (mmap page cache) |

#### 2. Matched-Checkpoint Verification: `lite` vs `standalone` (`results/dist_profiles/profile_equivalence.json`)
Benchmarked sequentially on an idle RTX 5090 against the identical `Qwen4-35B-A3B-Q4_K_M` checkpoint (`ctx=16384`, `gen=64`, `LD_LIBRARY_PATH` unset):
- **Numerical equivalence:** Raw FP32 logits across all `248,320` vocabulary entries on 2 prompts matched **bit-for-bit** (`max_abs_diff = 0.0`, `RMSE = 0.0`, `KL = 0.0`, `top1 = 2/2`, `top10 = 10/10`). Deterministic greedy generation (`temp=0.0`, `seed=42`) matched **`3/3` exact outputs** (`3`, `22`, and `60` tokens), and experimental `--backend native-cuda` smoke checks matched `"4"` on both profiles.
- **Throughput equivalence (default `llama-ref`, warm load `2.26 s` `lite` vs `2.43 s` `standalone`):**

| Prompt Len | `lite` Prefill (tok/s) | `standalone` Prefill (tok/s) | `lite` Decode (tok/s) | `standalone` Decode (tok/s) | `lite` / `standalone` p50 ITL (ms) | VRAM (GB) | Host RSS (GB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 586.2 | 685.5 | 171.3 | 174.0 | 5.38 / 5.23 | 27.40 / 27.40 | 1.70 / 1.70 |
| 512 | 7,662.8 | 7,815.2 | 172.9 | 173.2 | 5.33 / 5.29 | 27.40 / 27.41 | 1.70 / 1.70 |
| 2,048 | 8,455.3 | 8,606.3 | 165.5 | 170.4 | 5.57 / 5.37 | 27.38 / 27.41 | 1.70 / 1.70 |
| 8,192 | 8,827.5 | 8,946.1 | 167.3 | 169.8 | 5.45 / 5.43 | 27.38 / 27.41 | 1.70 / 1.70 |

#### 3. Default-Execution Verification (`results/dist_default/04_default_agent_20tasks.json`)
Running packaged `qwen4-rt agent` across all 20 `bwrap`-isolated tasks with `--backend`, `--cache-policy`, `--harness`, and `--meter` **omitted** confirmed runtime config `["llama.cpp-ref", "freehand-no-edit", "ordinary-prefix", "basic"]` and reproduced `B_noedit`:
- **Solved:** `20/20` (`100%`, `0` failed, `0` timeouts; archived `B_noedit`: `20/20`).
- **Inference compute:** `75.23 s` total / **`3.76 s/success`** (`0.00 s` checkpoint save/restore, `0.32 s` IPC; `9,014` generated tokens, `17,539` prefill tokens) vs archived `B_noedit` `63.74 s` / `3.19 s/success` (`0.28 s` IPC; `8,653` generated tokens, `18,021` prefill tokens) and Conventional `A` `94.85 s` / `4.74 s/success` (`-20.7%` vs `A`).
- **Smoke checks (`results/dist_default/01`–`03`, `05`):** Verified co-located `llama-ref-worker` discovery (`doctor`), default `llama.cpp-ref` inference (`"4"`), experimental `--backend native-cuda` inference (`"4"`), and interactive default TUI launch.
