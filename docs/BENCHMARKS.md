# Benchmarks & Empirical Results (`rt` v0.1.0)

All measurements were collected sequentially on a dedicated NVIDIA RTX 5090 (32 GB GDDR7,
Blackwell `sm_120`), AMD Ryzen 7 9800X3D, 64 GB DDR5 RAM, Ubuntu 26.04 (WSL2), CUDA 13.3,
and pinned `llama.cpp` commit `e86f02bcd58974baba75cc1f404486c0c7c7a111`. Every number below
is reproduced from machine-readable JSON/JSONL artifacts archived under `results/v0.1.0/`.

---

## 1. Four-Way Footprint Accounting (Linux x86_64, CUDA 13.3)

| Artifact Layer | `rt lite` (Default) | `rt standalone` | Notes |
|---|---:|---:|---|
| POSIX preflight launcher (`rt` + `qwen4-rt` symlink) | `2,196 B` (2.1 KiB) | `2,196 B` (2.1 KiB) | Dependency-free `sh` preflight |
| Stripped `bin/rt-bin` | `5,182,624 B` (4.943 MiB) | `5,182,624 B` (4.943 MiB) | Rust CLI + TUI + `bwrap` + experimental `native-cuda` |
| Stripped `bin/llama-ref-worker` | `346,488 B` (0.330 MiB) | `346,488 B` (0.330 MiB) | Persistent stdio JSONL worker (`libllama-common`) |
| **Combined Stripped App Executables** | **`5,529,112 B` (5.273 MiB)** | **`5,529,112 B` (5.273 MiB)** | **Strictly `< 10,000,000 B` cap** |
| `llama.cpp` / `ggml` shared libraries (6 `.so` files) | `95,715,352 B` (91.281 MiB) | `95,715,352 B` (91.281 MiB) | Includes `libllama-common.so.1` & `libggml-cuda.so.1` |
| Bundled NVIDIA CUDA 13.3 runtime (3 `.so` files) | `0 B` (host CUDA) | `572,734,360 B` (546.202 MiB) | Unmodified redistributable runtime libs |
| **Complete Unpacked Distribution** | **`96.56 MiB`** | **`642.76 MiB`** | Excludes external GGUF model weights |
| **Compressed Release `.tar.gz`** | **`61.73 MiB`** | **`453.14 MiB`** | Includes `LICENSE` & `THIRD_PARTY_NOTICES` |

![Four-way footprint breakdown](../assets/charts/dark/01_footprint_breakdown.png)

---

## 2. Category 1 — Raw Inference Throughput, Overhead & Memory (6 Model Families)

Measured across `5` GPU-synchronized repetitions per prompt length (`128, 512, 2048, 8192`)
generating `64` greedy tokens after an excluded 16-token warmup (`results/v0.1.0/bench_*.json`).

| Model (Q4_K_M) | Arch | Direct `llama-bench` Decode | `rt lite` Decode (`128` ctx) | Decode Delta vs `llama-bench` | `rt` ITL p50 / p95 | `rt` Prefill (`2048` ctx) | TTFT `128` / `8192` | Stdio IPC Overhead (64 tok) | Peak VRAM / RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Phi-4-mini-instruct** (3.8B) | `phi3` | 406.8 tok/s | **379.7 tok/s** | +6.68% | 2.48 / 3.21 ms | 25,193 tok/s | 12.3 / 376.1 ms | 3.35 ms (**1.58%**) | 8.29 / 1.13 GB |
| **Gemma-3-4B-IT** (4B) | `gemma3` | 320.9 tok/s | **299.6 tok/s** | +6.63% | 3.20 / 3.94 ms | 23,549 tok/s | 14.9 / 373.3 ms | 3.61 ms (**1.40%**) | 8.62 / 1.17 GB |
| **DeepSeek-R1-Distill-Qwen-7B** | `qwen2` | 261.5 tok/s | **257.4 tok/s** | +1.55% | 3.70 / 4.79 ms | 15,458 tok/s | 17.7 / 575.1 ms | 2.57 ms (**0.87%**) | 9.37 / 0.92 GB |
| **Meta-Llama-3.1-8B-Instruct** | `llama` | 251.2 tok/s | **242.9 tok/s** | +3.30% | 3.94 / 4.96 ms | 13,927 tok/s | 17.8 / 649.1 ms | 3.30 ms (**1.04%**) | 10.29 / 0.91 GB |
| **Mistral-7B-Instruct-v0.3** | `llama` | 229.2 tok/s | **215.4 tok/s** | +6.03% | 4.38 / 6.16 ms | 14,031 tok/s | 21.7 / 653.2 ms | 3.63 ms (**1.01%**) | 10.16 / 0.63 GB |
| **Qwen4-35B-A3B** (35B MoE) | `qwen4exp` | 167.9 tok/s* | **179.5 tok/s** | -6.93%* | 5.33 / 6.21 ms | 9,063 tok/s | 41.6 / 889.0 ms | 2.69 ms (**0.63%**) | 25.60 / 1.63 GB |

*\*On `Qwen4-35B-A3B`, `llama-bench` evaluates uniform random token IDs across the 248K vocabulary, causing host OS page-cache misses on Qwen4's 20 GB host-mmap'd Per-Layer Embedding (PLE) table (`5,315 tok/s` prefill / `167.9 tok/s` decode vs `rt`'s `9,063 tok/s` / `179.5 tok/s` on prose). Across all 6 models, measured stdio JSONL IPC overhead is **2.57–3.63 ms per 64-token turn (0.63%–1.58% of wall time)**, well under the 5% target.*

![Decode throughput and IPC overhead](../assets/charts/dark/02_overhead_vs_llamacpp.png)
![TTFT and ITL scaling](../assets/charts/dark/09_latency_itl_distribution.png)
![Runtime VRAM and RSS profile](../assets/charts/dark/10_runtime_memory_profile.png)

---

## 3. Cross-Model Compatibility Matrix (Identical Unchanged Binaries)

All 6 distinct model families were executed sequentially through the exact same stripped
executables (`bin/rt-bin` sha256=`891ca515adaffe22...`, `bin/llama-ref-worker`
sha256=`dd2bc5e97b8d7282...`, verified identical before and after; `results/v0.1.0/cross_model_matrix.json`).

| Model | GGUF Arch | GGUF Size | Inspect & Template | `rt run` (Exact `7*8=56`) | Anti-Injection | Persistent Multi-Req JSONL | Tools Advertised | Agent Bash Smoke |
|---|---|---:|---|---|---|---|---|---|
| **Qwen4-35B-A3B** | `qwen4exp` | 32.90 GB | PASS | PASS (`56`) | PASS | PASS | **Yes** (`think=yes`) | **PASS** (1 tool call) |
| **Meta-Llama-3.1-8B-Instruct** | `llama` | 4.92 GB | PASS | PASS (`56`) | PASS | PASS | **Yes** (`think=no`) | FAIL (4 calls, wrong file) |
| **Mistral-7B-Instruct-v0.3** | `llama` | 4.37 GB | PASS | PASS (`56`) | PASS | PASS | No | N/A (no tools) |
| **Gemma-3-4B-IT** | `gemma3` | 2.49 GB | PASS | PASS (`56`) | PASS | PASS | No | N/A (no tools) |
| **Phi-4-mini-instruct** | `phi3` | 2.49 GB | PASS | FAIL (`7`, greedy prompt quirk) | PASS | PASS | No | N/A (no tools) |
| **DeepSeek-R1-Distill-Qwen-7B** | `qwen2` | 4.68 GB | PASS | FAIL (hit 24-tok limit in `<think>`) | PASS | PASS | No (`think=yes`) | N/A (no tools) |

![Cross-model compatibility matrix](../assets/charts/dark/03_cross_model_capability_matrix.png)

---

## 4. Category 2 — Controlled Harness Ablation & Capability Threshold

Every model was evaluated across **3 independent trials × 20 deterministic coding/debugging tasks (`60` attempts per condition)** with `bwrap` isolation, `temperature = 0.2`, seeds `42–44`, and all failed/timed-out attempts billed into `infer_s_per_success` (`results/v0.1.0/capability_threshold_summary.json`).

### 4.1 Qwen4-35B-A3B Full 4-Condition Ablation (240 Runs)

| Condition | Harness & Meter | Pass Rate (60 Runs) | Median Infer / Task | Total Infer | Total Wall | Infer / Success | Wall / Success |
|---|---|---:|---:|---:|---:|---:|---:|
| **`A` (Conventional)** | 4 dedicated tools + workflow + auto-compact | **57/60 (95.0%)** | 3.69 s | 257.94 s | 430.13 s | **4.525 s** | 7.546 s |
| **`B_noedit` (Minimal Default)** | Single `bash` tool, basic meter | **59/60 (98.3%)** | **3.20 s** (-13.3%) | 307.00 s* | 594.77 s | 5.203 s* | 10.081 s |
| **`B` (Full Freehand)** | Single `bash` + editable `transcript.json` | **60/60 (100.0%)** | — | 279.05 s | 449.95 s | 4.651 s | 7.499 s |
| **`B_compute` (Compute-Aware)** | Full Freehand + compute-aware meter | **60/60 (100.0%)** | — | 273.46 s | 444.83 s | **4.558 s** | **7.414 s** |

*\*`B_noedit`'s unclipped mean reflects a single 56.0 s multi-turn recovery episode on `fix_04_multi_module_trace` (Trial 3, passed). Across all 180 minimal-Bash runs (`B_noedit` + `B` + `B_compute`), Qwen4 achieved **179/180 (99.4%)** vs Conventional `A`'s **57/60 (95.0%)** (which failed `nav_03_large_tree_symbol` 3/3 times).*

![Qwen4 controlled harness ablation](../assets/charts/dark/04_harness_comparison_qwen4.png)

### 4.2 Cross-Model Capability Threshold (`A` vs `B_noedit`, 720 Total Runs)

| Model Tier | Conventional `A` (Pass / 60) | Conventional `A` Infer/Succ | Minimal `B_noedit` (Pass / 60) | Minimal `B_noedit` Infer/Succ | Observed Behavior |
|---|---:|---:|---:|---:|---|
| **Phi-4-mini-instruct** (3.8B) | 0/60 (0.0%) | N/A | 0/60 (0.0%) | N/A | `supports_tools=false`; prints code blocks |
| **Gemma-3-4B-IT** (4B) | 0/60 (0.0%) | N/A | 0/60 (0.0%) | N/A | `supports_tools=false`; prints markdown commands |
| **DeepSeek-R1-Distill-Qwen-7B** | 0/60 (0.0%) | N/A | 0/60 (0.0%) | N/A | `supports_tools=false`; long `<think>` prose |
| **Mistral-7B-Instruct-v0.3** | 0/60 (0.0%) | N/A | 0/60 (0.0%) | N/A | `supports_tools=false` under GGUF template |
| **Meta-Llama-3.1-8B-Instruct** | **3/60 (5.0%)** | 344.94 s | 0/60 (0.0%) | N/A | `write_file` solves `tdd_02` 3/3; Bash quoting fails |
| **Qwen4-35B-A3B** (35B MoE) | 57/60 (95.0%) | 4.525 s | **59/60 (98.3%)** | 5.203 s | Minimal Bash beats Conventional (+3.3 pp, -13.3% median) |

![Capability threshold across model tiers](../assets/charts/dark/05_capability_threshold.png)

---

## 5. Category 3 — External Competitor Evaluation

See [`docs/COMPETITORS.md`](COMPETITORS.md) for the full commit-pinned audit and `Meta-Llama-3.1-8B-Instruct`
head-to-head comparison (`rt` 0/20 in `58.6 s` vs `gary149/llama-agent` 0/20 in `219.5 s` vs `AntigmaLabs/ante`
v0.4.2 3/20 in `402.0 s` = `134.0 s/success`).

![Head-to-head competitor comparison](../assets/charts/dark/06_competitor_comparison.png)

---

## 6. Category 4 — Bounded Cache-Aware Context Management & Long-Horizon Memory Pressure

### 6.1 Post-Fix 9-Case Hybrid Context-Edit Reconstruction (40-Layer Qwen4-35B-A3B)

After fixing the exact-match branch-ordering defect in both `NativeCudaEngine` and `llama-ref-worker`:
- **`native-cuda` (`results/v0.1.0/context_postfix_native_cuda.json`):** Exact **`0.00e0` max abs logit diff** (`0.0` RMSE/KL, `5/5` top-5) across all 9/9 cases; `edit_across_checkpoint_boundary` achieved **`120.1 ms`** edit-only (**26.6×**) and **`302.8 ms`** including all 7 checkpoint saves (**10.6× net speedup** vs `3,195.3 ms` `OrdinaryPrefix`).
- **`llama-ref` (`results/v0.1.0/context_postfix_llamaref.json`):** `append_new_message` executes with `0.0 ms` restore (zero spurious rollback); however, because `llama-ref` prefills at `~8,900 tok/s` (`~90 ms` at 630 tokens) while saving 5 full hybrid state snapshots takes `171–278 ms`, `CheckpointAware` is net slower than fresh prefill at short contexts, and upstream `llama.cpp`'s `llama_state_seq_set_data` introduces `4.1–6.4` max abs logit drift on `qwen4exp`.

![Post-fix context reconstruction](../assets/charts/dark/07_context_reconstruction.png)

### 6.2 Held-Out Long-Horizon Memory-Pressure Suite (`-c 6144`, 3 Trials × 6 Tasks = 72 Runs)

Evaluated on `Qwen4-35B-A3B` under a tight `6,144`-token context ceiling where naive file reads
exhaust context (`results/v0.1.0/long_horizon_qwen4.json`):

| Condition | Pass Rate (18 Runs) | `context_full` Events | Context Edits | Ckpt Save + Restore | Total Infer | Infer / Success |
|---|---:|---:|---:|---:|---:|---:|
| **`A_conventional`** (auto-compact @ 75%) | 15/18 (83.3%) | 2 | 3 (auto) | 0.0 s | 150.26 s | 10.017 s |
| **`B_noedit`** (minimal Bash, basic meter) | 15/18 (83.3%) | 0 | 0 | 0.0 s | 187.11 s | 12.474 s |
| **`C_freehand_ordinary`** (compute-aware + `OrdinaryPrefix`) | **18/18 (100.0%)** | 2* | 0 | 0.0 s | 161.35 s | **8.964 s** (-10.5%) |
| **`E_freehand_ckpt`** (compute-aware + `CheckpointAware`) | 16/18 (88.9%) | 0 | 0 | **15.91 + 0.90 s** | 154.30 s | 9.644 s |

*\*In two `C_freehand_ordinary` runs, the model wrote the verified output file before hitting the 6K ceiling on its final summary turn.*

![Long-horizon memory pressure evaluation](../assets/charts/dark/08_long_horizon_pressure.png)
