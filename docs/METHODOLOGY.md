# Evaluation Methodology & Reproducibility Protocol

This document defines the measurement protocol used across all four benchmark categories
reported for `rt` v0.1.0. Every published chart and table is generated deterministically from
machine-readable JSON/JSONL outputs archived under `results/v0.1.0/` and the Hugging Face
benchmark dataset.

---

## 1. Hardware & Software Environment

All GPU benchmarks and agent evaluations execute sequentially on a single dedicated host:

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 (32 GB GDDR7, Blackwell `sm_120`) |
| CPU | AMD Ryzen 7 9800X3D (8-core / 16-thread) |
| System RAM | 64 GB DDR5 |
| OS / Runtime | Ubuntu 26.04 (WSL2 on Windows 11 25H2) |
| CUDA Toolkit | CUDA 13.3 (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`) |
| Pinned `llama.cpp` | `ggml-org/llama.cpp` commit `e86f02bcd58974baba75cc1f404486c0c7c7a111` (PR #33626) |
| Sandbox | Linux `bubblewrap` (`bwrap`) with `--ro-bind / /`, `--unshare-net`, `--unshare-pid`, `--die-with-parent` |

No concurrent GPU workloads or heavy CPU compilation jobs run during timed benchmarks.

---

## 2. Binary Invariance & Footprint Accounting

### 2.1 Unchanged Binary Verification
For all cross-model validation and benchmark runs, cryptographic SHA-256 digests of
`bin/rt-bin` and `bin/llama-ref-worker` are recorded **before** and **after** executing across
all 6 distinct model families to prove zero recompilation, zero per-model builds, and zero
architecture-specific binary variants.

### 2.2 Four-Way Footprint Separation
Every size claim separates four distinct quantities (never conflated):
1. **Application executables (stripped):** `bin/rt-bin` + `bin/llama-ref-worker` (+ 2.2 KiB POSIX launcher `rt`). Must remain strictly `< 10,000,000` bytes.
2. **Inference runtime libraries (`lite` distribution):** Application executables + stripped `libllama.so.1`, `libllama-common.so.1`, `libggml.so.1`, `libggml-base.so.1`, `libggml-cpu.so.1`, `libggml-cuda.so.1` (resolving host CUDA 13.x runtime).
3. **Self-contained distribution (`standalone`):** `lite` + unmodified NVIDIA CUDA 13.3 redistributable runtime libraries (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`). Compressed `.tar.gz` sizes are reported separately from unpacked sizes.
4. **External model storage & runtime memory:** GGUF checkpoint size on disk, peak GPU VRAM (`nvidia-smi`), and combined process RSS (`/proc/self/statm`).

---

## 3. Category 1 — Raw Inference & Application Overhead

- **Baselines:** Direct pinned `llama.cpp` (`llama-bench`), `rt` `lite`, `rt` `standalone`, and experimental `native-cuda` (Qwen4-35B-A3B only).
- **Protocol:** Separate cold model load measurement + explicit 16-token warmup pass (excluded from steady-state) followed by `>= 5` measured repetitions per prompt length (`128, 512, 2048, 8192`, plus `32768` where supported) generating `64` greedy tokens.
- **Synchronization:** Explicit `llama_synchronize()` / `cudaDeviceSynchronize()` boundaries around prefill, restore, and each decode step.
- **IPC Isolation:** Stdio JSONL serialization + pipe round-trip overhead is measured directly and reported separately (`ipc_overhead_ms`) from GPU compute (`prefill_ms + decode_ms + restore_ms`).
- **Reporting:** Median, min, max, and IQR across repetitions; ITL p50, p95, and p99; peak VRAM and RSS.
- **Note on Qwen4-35B-A3B PLE:** `llama-bench` generates uniform random token IDs across Qwen4's 248K vocabulary, causing random host page-cache misses on Qwen4's 20 GB host-mmap'd Per-Layer Embedding (PLE) table. We report both direct `llama-bench` and `rt`'s measured stdio IPC overhead transparently.

---

## 4. Category 2 — Controlled Harness Evaluation & Capability Threshold

### 4.1 Task Suite
The primary agent suite (`evals/agent_suite.py`) contains **20 deterministic tasks** across
8 categories: repository navigation (3), code repair (4), test-driven implementation (3),
data processing (3), scientific computation (2), document extraction (2), heavy-output log
analysis (2), and long-running shell jobs (1). Every task runs in an isolated temporary copy
of its workspace and is scored by an external deterministic validator invisible to the agent.

### 4.2 Experimental Conditions
All compared conditions share identical model weights, quantization, context window,
sampling parameters (`temperature = 0.2`, seeds `42, 43, 44`), turn cap (`16`), task wall
budget (`120 s`), and `bwrap` isolation:
- **`A` (Conventional):** 4 dedicated tools (`read_file`, `write_file`, `search_files`, `run_command` with 30s timeout), structured multi-step workflow prompt, automatic threshold compaction at 75% context.
- **`B_noedit` (Minimal Default):** Single `bash` tool, concise descriptive prompt (~140 words), basic telemetry meter, no transcript editing.
- **`B` (Full Freehand):** Single `bash` tool + model-editable `transcript.json` with transactional validation and rollback.
- **`B_compute` (Compute-Aware):** Full Freehand + compute-aware telemetry footer exposing token reuse, replay cost, and remaining budget.

### 4.3 Primary Research Metric & Failure Accounting
Each task is repeated **3 independent times** per condition (`60` attempts per 20-task sweep).
All failed and timed-out attempts are retained and billed into total expenditure:

$$\text{infer\_s\_per\_success} = \frac{\sum_{\text{all attempts (pass + fail + timeout)}} t_{\text{infer}}}{N_{\text{success}}}$$

If an attempt times out before returning final JSON, its accumulated inference time is recovered
from persisted session `metrics.jsonl` plus unlogged in-flight wall time (`wall_ms - load_ms - logged_infer - logged_shell - logged_ipc`).

### 4.4 Research Hypotheses (H1–H4)
- **H1 (Minimal Harness Efficiency):** On tool-capable models, does `B_noedit` reduce `infer_s_per_success` relative to `A` without reducing completion rate?
- **H2 (Capability Threshold):** How does the `B_noedit` vs `A` gap vary across capability tiers (3.8B → 4B → 7B → 8B → 35B-A3B), and where do weaker models fail under minimal vs structured scaffolding?
- **H3 (Runtime Overhead):** Does `rt` add `< 5%` median inference overhead relative to direct `llama.cpp`?
- **H4 (Context Editing & Checkpointing):** Under genuine memory pressure (`-c 6144` held-out long-horizon tasks), does model-directed transcript editing or bounded state checkpointing improve net compute-per-success once all save, retention, eviction, and restore costs are included?

---

## 5. Category 3 — External Competitive Evaluation

External systems are pinned to exact commits/releases, built or installed cleanly from their
official sources, inspected for actual architecture/licensing before benchmarking, and tested
on identical local GGUF checkpoints, workspaces, and validators:
- `gary149/llama-agent` (commit `6f0c4429`, MIT — built with CUDA 13.3 `sm_120a`)
- `AntigmaLabs/ante` (`v0.4.2`, commit `7d96ff0e`, Apache-2.0 SDK / Preview Binary Terms, offline `llama.cpp b12607` CUDA)
- `jiawei686/tiny-llm-gateway` (commit `eaebb7ca`, MIT — HTTP inference gateway only; non-agent)
- `mozilla-ai/llamafile` (architectural reference for single-file distribution)

Model incompatibilities (e.g., older `llama.cpp` forks unable to load `qwen4exp`) and missing
capabilities (e.g., gateway-only systems with no agent loop) are reported explicitly as `N/A`
rather than extrapolated.

---

## 6. Category 4 — Bounded Cache-Aware Context Management

1. **Deterministic 9-Case Microbenchmark (`rt eval --suite context`):** Compares `FreshPrefill` (oracle), `OrdinaryPrefix`, and `CheckpointAware` across 9 edit patterns (append, truncation, log summarization, early-message edit, reorder, revision restore, QSA 4-token block boundary, checkpoint-boundary edit, and non-prefix token shift). Reports both edit-only latency and total latency **including all checkpoint save costs**, plus exact logit fidelity (`max_abs_diff`, `RMSE`, `KL`, `top-1`, `top-5`).
2. **Held-Out Long-Horizon Memory-Pressure Suite (`evals/long_horizon_pressure.py`):** 6 multi-phase tasks (multi-service logs, 4-shard CSV audit, noisy 25-module test trace, 30-file JSON config drift, 6-file JSONL telemetry, 20-module refactor) under a tight `-c 6144` context window where naive full-file reading approaches/exceeds context capacity. Uses a neutral Freehand prompt that never prescribes transcript editing, repeated `3` times per condition (`72` runs) with all checkpoint costs billed.
