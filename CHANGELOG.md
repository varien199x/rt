# Changelog

All notable changes to `rt` are documented in this file.

## [0.1.0] — 2026-12-05

### Added
- **Model-agnostic local runtime (`rt`):** Generalized the runtime beyond `Qwen4-35B-A3B` to load and run any GGUF architecture supported by pinned `llama.cpp` (`e86f02bc`), delegating tokenization, Jinja chat templates, stop tokens, capability discovery, and upstream tool-call parsing to `libllama-common.so.1`.
- **Clean CLI workflow:** Added `rt pull <hf-repo> --quant <Q>` (resumable curl download, disk-space precheck, LFS SHA-256 verification, split-shard support, optional `HF_TOKEN`), `rt models`, `rt inspect <model>`, `rt run <model>`, `rt chat <model>`, `rt agent <model>`, `rt worker <model> --jsonl`, `rt bench <model> --reps N`, and `rt doctor`. Retained `qwen4-rt -> rt` compatibility symlink.
- **In-TUI model discovery & live switching (`F5` Models tab):** Switch between local GGUF models directly inside the Ratatui terminal interface without restarting or recompiling.
- **Two distribution profiles (`scripts/package_dist.py`):**
  - `lite` (default): `5.27 MiB` stripped application executables (`bin/rt-bin` + `bin/llama-ref-worker`) + `91.28 MiB` `llama.cpp`/`ggml` libraries (`96.56 MiB` unpacked, `61.73 MiB` `.tar.gz`), resolving host CUDA 13.x runtime libraries with a zero-dependency POSIX `sh` preflight check.
  - `standalone`: `lite` + bundled NVIDIA CUDA 13.3 runtime libraries (`642.76 MiB` unpacked, `453.13 MiB` `.tar.gz`).
- **Four-category reproducible evaluation suite & visual kit:** Added raw overhead (`scripts/bench_raw_overhead.py`), 6-family cross-model verification (`evals/cross_model_matrix.py`), replicated controlled harness & capability-threshold benchmarks (`evals/agent_suite.py`), external competitor benchmarks (`evals/competitor_eval.py`), held-out `-c 6144` long-horizon memory-pressure benchmarks (`evals/long_horizon_pressure.py`), deterministic chart generation (`scripts/generate_charts.py`), and PTY terminal demo capture (`scripts/record_demo.py`).

### Fixed
- **Hybrid checkpoint exact-match branch ordering:** Fixed `reconcile_and_prefill` in `NativeCudaEngine` (`crates/qwen4-core/src/native/mod.rs`) and `reconcile_state` in `tools/llama_ref_worker.cpp` so exact-match prompts execute in `0.0 ms` without spurious checkpoint rollback and re-prefill.
- **Instant non-blocking generation cancellation:** Added `poll(STDIN_FILENO, 0)` in `tools/llama_ref_worker.cpp` to abort in-flight decode loops cleanly on JSONL cancel requests.
- **WSL2 GPU diagnostics:** Added `/usr/lib/wsl/lib/nvidia-smi` fallback in `rt doctor` for clean-environment GPU memory detection.
- **Evaluation validator hang protection:** Added explicit subprocess timeouts to all deterministic test validators in `evals/agent_suite.py` and `evals/long_horizon_pressure.py`.

### Preserved
- **Experimental Rust-native CUDA backend (`--backend native-cuda`):** Retained intact for `Qwen4-35B-A3B` hybrid recurrent/attention research and exact `0.00e0` checkpoint invariance experiments.
- **Historical research artifacts:** Preserved commits `30affc8..e17a60e` and `results/{35b_final,dist_default,dist_profiles}/` unmodified.
