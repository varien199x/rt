# `rt` v0.1.0 — Technical Thread

**1/7** Most local AI agents wrap `llama.cpp` inside a localhost HTTP server, a dozen custom filesystem tools, and an 8,000-token system prompt. We wanted to measure—not guess—how much of that infrastructure actually helps local open-weight models across capability tiers.

**2/7** We built `rt` v0.1.0: a Rust CLI + Ratatui TUI (`F5` live model switching) + single `bwrap`-sandboxed Bash tool talking over stdio JSONL to a persistent `llama.cpp` worker (`libllama-common.so.1`).
Honest 4-way footprint (Linux x86_64 CUDA):
- Stripped executables (`rt-bin` + worker): **5.27 MiB** (<10 MB cap)
- Complete `lite` (host CUDA): **96.56 MiB** unpacked / **61.73 MiB** `.tar.gz`
- Complete `standalone` (bundled CUDA 13.3): **642.76 MiB** unpacked / **453.14 MiB** `.tar.gz`
- GGUF weights: external
[Attach: `graphics/dark/01_footprint_breakdown.png`]

**3/7** Zero per-model Rust parsers, zero HTTP server: we ran 6 distinct model families (`Qwen4-35B-A3B`, `Llama-3.1-8B`, `Mistral-7B-v0.3`, `DeepSeek-R1-Qwen-7B`, `Gemma-3-4B`, `Phi-4-mini`) through the exact same unchanged binaries (SHA-256 verified before/after). Stdio JSONL IPC overhead measured **2.57–3.63 ms** per 64-token turn (**0.63%–1.58%** of wall time).
[Attach: `graphics/dark/02_overhead_vs_llamacpp.png`]

**4/7** The Capability Threshold (720 replicated `bwrap` runs, failed attempts billed):
- 3.8B–7B non-tool models (`Phi-4-mini`, `Gemma-3-4B`, `Mistral-7B`, `DeepSeek-R1-7B`): `0/60` on both harnesses.
- `Llama-3.1-8B`: dedicated `write_file` tools helped slightly (`3/60` in Conventional `A`, `3/20 = 15%` in `Ante v0.4.2` with an 8,441-token prompt) vs `0/20` for `rt` and `llama-agent`—at 6.9× more wall time (`402s` vs `58.6s`), still failing 85%.
- `Qwen4-35B-A3B`: direction flips. Minimal Bash hit **179/180 (99.4%)** vs Conventional 4-tool's **57/60 (95.0%)**, with 13.3% lower median latency (`3.20s` vs `3.69s`).
[Attach: `graphics/dark/05_capability_threshold.png`]

**5/7** Head-to-head on `Llama-3.1-8B` (matched GGUF, workspaces, validators):
- `rt` v0.1.0: `0/20`, `58.6 s` wall
- `gary149/llama-agent` (`6f0c4429`, 2.62 MiB C++ exe / 85.6 MiB host CUDA): `0/20`, `219.5 s` wall (1 timeout)
- `AntigmaLabs/ante` v0.4.2 (37.5 MiB unpacked exe + 520.8 MiB offline CUDA engine): `3/20` (15%), `402.0 s` wall (`134 s/succ`, 1 timeout)
Neither competitor's bundled `llama.cpp` could load `Qwen4-35B-A3B` yet (`N/A`).
[Attach: `graphics/dark/06_competitor_comparison.png`]

**6/7** Under genuine memory pressure (`-c 6144`, 6 held-out multi-phase tasks × 3 trials = 72 runs):
- `C_freehand_ordinary` (compute-aware visibility + `OrdinaryPrefix`): **18/18 (100%)** at **8.96 s/success**
- `A_conventional` (auto-compact @ 75%): **15/18 (83.3%)** at **10.02 s/success** (2 `context_full`)
- `E_freehand_ckpt` (`CheckpointAware`): **16/18 (88.9%)** at **9.64 s/success** — paid **15.91 s** in unused checkpoint saves when `0` edits occurred!
Showing context pressure made the model write tighter shell filters without rewriting history.
[Attach: `graphics/dark/08_long_horizon_pressure.png`]

**7/7** Exact hybrid recurrent+KV checkpointing *is* bit-exact (`0.00e0` logit diff, `10.6×` save-inclusive speedup on our experimental `--backend native-cuda`), but on fast `llama.cpp` prefill (`~8.9k tok/s`) saving snapshots costs more than re-prefilling short contexts—so `OrdinaryPrefix` stays the default and checkpointing stays opt-in.

All release binaries, 10 dark/light charts, full writeup, and raw JSONL traces are MIT-licensed:
- GitHub: https://github.com/outerheaven199X/rt
- Benchmark dataset (Hugging Face): https://huggingface.co/datasets/nikkikaelar/minimal-local-agent-benchmarks
