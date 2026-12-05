# `rt` v0.1.0 — Launch Copy

Every quantitative claim below maps directly to `benchmark-claims.json` and `results/v0.1.0/`.

---

## GitHub Release Summary (`v0.1.0`)

**`rt` v0.1.0 — Minimal, Model-Agnostic Local Inference & Bash Agent Runtime**

One persistent inference worker. One sandboxed Bash tool. Zero HTTP servers. Zero orchestration bloat.

- **5.27 MiB (`5,529,112 B`) stripped application executables** (`bin/rt-bin` + `bin/llama-ref-worker`, strictly `< 10 MB`), packaged as `lite` (**96.56 MiB** unpacked / **61.73 MiB** `.tar.gz`, host CUDA 13.x) and `standalone` (**642.76 MiB** unpacked / **453.14 MiB** `.tar.gz`, bundled CUDA 13.3). External GGUF weights are stored separately.
- **6 open-weight model families verified through identical unchanged binaries** (`Qwen4-35B-A3B`, `Meta-Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3`, `DeepSeek-R1-Distill-Qwen-7B`, `Gemma-3-4B-IT`, `Phi-4-mini-instruct`) with **2.57–3.63 ms** stdio JSONL IPC overhead (**0.63%–1.58%** of turn wall time).
- **Controlled harness & capability-threshold benchmarks (980+ isolated runs, RTX 5090):**
  - On `Qwen4-35B-A3B` (240 runs, `bwrap`), minimal Bash harnesses achieved **179/180 (99.4%)** (`B_noedit` 98.3%, `B` 100%, `B_compute` 100%) vs Conventional 4-tool scaffolding **57/60 (95.0%)**, with 13.3% lower median task latency (`3.20 s` vs `3.69 s`).
  - Under tight `-c 6144` memory pressure (72 runs), compute-aware Freehand + `OrdinaryPrefix` (`C_freehand_ordinary`) scored **18/18 (100.0%)** at **8.96 s/success** vs Conventional auto-compaction **15/18 (83.3%)** at **10.02 s/success**. Always-on `CheckpointAware` billed **15.91 s** in unused saves (`9.64 s/success`), validating `OrdinaryPrefix` as default.
  - Below the agentic threshold (`Meta-Llama-3.1-8B-Instruct`), dedicated multi-tool scaffolding helped slightly (`3/60` in Conventional `A`, `3/20` = 15% in `AntigmaLabs/ante v0.4.2` with an 8,441-token Turn-1 prompt) at a **6.9×** wall-time cost (`402 s` vs `rt`'s `58.6 s`), while still failing 85% of tasks.

---

## Hacker News ("Show HN")

**Title:** Show HN: `rt` – A 5.27 MiB local inference & Bash agent runtime, plus 980-run harness benchmarks

**Body:**
I built `rt` (Rust CLI/TUI + persistent C++ stdio JSONL worker over pinned `llama.cpp`, zero HTTP server, `bubblewrap`-sandboxed single Bash tool) to test a concrete question: *how much harness complexity does a local open-weight model actually need?*

The stripped application executables (`rt-bin` + `llama-ref-worker`) are **5.27 MiB** (full `lite` host-CUDA distribution is **96.56 MiB** unpacked / `61.73 MiB` `.tar.gz`; `standalone` with bundled CUDA 13.3 is **642.76 MiB** unpacked; GGUF weights external). All 6 tested model families (`Qwen4-35B-A3B`, `Llama-3.1-8B`, `Mistral-7B-v0.3`, `DeepSeek-R1-Qwen-7B`, `Gemma-3-4B`, `Phi-4-mini`) run through the exact same unchanged binaries with **0.63%–1.58%** stdio IPC overhead.

Some honest findings from 980+ sandboxed runs on an RTX 5090—including negative ones:
- **Capability threshold:** On `Llama-3.1-8B`, `Ante v0.4.2`'s 8,441-token prompt + dedicated file tools actually beat both `rt` and `llama-agent` (`3/20` vs `0/20`), at 6.9× more wall time (`402 s` vs `58.6 s`). On `Qwen4-35B-A3B`, the sign flipped: minimal Bash hit **179/180 (99.4%)** vs Conventional 4-tool's **57/60 (95.0%)**.
- **Memory pressure (`-c 6144`):** Showing live token utilization (`C_freehand_ordinary`) hit **18/18 (100%)** at `8.96 s/success` vs Conventional auto-compaction's `15/18 (83.3%)` at `10.02 s/success`—without a single transcript rewrite (`0` edits).
- **Checkpointing:** Our experimental Rust/CUDA Qwen4 backend achieves bit-exact `0.00e0` hybrid state reconstruction (`10.6×` net speedup on slow prefill), whereas on fast `llama.cpp` prefill (`~8.9k tok/s`), always-on checkpointing billed `15.91 s` in unused saves (`9.64 s/success`), so `OrdinaryPrefix` stays the default.

Code, binaries, charts, and raw JSONL traces (MIT): https://github.com/outerheaven199X/rt

---

## Short Social Post (X / Bluesky / LinkedIn)

How much harness does a local open-weight model actually need?

We built `rt` v0.1.0—5.27 MiB stripped executables (96.6 MiB complete `lite` CUDA dist, zero HTTP server, single `bwrap`-sandboxed Bash tool)—and ran 980+ isolated coding runs across 6 model families & 3 local runtimes on an RTX 5090.

What the data actually showed:
- 6 model families (3.8B → 35B-A3B) on identical SHA-256 binaries, 0.63%–1.58% stdio IPC overhead
- Below the capability threshold (`Llama-3.1-8B`), heavy multi-tool prompts (`Ante v0.4.2`, 8.4K Turn-1 tokens) unlocked 3/20 vs 0/20 for `rt`/`llama-agent`, at 6.9× wall time (402s vs 58.6s)
- Above the threshold (`Qwen4-35B-A3B`), minimal Bash flipped the table: 179/180 (99.4%) vs 57/60 (95.0%) for Conventional 4-tool scaffolding
- Under tight `-c 6144` memory pressure, compute-aware telemetry + `OrdinaryPrefix` hit 18/18 (100%) at 8.96 s/success—with 0 transcript rewrites, beating both auto-compaction (83.3%) and always-on checkpointing (15.9s unused save tax)

Full writeup, binaries & raw JSONL dataset (MIT): https://github.com/outerheaven199X/rt
