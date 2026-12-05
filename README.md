# `rt` — Minimal, Model-Agnostic Local Inference & Bash Agent Runtime

**One persistent inference worker. One Bash tool. Zero HTTP servers. Zero orchestration bloat.**

`rt` is a lightweight, Rust-native local inference CLI, interactive Ratatui TUI, JSONL worker,
and sandboxed single-tool Bash agent runtime inspired by Microsoft Research's *Freehand*. Its
combined stripped application executables (`bin/rt-bin` + `bin/llama-ref-worker`) measure
**5.27 MiB (`5,529,112` bytes)**—strictly under 10 MB—while running any GGUF model architecture
supported by pinned `llama.cpp` (`e86f02bc`) through identical, unchanged binaries.

![rt live terminal demo](assets/demo.gif)

---

## Quick Start

```bash
# 1. Extract the lite (host CUDA 13.x) or standalone (bundled CUDA 13.3) release archive
tar -xzf rt-v0.1.0-linux-x86_64-cuda-lite.tar.gz
cd rt-v0.1.0-linux-x86_64-cuda-lite

# 2. Verify host GPU, shared libraries, and bubblewrap sandbox
./rt doctor

# 3. Pull any GGUF model from Hugging Face (resumable, SHA-256 verified)
./rt pull bartowski/Meta-Llama-3.1-8B-Instruct-GGUF --quant Q4_K_M

# 4. Run single-shot generation, interactive TUI (with F5 live model switching), or Bash agent
./rt run Llama-3.1-8B "Explain Linux namespaces in two sentences."
./rt agent Qwen4-35B-A3B --workspace ./my-repo --task "Run pytest and fix the failing test."
./rt -m Qwen4-35B-A3B

# 5. Drive persistent resident-weight inference over stdio JSONL (zero HTTP server)
./rt worker Llama-3.1-8B --jsonl
```

*(A compatibility symlink `qwen4-rt -> rt` is included for existing scripts.)*

---

## Honest Four-Way Footprint Accounting

Application size, inference libraries, bundled CUDA runtimes, and external model weights are
separate engineering quantities and are never conflated:

| Layer | `rt lite` (Default) | `rt standalone` | What It Contains |
|---|---:|---:|---|
| **Stripped App Executables** | **5.27 MiB** (`5.53 MB`) | **5.27 MiB** (`5.53 MB`) | `bin/rt-bin` (`4.94 MiB`) + `bin/llama-ref-worker` (`0.33 MiB`) + `2.2 KiB` POSIX preflight launcher `rt` |
| **`llama.cpp` / `ggml` Libs** | **91.28 MiB** | **91.28 MiB** | `libllama`, `libllama-common`, `libggml` (`base`, `cpu`, `cuda`) |
| **Bundled CUDA 13.3 Runtime** | `0 B` (uses host CUDA) | **546.20 MiB** | Unmodified `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13` |
| **Complete Unpacked Dist** | **96.56 MiB** | **642.76 MiB** | Everything needed to run (excludes external GGUF weights) |
| **Compressed `.tar.gz`** | **61.73 MiB** | **453.14 MiB** | GitHub Release archive (includes `LICENSE` & `THIRD_PARTY_NOTICES`) |
| **External Model Weights** | 2.5–32.9 GB | 2.5–32.9 GB | Stored separately in `~/models/` (e.g., `Gemma-3-4B` `2.49 GB`, `Qwen4-35B-A3B` `32.90 GB`) |

![Four-way footprint comparison](assets/charts/dark/01_footprint_breakdown.png)

---

## Headline Empirical Findings (RTX 5090, 980+ Agent Runs, 6 Model Families)

Every claim below is backed by reproducible JSON/JSONL artifacts under `results/v0.1.0/`:

1. **Identical unchanged binaries across 6 model families:** `Qwen4-35B-A3B` (`qwen4exp`),
   `Meta-Llama-3.1-8B-Instruct` (`llama`), `Mistral-7B-Instruct-v0.3` (`llama`),
   `DeepSeek-R1-Distill-Qwen-7B` (`qwen2`), `Gemma-3-4B-IT` (`gemma3`), and
   `Phi-4-mini-instruct` (`phi3`) all load, format chat templates via `libllama-common.so.1`,
   enforce anti-injection tokenization, and run persistent stdio JSONL inference through the
   exact same `bin/rt-bin` (`sha256=891ca515adaf...`) with **2.57–3.63 ms** stdio IPC overhead
   (**0.63%–1.58%** of turn wall time).
2. **The Capability Threshold (Hypothesis H2):** Across 720 replicated `bwrap`-sandboxed coding
   runs (`3` trials × `20` tasks × `6` models × `2` harnesses):
   - Below the threshold (`3.8B–8B`), non-tool-tuned models score `0/60`, and on tool-capable
     `Meta-Llama-3.1-8B-Instruct`, dedicated multi-tool scaffolding lifts completion slightly
     (`3/60 = 5%` for Conventional `A`, `3/20 = 15%` for `AntigmaLabs/ante v0.4.2` with an
     `8,441`-token Turn-1 prompt) at a **`6.9×` wall-time penalty** (`402 s` vs `rt`'s `58.6 s`).
   - Above the threshold (`Qwen4-35B-A3B`), minimal Bash **reverses the direction**: `rt`'s
     single-`bash` harnesses achieve **179/180 (99.4%)** (`B_noedit` 98.3%, `B` 100%, `B_compute`
     100%) vs Conventional `A`'s **57/60 (95.0%)**, with **13.3% lower median latency**
     (`3.20 s` vs `3.69 s`).
3. **Genuine Memory Pressure (`-c 6144`, 72 Runs) & Checkpointing Reality (Hypothesis H4):**
   - Under a tight `6,144`-token ceiling, `C_freehand_ordinary` (compute-aware visibility +
     `OrdinaryPrefix`) achieved **18/18 (100.0%)** at **`8.96 s/success`**, beating Conventional
     auto-compaction (`15/18 = 83.3%`, `10.02 s/success`, 2 `context_full` failures).
   - Always-on `CheckpointAware` (`E_freehand_ckpt`) paid **`15.91 s` in unused checkpoint saves**
     (`9.64 s/success`, 16/18) when no transcript edits occurred—validating `rt`'s default of
     `OrdinaryPrefix` with `--cache-policy checkpoint-aware` kept opt-in. Meanwhile, our
     experimental Rust-native CUDA backend (`--backend native-cuda`) demonstrates bit-exact
     `0.00e0` max logit diff across all 9 hybrid context-edit cases and a `10.6×` save-inclusive
     speedup when prefill is slow.

![Capability threshold across model tiers](assets/charts/dark/05_capability_threshold.png)

---

## Architecture

```text
rt (2.2 KiB POSIX sh preflight)
 └─ bin/rt-bin (4.94 MiB stripped Rust)
     ├─ CLI: pull | models | inspect | run | chat | agent | worker | bench | eval | doctor
     ├─ Ratatui TUI (F1 Chat | F2 Context | F3 Shell | F4 Stats | F5 Models live hot-switch)
     ├─ Sandboxed Bash tool (bubblewrap: --ro-bind / / --unshare-net --unshare-pid)
     ├─ Transactional session store (transcript.json, events.jsonl, metrics.jsonl)
     ├─ Experimental --backend native-cuda (Qwen4-35B-A3B Rust/CUDA hybrid engine)
     └─ Production --backend llama-ref (default) ── stdio JSONL ──► bin/llama-ref-worker (0.33 MiB)
                                                                      └─ libllama + libllama-common + libggml-cuda
```

---

## Building from Source

```bash
# 1. Build pinned llama.cpp (e86f02bc) + llama-ref-worker
bash scripts/build_llamacpp.sh

# 2. Build & test Rust workspace (16/16 tests including CUDA kernels and bwrap isolation)
make test

# 3. Package lite (default) and/or standalone distributions
make dist-lite
make dist-standalone
```

---

## Documentation & Research Artifacts

- **Technical Writeup:** [`docs/ARTICLE.md`](docs/ARTICLE.md) — *"How Much Harness Does a Local Model Actually Need?"*
- **Full Benchmark Report:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — All 4 benchmark categories, 10 charts, raw tables
- **Research Findings (H1–H4):** [`docs/RESEARCH.md`](docs/RESEARCH.md) — Positive and negative experimental outcomes
- **Competitor Audit & Head-to-Head:** [`docs/COMPETITORS.md`](docs/COMPETITORS.md) — `rt` vs `llama-agent` vs `Ante v0.4.2` vs `tiny-llm-gateway`
- **Methodology & Reproducibility:** [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md)
- **JSONL Worker Protocol:** [`docs/PROTOCOL.md`](docs/PROTOCOL.md)
- **Release Validation & Gates (`G1–G10`):** [`RELEASE_VALIDATION.md`](RELEASE_VALIDATION.md)
- **Explicit Limitations:** [`LIMITATIONS.md`](LIMITATIONS.md)
- **Security Policy & Notices:** [`SECURITY.md`](SECURITY.md), [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES), [`LICENSE`](LICENSE)
