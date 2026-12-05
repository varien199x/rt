# Competitive Architecture, Footprint & Benchmark Comparison

Small local inference tools and local coding agents already exist. To evaluate whether `rt`'s
minimal single-tool stdio architecture carries real engineering advantages—and where larger
harnesses or alternative packagings win—we built, installed, audited, and compared three
representative local open-source / preview projects alongside `mozilla-ai/llamafile` as a
single-file packaging reference.

All footprint measurements are archived in `results/v0.1.0/competitor_footprints.json`.

---

## 1. Evaluated Systems (Commit-Pinned & Audited)

| Project | Version / Commit | License | Architecture & Harness Model | HTTP Server? |
|---|---|---|---|---|
| **`rt` (`lite` / `standalone`)** | `v0.1.0` | MIT (`llama.cpp` MIT; CUDA EULA for `standalone`) | Rust CLI + Ratatui TUI + single `bash` tool + persistent stdio JSONL `llama-ref-worker` (`libllama-common.so.1`), `bwrap` sandbox | **No** (stdio JSONL) |
| **`gary149/llama-agent`** | `6f0c4429` (2026-11-24) | MIT | C++ `llama.cpp` fork, single-process multi-tool agent (`bash`, `read`, `write`, `edit`, `glob`, `plan`, MCP, skills, `libmtmd`) | Optional (`llama-server` built alongside) |
| **`AntigmaLabs/ante`** | `v0.4.2` (`7d96ff0e`) | Apache-2.0 (SDK) + Ante Binary Preview Terms (binary) | Closed-source prebuilt Rust musl binary + on-demand downloaded `llama.cpp b12607` local HTTP router (`~/.ante/llama.cpp/`) | **Yes** (local HTTP router) |
| **`jiawei686/tiny-llm-gateway`** | `eaebb7ca` | MIT | Rust `axum`/`tokio` OpenAI HTTP/1.1 gateway statically linking `llama-cpp-2` + UPX LZMA; 9 hardcoded templates (no Jinja, no tools, no agent loop) | **Yes** (OpenAI HTTP) |
| **`mozilla-ai/llamafile`** *(reference)* | Upstream reference | Apache-2.0 | Cosmopolitan APE single-file polyglot executable (+ optional bundled weights) | Yes |

---

## 2. Honest Four-Way Footprint Comparison (Linux x86_64, CUDA)

Marketing numbers frequently conflate compressed tarballs, unpacked executables, shared inference
libraries, and on-demand downloaded CUDA engines. The table below separates every layer cleanly
using exact on-disk measurements from our RTX 5090 Linux x86_64 host:

| System | Stripped App Executables | Inference Runtime Libs (`llama`/`ggml`) | Bundled CUDA Runtime | Complete Unpacked Footprint | Compressed `.tar.gz` | External GGUF Weights |
|---|---:|---:|---:|---:|---:|---|
| **`gary149/llama-agent`** (host CUDA, C++ `sm_120a`) | **2.62 MiB** (`2.75 MB`) | 82.98 MiB (`87.01 MB`) | 0 (host CUDA) | **85.61 MiB** (`89.77 MB`) | 26.31 MiB *(official CPU/release ref)* | External |
| **`rt` v0.1.0 `lite`** (host CUDA, Rust + C++ worker) | **5.27 MiB** (`5.53 MB`) | 91.28 MiB (`95.72 MB`) | 0 (host CUDA) | **96.56 MiB** (`101.25 MB`) | **61.73 MiB** (`64.73 MB`) | External |
| **`AntigmaLabs/ante` v0.4.2** (offline CUDA) | **37.48 MiB** (`39.30 MB`) | 520.83 MiB (`546.13 MB`) *(includes CUDA)* | Included in offline engine | **558.31 MiB** (`585.43 MB`) | **342.59 MiB** (`16.40 + 326.19 MiB`) | External |
| **`rt` v0.1.0 `standalone`** (bundled CUDA 13.3) | **5.27 MiB** (`5.53 MB`) | 91.28 MiB (`95.72 MB`) | 546.20 MiB (`572.73 MB`) | **642.76 MiB** (`673.98 MB`) | **453.13 MiB** (`475.14 MB`) | External |
| **`jiawei686/tiny-llm-gateway`** | *N/A (no official release; requires `libclang-dev`)* | Statically linked `llama-cpp-2` | Host CUDA | *N/A* | *N/A* | External |

![Four-way footprint comparison](../assets/charts/dark/01_footprint_breakdown.png)

### Key Architectural Takeaways from the Footprint Audit
1. **`gary149/llama-agent` has a smaller app executable (`2.62 MiB` vs `5.27 MiB`)** because it is written directly in C++ without a Rust Ratatui TUI, `bwrap` sandbox runner, or native experimental CUDA engine compiled in. Its complete host-CUDA footprint (`85.61 MiB`) is within `11 MiB` of `rt lite` (`96.56 MiB`).
2. **`AntigmaLabs/ante`'s advertised "~15 MB" size refers only to the compressed `.tar.gz` of the CLI shell (`16.40 MiB`)**, not the unpacked binary (`37.48 MiB`) and not the `520.83 MiB` (`326.19 MiB` `.tar.gz`) `llama.cpp b12607` CUDA engine downloaded on demand by `ante offline install`. In total offline unpacked size, `Ante` (`558.31 MiB`) and `rt standalone` (`642.76 MiB`) are in the same class—because CUDA 13.x `cublas`/`cublasLt` fatbins dominate any self-contained NVIDIA distribution.
3. **`jiawei686/tiny-llm-gateway` is an HTTP inference gateway, not a local agent.** It exposes `/v1/chat/completions`, hardcodes 9 chat templates without Jinja or tool parsing, has no shell/tool execution loop, and publishes no prebuilt GitHub Releases. It is therefore explicitly marked `N/A` for agent benchmarks.

---

## 3. Model Compatibility Differences Observed

- **`Qwen4-35B-A3B` (`qwen4exp`):** `rt` pins `llama.cpp` commit `e86f02bc` (PR #33626) and runs `Qwen4-35B-A3B` cleanly at `179.5 tok/s` decode / `9,063 tok/s` prefill. Both `gary149/llama-agent` (`6f0c4429`, 2026-11-24) and `AntigmaLabs/ante` v0.4.2's offline `llama.cpp b12607` engine failed to load `qwen4exp` (`llama.cpp model "qwen4-35b-a3b-q4_k_m" failed to load (exit_code=1)`). We report both as `N/A` on `Qwen4-35B-A3B` rather than omitting them, and run our matched head-to-head competitor benchmark on **`Meta-Llama-3.1-8B-Instruct`** (`Q4_K_M`), which all three runtimes load and execute cleanly.

---

## 4. Head-to-Head Agent Benchmark (`Meta-Llama-3.1-8B-Instruct`, Q4_K_M)

All three local agent runtimes ran sequentially on the exact same `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`
checkpoint (`sha256=7b064f5842bf`), identical isolated copies of the 20 coding/debugging workspaces,
and identical external deterministic validators (`results/v0.1.0/competitor_eval_summary.json`):

| Runtime | Harness Style | Turn-1 Prompt Footprint | Pass Rate (20 Tasks) | Timeouts | Total Wall Time | Wall Time / Success |
|---|---|---|---:|---:|---:|---:|
| **`rt` v0.1.0** (`lite`, `B_noedit`) | Single `bash` tool, stdio JSONL, `bwrap` | ~250 tokens | **0/20 (0.0%)** | 0 | **58.61 s** (`29.05 s` infer) | N/A |
| **`gary149/llama-agent`** (`6f0c4429`) | Multi-tool C++ (`--backend local --yolo --single-turn`) | ~1,800 tokens | **0/20 (0.0%)** | 1 | **219.54 s** | N/A |
| **`AntigmaLabs/ante` v0.4.2** | Multi-tool + offline `llama.cpp b12607` HTTP router | **8,441 tokens** | **3/20 (15.0%)** | 1 | **402.03 s** | **134.01 s** |
| **`jiawei686/tiny-llm-gateway`** | OpenAI HTTP gateway only (no agent/tools) | N/A | N/A | N/A | N/A | N/A |

![Head-to-head competitor comparison](../assets/charts/dark/06_competitor_comparison.png)

### Honest Analysis of What Happened
1. **Heavy multi-tool scaffolding genuinely helped `Llama-3.1-8B-Instruct` on 3 tasks — and still failed 85% of the suite.** `Ante v0.4.2` solved `tdd_02_interval_merge` (4.58 s), `doc_02_kv_table` (1.44 s), and `shell_01_timed_job` (7.44 s) by giving the 8B model dedicated file-write tools and an `8,441`-token structured system prompt. Notice this mirrors our controlled ablation inside `rt`, where Conventional 4-tool Condition `A` also unlocked `tdd_02_interval_merge` (3/60 = 5.0%) while minimal Bash `B_noedit` scored 0/60.
2. **That 15% lift came at a `6.86×` wall-time penalty (`402.0 s` vs `58.6 s`, `134.0 s/success`)** and a 150-second timeout on `fix_03_csv_quoting`. `gary149/llama-agent` spent `3.75×` more wall time (`219.5 s`, 1 timeout) than `rt` for the same `0/20` outcome.
3. **Why this reinforces the central thesis (Hypothesis H2):** Below the agentic capability threshold (`Llama-3.1-8B`), dedicated tool schemas provide a modest completion lift at steep compute cost, yet no local harness turns an 8B model into a reliable coding agent. Above the threshold (`Qwen4-35B-A3B`), minimal Bash achieves **98.3%–100.0%** completion in **4.56–5.20 s/success** (`7.41 s` wall/success) and outperforms Conventional multi-tool scaffolding on completion rate, median latency, and tight-memory reliability.
