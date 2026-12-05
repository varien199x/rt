# How Much Harness Does a Local Model Actually Need?

**Empirical evidence from building a 5.27 MiB local agent runtime and testing 6 open-weight model families, 3 local agent runtimes, and 980+ sandboxed coding runs on a single RTX 5090.**

---

## 1. The Premise Behind Modern Local Agents

If you install a typical local coding agent today, you rarely get a small program that talks to a
model and a shell. You get an HTTP server proxying OpenAI-shaped JSON over localhost, a dozen
hand-rolled file/search/grep/patch tools, a multi-thousand-token system prompt prescribing a rigid
state machine, a plugin or MCP host, and sometimes a bundled browser or vector database.

That architecture grew up around cloud APIs—where inference is behind HTTP, you cannot see KV-cache
prefix reuse or replay latency, and tool abstractions evolved to protect stateless remote calls.
When you run an open-weight model **locally** on a single workstation GPU, almost every one of
those assumptions breaks down:

- You do not need an HTTP server to send tokens between two local processes.
- You do not need eight specialized filesystem tools when Linux already ships Bash, `grep`, `sed`,
  and `python3` inside a `bubblewrap` namespace.
- You *can* observe exact prefix cache hits, replay cost, inter-token latency, VRAM residency, and
  hybrid recurrent/attention state checkpoints directly from the inference engine.

Small inference binaries already exist (`llama.cpp`, `llamafile`). Local agent harnesses already
exist (`llama-agent`, `Ante`, Claude-Code-style CLIs). Shipping another small wrapper is not a
research contribution. The real engineering question is empirical:

> **How does harness complexity affect the computational expenditure and task effectiveness of local open-weight models across different capability tiers?**

To answer that honestly—without cherry-picking models, hiding negative results, or conflating
binary sizes—we built **`rt` v0.1.0**, a model-agnostic Rust local inference and Bash agent runtime
inspired by Microsoft Research's *Freehand*, and ran a four-category controlled evaluation across
**6 model families** (`3.8B` to `35B-A3B`), **3 external runtimes**, and **980+ isolated agent
episodes** on a single NVIDIA RTX 5090.

---

## 2. Architecture: Staying Under 10 MB Without Rewriting `llama.cpp`

`rt` consists of two stripped executables and a 2.2 KiB dependency-free POSIX `sh` preflight
launcher:

- **`bin/rt-bin` (`5,182,624` bytes / `4.943 MiB`):** Rust CLI (`pull`, `models`, `inspect`,
  `run`, `chat`, `agent`, `worker`, `bench`, `eval`, `doctor`), an interactive Ratatui TUI with
  live `F5` model hot-switching, a `bubblewrap` (`bwrap`) sandboxed Bash runner, a transactional
  JSON/JSONL session store, and our retained experimental Rust-native CUDA backend for
  `Qwen4-35B-A3B` (`--backend native-cuda`).
- **`bin/llama-ref-worker` (`346,488` bytes / `0.330 MiB`):** A persistent C++ stdio JSONL worker
  linked directly against pinned `llama.cpp` (`e86f02bc`) and `libllama-common.so.1`.

Together, the stripped application executables total **`5,529,112` bytes (`5.273 MiB`)**—well below
our 10 MB ceiling—with zero HTTP server, zero `libcurl`, and zero per-model tool parsers in Rust.
Instead, `llama-ref-worker` delegates GGUF capability discovery, Jinja chat templates, anti-injection
content tokenization, template-derived stop strings, and upstream tool-call parsing directly to
`libllama-common.so.1`.

### Honest Four-Way Footprint Accounting

A recurring problem in local AI tooling is marketing a compressed launcher tarball as the size of
the entire system while quietly downloading half a gigabyte of CUDA libraries on first run. We
audit four distinct layers separately across `rt` and external competitors on the exact same
Linux x86_64 CUDA 13.3 machine:

| Runtime | Stripped App Executables | Inference Libs (`llama`/`ggml`) | Bundled CUDA | Complete Unpacked | Compressed `.tar.gz` |
|---|---:|---:|---:|---:|---:|
| **`gary149/llama-agent`** (`6f0c4429`, host CUDA) | **2.62 MiB** | 82.98 MiB | Host | **85.61 MiB** | 26.31 MiB *(upstream ref)* |
| **`rt` v0.1.0 `lite`** (host CUDA) | **5.27 MiB** | 91.28 MiB | Host | **96.56 MiB** | **61.73 MiB** |
| **`AntigmaLabs/ante` v0.4.2** (offline CUDA) | **37.48 MiB** | 520.83 MiB *(incl. CUDA)* | Included | **558.31 MiB** | **342.59 MiB** |
| **`rt` v0.1.0 `standalone`** (bundled CUDA) | **5.27 MiB** | 91.28 MiB | 546.20 MiB | **642.76 MiB** | **453.14 MiB** |

![Four-way footprint comparison](../assets/charts/dark/01_footprint_breakdown.png)

Two facts jump straight out of that audit:
1. **`gary149/llama-agent`** actually has a smaller stripped executable (`2.62 MiB`) than `rt`
   (`5.27 MiB`) because it is pure C++ without a Rust TUI, `bwrap` orchestrator, or native CUDA
   research engine compiled in. Its total host-CUDA footprint (`85.61 MiB`) sits within 11 MiB of
   `rt lite` (`96.56 MiB`).
2. **`AntigmaLabs/ante` v0.4.2** advertises "~15 MB" (its compressed `16.40 MiB` CLI tarball), but
   the unpacked musl binary is **`37.48 MiB`** and `ante offline install` downloads a **`520.83 MiB`**
   `llama.cpp b12607` CUDA engine—bringing its complete offline footprint to **`558.31 MiB`**, in
   the same ~600 MiB class as `rt standalone` (`642.76 MiB`), because NVIDIA's CUDA 13.x `cublas`
   fatbins dominate any self-contained GPU bundle.

---

## 3. Six Model Families Through Identical Unchanged Binaries

To prove `rt` is genuinely model-agnostic—not a Qwen4 wrapper with flags bolted on—we ran six
distinct open-weight model families (`Q4_K_M`) sequentially through the exact same `rt-bin`
(`sha256=891ca515adaffe22...`) and `llama-ref-worker` (`sha256=dd2bc5e97b8d7282...`), asserting
identical SHA-256 hashes before and after:

- **Qwen4-35B-A3B** (`qwen4exp`, 32.90 GB MoE + Gated DeltaNet + PLE): **179.5 tok/s** decode,
  `9,063 tok/s` prefill at 2K, **2.69 ms (0.63%)** stdio IPC overhead, `25.60 GB` peak VRAM.
- **Meta-Llama-3.1-8B-Instruct** (`llama`, 4.92 GB): **242.9 tok/s** decode (+3.30% vs `llama-bench`),
  `13,927 tok/s` prefill, **3.30 ms (1.04%)** IPC overhead, `10.29 GB` peak VRAM.
- **DeepSeek-R1-Distill-Qwen-7B** (`qwen2`, 4.68 GB): **257.4 tok/s** decode (+1.55% vs `llama-bench`),
  `15,458 tok/s` prefill, **2.57 ms (0.87%)** IPC overhead, `9.37 GB` peak VRAM.
- **Mistral-7B-Instruct-v0.3** (`llama`, 4.37 GB): **215.4 tok/s** decode (+6.03%), `14,031 tok/s`
  prefill, **3.63 ms (1.01%)** IPC overhead, `10.16 GB` peak VRAM.
- **Gemma-3-4B-IT** (`gemma3`, 2.49 GB): **299.6 tok/s** decode (+6.63%), `23,549 tok/s` prefill,
  **3.61 ms (1.40%)** IPC overhead, `8.62 GB` peak VRAM.
- **Phi-4-mini-instruct** (`phi3`, 2.49 GB): **379.7 tok/s** decode (+6.68%), `25,193 tok/s`
  prefill, **3.35 ms (1.58%)** IPC overhead, `8.29 GB` peak VRAM.

![Decode throughput and IPC overhead](../assets/charts/dark/02_overhead_vs_llamacpp.png)

Across all six architectures, stdio JSONL IPC accounts for **0.63% to 1.58%** of a 64-token turn
(2.57–3.63 ms)—comfortably below our 5% overhead budget without opening a single TCP socket.
At ultra-fast 3.8B–4B decode speeds (2.5–3.2 ms/token), per-token detokenization and streaming
JSONL flushing add ~6% relative to `llama-bench`'s bare non-streaming C++ loop—a tradeoff we
report directly rather than hiding.

---

## 4. The Capability Threshold: Where Scaffolding Helps—and Where It Hurts

Our core benchmark suite (`evals/agent_suite.py`) contains 20 deterministic tasks across repository
navigation, code repair, test-driven implementation, CSV/JSONL data processing, scientific
computation, document extraction, noisy log triage, and timed shell operations. Every task runs
in a fresh `bwrap`-isolated workspace (`--unshare-net --unshare-pid --ro-bind / /`) and is scored
by an external validator invisible to the agent.

To avoid single-trial noise, we ran **3 independent trials × 20 tasks (`60` attempts per condition)**
at `temperature = 0.2` (seeds `42–44`) and billed **every failed and timed-out attempt** into the
primary research metric:

$$\text{infer\_s\_per\_success} = \frac{\sum_{\text{all attempts}} t_{\text{infer}}}{N_{\text{success}}}$$

![Capability threshold across model tiers](../assets/charts/dark/05_capability_threshold.png)

The 720-run cross-model sweep revealed a sharp **Capability Threshold** divided into three regimes:

### Regime 1: Non-Tool-Tuned Small Models (3.8B–7B) — `0/60` Under Both Harnesses
`Phi-4-mini-instruct`, `Gemma-3-4B-IT`, `Mistral-7B-Instruct-v0.3`, and `DeepSeek-R1-Distill-Qwen-7B`
all scored **0/60** under both Conventional `A` (4 tools) and Minimal Bash `B_noedit`. Under
upstream `libllama-common.so.1`, their embedded GGUF templates report `supports_tools = false`.
Rather than invoking tools, they print markdown code blocks or long `<think>` explanations. `rt`
intentionally refuses to bolt fragile per-model regex extractors onto non-tool models: ordinary
chat and single-shot generation work cleanly, while tool agency requires a tool-trained model.

### Regime 2: Borderline Tool-Capable 8B (`Meta-Llama-3.1-8B-Instruct`) — Scaffolding Helps Slightly at Steep Compute Cost
`Meta-Llama-3.1-8B-Instruct` advertises native tool calling (`supports_tools = true`) and executes
multi-turn tool loops. Here, harness design produced a genuine split—both inside `rt` and across
external competitors:

- Inside `rt`: Conventional `A` (4 dedicated tools including `write_file`) solved **3/60 (5.0%)**
  (solving `tdd_02_interval_merge` 3/3 times) while burning `1,034.8 s` of inference
  (**`344.94 s/success`**). Minimal Bash `B_noedit` scored **0/60 (0.0%)** in `75.2 s` total infer
  because `Llama-3.1-8B` struggled with shell quoting and emitted raw `<|python_tag|>` strings.
- Head-to-head across external local runtimes on the exact same `Llama-3.1-8B-Instruct` GGUF and
  20 tasks:
  - **`rt` v0.1.0 (`B_noedit`, ~250-token prompt):** **0/20 (0.0%)**, `0` timeouts, **`58.6 s`** total wall.
  - **`gary149/llama-agent` (`6f0c4429`, multi-tool C++):** **0/20 (0.0%)**, `1` timeout, **`219.5 s`** total wall.
  - **`AntigmaLabs/ante` v0.4.2 (multi-tool + `8,441`-token Turn-1 prompt):** **3/20 (15.0%)**,
    `1` timeout, **`402.0 s`** total wall (**`134.0 s/success`**).

![Head-to-head competitor comparison](../assets/charts/dark/06_competitor_comparison.png)

This is an instructive negative result for pure minimalism at 8B: **`Ante v0.4.2`'s heavy 8,441-token
prompt and dedicated file tools genuinely beat both `rt` and `llama-agent` on `Llama-3.1-8B`
(15% vs 0%)**—solving `tdd_02_interval_merge`, `doc_02_kv_table`, and `shell_01_timed_job` where
single-Bash shell escaping failed. Yet even with 30× more prompt tokens and 6.9× more wall time
(`402 s` vs `58.6 s`), `Ante` still failed 85% of the benchmark. No harness rescues a model that
sits below the agentic reasoning threshold.

### Regime 3: Capable Local MoE (`Qwen4-35B-A3B`) — Minimal Bash Wins on Reliability and Median Speed
Above the capability threshold, the direction reverses completely. On `Qwen4-35B-A3B` across
**240 controlled runs** (`4` conditions × `60` runs):

| Condition | Pass Rate (60 Runs) | Median Infer / Task | Mean Infer / Success | Wall / Success |
|---|---:|---:|---:|---:|
| **`A` (Conventional, 4 tools)** | 57/60 (**95.0%**) | 3.69 s | **4.525 s** | 7.546 s |
| **`B_noedit` (Minimal Bash default)** | 59/60 (**98.3%**) | **3.20 s** (-13.3%) | 5.203 s* | 10.081 s |
| **`B` (Full Freehand)** | **60/60 (100.0%)** | — | 4.651 s | 7.499 s |
| **`B_compute` (Compute-Aware)** | **60/60 (100.0%)** | — | **4.558 s** | **7.414 s** |

![Qwen4 controlled harness ablation](../assets/charts/dark/04_harness_comparison_qwen4.png)

Across all **180 minimal-Bash runs** (`B_noedit` + `B` + `B_compute`), `Qwen4-35B-A3B` achieved
**179/180 (99.4%)** completion vs Conventional `A`'s **57/60 (95.0%)**. Conventional `A` failed
`nav_03_large_tree_symbol` 3/3 times because its dedicated `search_files` tool wrapper truncated
matches across a 45-file tree, whereas `bash` (`grep -rn`) solved it 9/9 times in ~2.4 seconds.

Notice also why 3-trial replication mattered: `B_noedit` beat `A` by **13.3% at the median**
(`3.20 s` vs `3.69 s`), yet one single 56.0-second multi-turn recovery on `fix_04_multi_module_trace`
(Trial 3, passed) lifted `B_noedit`'s unclipped mean to `5.203 s/success`. Meanwhile `B_compute`
reached **60/60 (100%)** with the fastest wall time per success (`7.414 s`).

*(Both `gary149/llama-agent` and `AntigmaLabs/ante v0.4.2`'s `b12607` offline engine failed to load
`qwen4exp` because their bundled `llama.cpp` builds predate Qwen4 PR #33626, so they are reported
as `N/A` on `Qwen4-35B-A3B`.)*

---

## 5. Genuine Memory Pressure (`-c 6144`) and Hybrid Checkpointing Reality

In our earlier 16K–32K evaluations, `Qwen4-35B-A3B` never approached the context ceiling, leaving
the core *Freehand* hypothesis—model-directed context management and hybrid state checkpointing—untested
under real pressure. We therefore constructed a **held-out 6-task long-horizon memory-pressure
suite** (`evals/long_horizon_pressure.py`: multi-service incident logs, 4-shard CSV audits,
25-module verbose test traces, 30-file JSON config drift, 6-file JSONL telemetry, 20-module
refactors) and ran it at **`-c 6144`** (`3` trials × `6` tasks × `4` conditions = `72` runs), with
a neutral prompt that never instructs the model to edit `transcript.json`.

![Long-horizon memory pressure evaluation](../assets/charts/dark/08_long_horizon_pressure.png)

The results under real memory pressure were striking:
- **`A_conventional` (auto-compact at 75%):** **15/18 (83.3%)**, `2` `context_full` failures,
  `3` automatic compactions, **`10.017 s/success`**.
- **`B_noedit` (minimal Bash, basic meter):** **15/18 (83.3%)**, `0` `context_full`, **`12.474 s/success`**
  (hit `6,142/6,144` tokens on all 3 trials of `lh_02_cross_shard_audit`).
- **`C_freehand_ordinary` (compute-aware meter + `OrdinaryPrefix`):** **18/18 (100.0%)**,
  **`8.964 s/success`** (**-10.5% compute/success and +16.7 pp pass rate vs Conventional**).
- **`E_freehand_ckpt` (compute-aware meter + `CheckpointAware`):** **16/18 (88.9%)**,
  **`9.644 s/success`**—paying **`15.911 s` in unused checkpoint saves** + `0.896 s` restores
  (**10.9% of total inference**).

The mechanism was not what we expected going in: across all 36 Freehand long-horizon runs,
`Qwen4-35B-A3B` executed **`0` voluntary edits** to `transcript.json`. Instead, simply showing the
model its live context utilization and replay cost in the compute-aware telemetry footer caused it
to write tighter shell filters (`grep`, `python3`) so its context stayed compact without ever
needing to rewrite history.

![Post-fix context reconstruction](../assets/charts/dark/07_context_reconstruction.png)

That connects directly to our post-fix 9-case hybrid context-edit microbenchmark on 40-layer
`Qwen4-35B-A3B`:
- On our experimental **`native-cuda`** backend (where unbatched prefill runs at `~200 tok/s`),
  fixing the exact-match branch-ordering defect delivered **bit-exact `0.00e0` max abs logit diff**
  across all 9/9 cases and a **`10.6×` save-inclusive net speedup** on `edit_across_checkpoint_boundary`
  (`302.8 ms` vs `3,195.3 ms`).
- On production **`llama-ref`** (where prefill runs at `~8,900 tok/s`), saving 5 full hybrid
  KV+recurrent checkpoints costs `171–278 ms`, whereas re-prefilling 630 tokens from scratch takes
  only `~90 ms`—and upstream `llama.cpp`'s `llama_state_seq_set_data` introduces `4.1–6.4` max abs
  logit drift on `qwen4exp`.

In short: exact hybrid state checkpointing is **mathematically real** and **economically decisive
when prefill is expensive and mid-history edits are frequent**, but **net negative** when prefill
runs at ~9,000 tok/s and voluntary edits are rare. `rt` therefore defaults to **`OrdinaryPrefix`**
and keeps `--cache-policy checkpoint-aware` strictly opt-in.

---

## 6. Practical Takeaways for Local AI Systems Engineers

1. **You do not need an HTTP server or 100 MB of orchestration glue to run a capable local agent.**
   A 5.27 MiB Rust + C++ stdio runtime delivers `< 1.6%` IPC overhead, `bwrap` sandboxing, and
   zero-recompilation support across 6 GGUF model families.
2. **Match harness complexity to model capability—not the other way around.** On 7B–8B models,
   dedicated file tools add a modest 5%–15% completion lift at 6.9×–13.8× higher compute cost
   without achieving reliability. Once a local model crosses the agentic threshold (`Qwen4-35B-A3B`),
   a single sandboxed Bash tool beats multi-tool scaffolding in completion rate, median latency,
   and tight-memory reliability.
3. **Expose compute pressure before building complex context compaction.** Under a 6K ceiling,
   showing the model its live token utilization (`C_freehand_ordinary`) lifted completion from
   83.3% to 100% and cut compute-per-success by 10.5%—without a single transcript rewrite.
4. **Always bill failed attempts and unused checkpoints.** Unbilled retries and free-assumed
   snapshots make complex harnesses look artificially better than they are in practice.

All binaries, scripts, charts, and raw JSON/JSONL traces are published under the MIT License in
the `rt` v0.1.0 release and the accompanying Hugging Face benchmark dataset.
