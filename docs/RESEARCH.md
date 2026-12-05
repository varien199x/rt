# Research Findings: Hypotheses H1–H4 (`rt` v0.1.0)

**Central Research Question:**
> *How does harness complexity affect the computational expenditure and task effectiveness of local open-weight models across different capability tiers?*

We test four falsifiable hypotheses (`H1–H4`) across **980+ isolated agent runs**, **6 open-weight
model families** (`3.8B` to `35B-A3B`), **3 external local runtimes**, and a **held-out `-c 6144`
long-horizon memory-pressure suite**, reporting both positive and negative findings transparently.

---

## Hypothesis H1 — Minimal Harness Efficiency on Capable Models

**Question:** On a tool-capable local model (`Qwen4-35B-A3B`), does a single-`bash` minimal
harness (`B_noedit`, `B`, `B_compute`) reduce inference compute per successful task relative to
a conventional multi-tool workflow harness (`A`) without sacrificing completion rate?

**Verdict:** **Partially supported — clear win on completion rate (+3.3 to +5.0 pp) and median latency (-13.3%), with stochastic mean variance at `temp = 0.2`.**

- **Completion rate:** Across 3 independent trials × 20 tasks (`temp = 0.2`, seeds `42–44`),
  minimal Bash harnesses solved **179/180 (99.4%)** combined (`B_noedit`: `59/60 = 98.3%`,
  `B`: `60/60 = 100.0%`, `B_compute`: `60/60 = 100.0%`), beating Conventional `A`'s
  **57/60 (95.0%)**. Conventional `A` failed `nav_03_large_tree_symbol` 3/3 times because its
  dedicated `search_files` wrapper truncated matches across a 45-file tree, whereas `bash`
  (`grep -rn`) solved it 9/9 times in ~2.4 s.
- **Compute per success:**
  - At the **median** task latency, `B_noedit` was **13.3% faster** than `A` (`3.20 s` vs `3.69 s`).
  - On **unclipped mean** `infer_s_per_success`, `A` (`4.525 s`), `B_compute` (`4.558 s`), and
    `B` (`4.651 s`) were statistically tied within ~2.8%, while `B_noedit` (`5.203 s`) was pulled
    up by one single 56.0-second multi-turn recovery episode on `fix_04_multi_module_trace`
    (Trial 3, passed). On total **wall time per success**, `B_compute` (`7.414 s`) and `B`
    (`7.499 s`) beat `A` (`7.546 s`) while delivering 100% pass rates.
- **Takeaway:** On capable models, adding multi-tool wrappers and workflow scaffolding does not
  improve reliability—in fact it introduces tool-wrapper failure modes (`nav_03`)—and single-trial
  evaluations (`temp = 0`) can hide heavy-tail multi-turn variance that 3-trial replication exposes.

---

## Hypothesis H2 — The Capability Threshold Across Model Tiers

**Question:** How does the tradeoff between minimal Bash (`B_noedit`) and structured multi-tool
scaffolding (`A`, `llama-agent`, `Ante v0.4.2`) vary across open-weight model capability tiers?

**Verdict:** **Strongly supported — a sharp agentic capability threshold separates 3.8B–8B models from 35B-A3B, and heavy scaffolding yields only marginal rescue below the threshold at steep compute cost.**

- **Sub-4B & non-tool-tuned 7B tier (`Phi-4-mini-instruct`, `Gemma-3-4B-IT`, `Mistral-7B-Instruct-v0.3`, `DeepSeek-R1-Distill-Qwen-7B`):**
  All four scored **0/60 (0.0%)** under both `A` and `B_noedit`. Their GGUF chat templates do not
  advertise native tool-calling schemas under upstream `libllama-common.so.1` (`supports_tools = false`),
  so they respond with markdown code blocks or `<think>` prose rather than invoking tools.
- **Borderline tool-capable 8B tier (`Meta-Llama-3.1-8B-Instruct`):**
  `Llama-3.1-8B` advertises native tool calling (`supports_tools = true`) and executes multi-turn
  tool calls, revealing a striking divergence:
  - Inside `rt`: Conventional `A` (dedicated `write_file`) solved **3/60 (5.0%)** (`tdd_02_interval_merge`
    3/3 times) at `344.94 s/success` (`1,034.8 s` total infer), while minimal Bash `B_noedit`
    scored **0/60 (0.0%)** (`75.2 s` total infer) due to shell-escaping and `<|python_tag|>` formatting errors.
  - Across external competitors on the exact same 20 tasks: `AntigmaLabs/ante` v0.4.2 (8,441-token
    prompt + dedicated Read/Write/Edit/Bash tools) solved **3/20 (15.0%)** at **`402.0 s`** total
    wall (**`134.0 s/success`**), beating both `rt` (`0/20`, `58.6 s`) and `gary149/llama-agent`
    (`0/20`, `219.5 s`, 1 timeout).
- **Capable MoE tier (`Qwen4-35B-A3B`):**
  Above the capability threshold, the direction **reverses completely**: minimal Bash achieves
  **98.3%–100.0%** completion in **4.56–5.20 s/success**, beating Conventional 4-tool scaffolding.
- **Takeaway:** Harness complexity acts as a weak crutch below the capability threshold (buying
  `5%–15%` completion at `6.9×–13.8×` higher compute cost) and as unnecessary friction above it.

---

## Hypothesis H3 — Runtime Application Overhead vs Direct `llama.cpp`

**Question:** Does `rt`'s Rust CLI + persistent stdio JSONL worker architecture add `< 5%`
overhead relative to direct `llama.cpp` inference?

**Verdict:** **Confirmed for IPC overhead (`0.63%–1.58%` across all 6 models); mixed (`-6.9%` to `+6.7%`) on raw decode throughput vs `llama-bench` on ultra-fast 3.8B–4B models.**

- Direct measured stdio JSONL IPC overhead across all 6 models is **2.57–3.63 ms per 64-token turn**,
  representing **`0.63%` (`Qwen4-35B`) to `1.58%` (`Phi-4-mini`)** of turn wall time—well below 5%.
- Comparing total decode `tok/s` against `llama-bench` (which runs inside a single C++ loop with
  zero token detokenization or UTF-8 streaming):
  - `Qwen4-35B-A3B`: `-6.93%` (`rt` 179.5 vs `llama-bench` 167.9 tok/s due to PLE page-cache behavior)
  - `DeepSeek-R1-Distill-Qwen-7B`: `+1.55%` (257.4 vs 261.5 tok/s)
  - `Meta-Llama-3.1-8B-Instruct`: `+3.30%` (242.9 vs 251.2 tok/s)
  - `Mistral-7B-Instruct-v0.3`: `+6.03%` (215.4 vs 229.2 tok/s)
  - `Gemma-3-4B-IT`: `+6.63%` (299.6 vs 320.9 tok/s)
  - `Phi-4-mini-instruct`: `+6.68%` (379.7 vs 406.8 tok/s — at 2.48 ms/tok, ~0.05 ms/tok per-token
    detokenization + JSONL flush accounts for ~2%–5% of wall time).

---

## Hypothesis H4 — Context Editing & Bounded Hybrid Checkpointing Under Genuine Memory Pressure

**Question:** Under a tight `-c 6144` context ceiling where naive reads overflow context, does
model-directed transcript editing (`Freehand`) or bounded state checkpointing (`CheckpointAware`)
improve net `infer_s_per_success` when all checkpoint save, retention, eviction, and restore
costs are billed?

**Verdict:** **Nuanced split — compute-aware visibility (`C_freehand_ordinary`) wins decisively (`100%` pass rate, `-10.5%` compute/success vs Conventional), while voluntary transcript editing remained `0` and always-on `CheckpointAware` was net negative (`+7.6%` slower due to `15.91 s` in unused saves).**

1. **Compute-aware telemetry without transcript rewrites won `-c 6144`:**
   - `C_freehand_ordinary` achieved **18/18 (100.0%)** at **`8.964 s/success`**, beating both
     `A_conventional` (`15/18 = 83.3%`, `10.017 s/success`, 2 `context_full`, 3 auto-compactions)
     and `B_noedit` (`15/18 = 83.3%`, `12.474 s/success`).
   - Crucially, `Qwen4-35B-A3B` performed **`0` voluntary edits** to `transcript.json` across all
     36 Freehand long-horizon runs—instead, seeing context pressure in the compute-aware footer
     caused it to filter shell outputs (`grep`, `python3`) proactively so context stayed compact!
2. **Always-on `CheckpointAware` is only economical when prefill is slow AND mid-history edits occur:**
   - On `E_freehand_ckpt` (`-c 6144`), `0` edits occurred, so saving checkpoints on every turn
     billed **`15.911 s` in unused saves + `0.896 s` restores (`10.9%` of total inference)**,
     degrading `infer_s_per_success` from `8.964 s` to `9.644 s` (`16/18 = 88.9%`).
   - On deterministic microbenchmarks (`context_postfix_native_cuda.json`), our fixed `NativeCudaEngine`
     proves exact hybrid state reconstruction **is** mathematically bit-exact (`0.00e0` max logit diff
     across 9/9 edit patterns) and delivers a **`10.6×` save-inclusive speedup** (`302.8 ms` vs `3,195.3 ms`)
     when prefill is slow (`~200 tok/s`). On fast `llama.cpp` prefill (`~8,900 tok/s`), however,
     saving 5 full hybrid states (`171–278 ms`) costs more than re-prefilling 630 tokens (`~90 ms`).
3. **Architectural decision:** `rt` defaults to **`OrdinaryPrefix` + `FreehandNoEdit`** (with
   `--meter compute-aware` and `--cache-policy checkpoint-aware` kept cleanly opt-in for long-context
   or research workloads).
