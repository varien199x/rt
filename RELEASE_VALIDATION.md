# Release Validation Report (`rt` v0.1.0)

This report records every automated test, clean-environment acceptance gate, footprint check,
cross-model invariance check, and security/licensing audit verified prior to tagging `v0.1.0`.

---

## 1. Automated Unit, CUDA Kernel, Differential & Sandbox Tests

Command: `cargo test --workspace --features cuda` — **16/16 PASSED, 0 FAILED** (1 ignored 35B diagnostic).

- `qwen4-core` unit tests (4/4): prose-vs-tool-call rejection, Qwen4 reasoning/tool parsing, malformed tool rejection, IQ4_NL codebook dequantization.
- `qwen4-core` CUDA kernel verification (2/2): GPU Q8_0 / Q4_K GEMV vs CPU reference; Hyper-Connections + Gated DeltaNet recurrence exact CPU parity.
- `qwen4-core` reduced-model differential suite (1/1): F32 & Q4_K_M long-sequence decode, MoE routing, and repeated context edits vs pinned `llama.cpp`.
- `qwen4-core` 248K tokenizer parity (3/3): exact token-for-token match against both official Hugging Face `Qwen/Qwen4-35B-A3B` `tokenizer.json` and pinned `llama.cpp`, plus anti-injection and PLE n-gram continuity.
- `qwen4-agent` session, harness, bash & sandbox isolation (5/5): malformed JSON rollback, transactional `transcript.json` edits, process-group timeout reaping, revision restore, and independent `bubblewrap` (`bwrap`) filesystem/network/PID isolation.
- `qwen4-cli` `doctor` `ldd` parser unit test (1/1).

---

## 2. Clean-Environment Acceptance Gates (`G1–G10`)

Executed from packaged `rt-lite` (`96.56 MiB`) and `rt-standalone` (`642.76 MiB`) directories with
minimal `PATH=/usr/local/bin:/usr/bin:/bin` and zero `LD_LIBRARY_PATH` (`results/v0.1.0/acceptance_tests.json`):

| Gate | Description | Result | Evidence |
|---|---|---|---|
| **G1** | `rt doctor --json` on both `lite` and `standalone` | **PASS** | All `libllama`/`libggml` bundled; `lite` resolves host CUDA, `standalone` resolves `$ORIGIN/../lib`; detects `NVIDIA GeForce RTX 5090` |
| **G2** | Missing CUDA preflight (`bwrap` hiding `/usr/local/cuda-13.3` + `ld.so.cache`) | **PASS** | POSIX `rt` launcher exits `127` with actionable diagnostic naming missing CUDA `.so` files |
| **G3** | Local model discovery & alias resolution (`rt models`, `rt inspect qwen4`) | **PASS** | Discovers all 6 downloaded GGUFs; resolves short aliases cleanly |
| **G4** | Offline inference (`bwrap --unshare-net`) | **PASS** | Exact response (`56`) with zero network namespace access |
| **G5** | Persistent multi-request JSONL worker (`rt worker --jsonl`) | **PASS** | Single load (`3.30 s`), 2 sequential requests (`587 ms`, `140 ms`) with resident weights |
| **G6** | Explicit `--chat-template chatml` override | **PASS** | Formats and generates cleanly without embedded template dependency |
| **G7** | Hugging Face acquisition & SHA-256 verification (`rt pull`) | **PASS** | Verified `ggml-org/gemma-3-4b-it-GGUF --quant Q4_K_M` (`sha256=882e8d2db44d`, `skipped_existing=true`, GGUF metadata + VRAM summary) |
| **G8** | End-to-end sandboxed Bash agent + session persistence (`rt agent`) | **PASS** | Verified tool execution, file creation, and session artifacts (`transcript.json`, `events.jsonl`, `metrics.jsonl`) |
| **G9** | Zero leaked `llama-ref-worker` background processes after exit | **PASS** | Verified zero residual workers |
| **G10** | Backward-compatible `qwen4-rt -> rt` symlink | **PASS** | Resolves `ROOT` through symlink and executes `bin/rt-bin` cleanly |

---

## 3. Binary Footprint & Cross-Model SHA-256 Invariance

- **Combined stripped application executables:** `bin/rt-bin` (`5,182,624 B`) + `bin/llama-ref-worker` (`346,488 B`) = **`5,529,112 B` (`5.273 MiB`)**, strictly below the `10,000,000 B` cap (`results/v0.1.0/footprint_lite.json`).
- **Unchanged binary verification across all 6 model families** (`results/v0.1.0/cross_model_matrix.json`):
  - `bin/rt-bin` before == after: `891ca515adaffe229ad2a720d787ca8052789b88c431ac0a68225af69b05023a`
  - `bin/llama-ref-worker` before == after: `dd2bc5e97b8d7282a9e034ebe891aa0dd0827a3116bcc1f706adddb5d5fbbf2b`

---

## 4. Security, Secret, PII & License Compliance Audit

- **Secrets & PII scan:** Automated scan across all tracked source files, scripts, docs, and `results/v0.1.0/` confirmed **0 leaked tokens, private keys, or personal host paths**.
- **Licensing:** Root `LICENSE` (MIT) and `THIRD_PARTY_NOTICES` (covering `llama.cpp` MIT, NVIDIA CUDA Toolkit EULA Attachment A redistributable runtime clauses for `standalone`, Microsoft Research Freehand attribution, Rust crates, and model checkpoint licenses) are included in both the repository root and inside both release `.tar.gz` archives.
- **Preserved history:** Commits `30affc8..e17a60e` and historical artifact directories `results/35b_final/`, `results/dist_default/`, and `results/dist_profiles/` remain completely unmodified.
