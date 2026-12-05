# Limitations & Explicit Scope Boundaries (`rt` v0.1.0)

`rt` is intentionally minimal. Every unsupported capability, architectural tradeoff, and experimental caveat is documented explicitly below rather than hidden behind fallbacks or aspirational claims.

---

## 1. Distribution & Footprint Boundaries

- **Application executables vs complete distributions:** The `< 10 MB` cap applies strictly to the stripped application executables (`bin/rt-bin` + `bin/llama-ref-worker` = **5.27 MiB**, `5,528,568 bytes`). It does **not** include the required `llama.cpp`/`ggml` inference libraries (`91.28 MiB`, making the `lite` distribution `96.56 MiB` unpacked / `61.73 MiB` `.tar.gz`), the optional bundled NVIDIA CUDA 13.3 runtime (`546.20 MiB`, making `standalone` `642.76 MiB` unpacked / `453.13 MiB` `.tar.gz`), or external GGUF model weights (2.5–32.9 GB per model).
- **Target platform:** Release archives target Linux x86_64 with NVIDIA CUDA 13.x (compiled for Blackwell `sm_120` in the reference build; rebuild `llama.cpp` via `scripts/build_llamacpp.sh` with appropriate `CMAKE_CUDA_ARCHITECTURES` for older GPUs or CPU-only builds). macOS Metal, Vulkan, ROCm, and native Windows builds are not packaged in v0.1.0.
- **Host NVIDIA driver required:** Neither `lite` nor `standalone` bundles the host kernel driver (`libcuda.so.1`). In `lite`, the host must also expose compatible CUDA 13.x runtime libraries (`libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`); missing libraries are caught cleanly by the POSIX launcher preflight check with exit code `127`.

---

## 2. Model Compatibility & Tool-Calling Reality

- **Model-agnostic inference, capability-dependent agency:** `rt` delegates tokenization, chat templates, stop strings, and upstream tool-call parsing to `llama.cpp` (`libllama-common.so.1`). Any GGUF model supported by pinned `llama.cpp` (`e86f02bc`) can run ordinary generation (`rt run`, `rt chat`, `rt worker`).
- **Models without native tool calling:** Small or non-tool-tuned models (e.g., `Gemma-3-4B-IT`, `DeepSeek-R1-Distill-Qwen-7B`) do not advertise native tool schemas in their GGUF chat templates. `rt` detects `supports_tools = false` automatically, allows ordinary generation and chat, and does **not** fabricate fragile per-model regex shims.
- **Chat template overrides:** Models with missing or non-standard embedded templates require `--chat-template <name-or-file>`.
- **Text-only scope:** Multimodal encoders (`mmproj`), vision/audio inputs, image/video token embeddings, and Multi-Token Prediction (MTP) speculative decoding are unsupported and fail explicitly.

---

## 3. Experimental Native CUDA Backend (`--backend native-cuda`)

- **Qwen4-only scope:** The Rust-native CUDA backend supports only the `qwen4exp` hybrid architecture (40-layer Qwen4-35B-A3B and reduced synthetic checkpoints) and is retained strictly as an experimental research backend (`--backend native-cuda`). Production execution defaults to `--backend llama-ref`.
- **Throughput gap vs `llama.cpp`:** On 40-layer `Qwen4-35B-A3B-Q4_K_M`, `native-cuda` achieves `~191–205 tok/s` prefill and `~24–54 tok/s` decode because routed MoE and projections use unbatched GEMV kernels without Tensor-Core GEMM prefill batching or CUDA graphs.
- **Supported GGML quantizations (`native-cuda`):** Supports `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` on GPU and those plus `IQ4_NL` for host PLE/token embeddings. Other GGML quantizations fail explicitly on load.

---

## 4. Context Editing, Hybrid Checkpointing & Numerical Fidelity

- **Checkpointing economics are workload-dependent:** After fixing the exact-match branch-ordering defect in `native-cuda` and `llama-ref`, `native-cuda` achieves exact `0.00e0` max logit diff across all 9 context-edit microbenchmark cases and a **10.6× net speedup** (save-inclusive) on mid-history checkpoint-boundary edits (`302.8 ms` vs `3,195.3 ms`). On production `llama-ref`, however, prefill runs at `~8,900 tok/s` while saving 5 full hybrid state snapshots costs `171–278 ms`, making `CheckpointAware` slower than fresh prefill on short contexts (`~630` tokens). `rt` therefore defaults to `OrdinaryPrefix` and keeps checkpointing optional (`--cache-policy checkpoint-aware`).
- **Upstream `llama.cpp` `qwen4exp` state restore drift:** On 40-layer `Qwen4-35B-A3B`, upstream `llama.cpp`'s `llama_state_seq_set_data` introduces `4.1–6.4` max abs logit drift (`KL = 0.04–0.40`) relative to single-shot fresh prefill, whereas `native-cuda`'s FP32-activation checkpointing is bit-exact (`0.00e0`).
- **Voluntary transcript editing:** Under normal working contexts (`<= 32K`) and even under tight memory pressure (`-c 6144`), strong models using a single Bash tool frequently keep context compact via shell filtering (`grep`, `head`, `python3`) rather than rewriting `transcript.json`. All voluntary edit counts (including zero) are reported transparently in `docs/RESEARCH.md`.

---

## 5. Explicitly Out of Scope (Non-Goals)

- OpenAI-compatible HTTP server, REST daemon, or multi-user request scheduler
- Additional inference backends (vLLM, SGLang, ONNX, Ollama integration)
- Built-in MCP client/server runtime, vector databases, RAG pipelines, or multi-agent orchestration frameworks
- Browser UI, Electron wrapper, or cloud telemetry
