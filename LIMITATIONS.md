# Documented Limitations & Unsupported Capabilities

In accordance with PRD Section 4 and Section 17, every unsupported or not-yet-measured capability is listed explicitly below.

## 1. Full 35B Checkpoint Verification Pending External Download Completion
- **Status:** Shard 1 (`Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, 10.9 MB) and all 8 pinned tokenizer/config artifacts from `Qwen/Qwen4-35B-A3B` (`849378c8`) are downloaded and verified locally.
- **Blocker:** Shards 2 (27.99 GB) and 3 (4.90 GB) from `ggml-org/Qwen4-35B-A3B-GGUF` stalled at 5.3 GB after Hugging Face emitted a 30-day account egress quota warning (`"You have used a large amount of egress over the last 30 days... your downloads will be throttled or blocked"`).
- **What is NOT yet empirically measured:** End-to-end 40-layer `Qwen4-35B-A3B-Q4_K_M` logits parity, 32K-context RTX 5090 VRAM residency & throughput (`qwen4-rt bench`), and the 6-condition (`A–F`) 20-task Freehand agent evaluation (`evals/agent_suite.py`) on the full 35B weights.
- **How to run immediately once Shards 2 & 3 finish downloading:**
  1. `bash scripts/download_model.sh` (verifies exact sizes and SHA-256 hashes of all 3 shards)
  2. `qwen4-rt inspect ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --json`
  3. `qwen4-rt eval --suite fidelity --out results/fidelity_35b.json`
  4. `qwen4-rt eval --suite context --backend native-cuda --out results/context_native_35b.json`
  5. `qwen4-rt bench --backend native-cuda --json --prompt-lens 128,512,2048,8192,32768 --gen-tokens 64 > results/bench_native_35b.json`
  6. `qwen4-rt bench --backend llama-ref --json --prompt-lens 128,512,2048,8192,32768 --gen-tokens 64 > results/bench_ref_35b.json`
  7. `python3 evals/agent_suite.py --model ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --conditions A,B,B_noedit,C,D,E,F --out results/agent_suite_35b.json`

## 2. Unsupported Qwen4 Model Capabilities (Explicitly Deferred)
- **Multimodal inputs (vision / video / audio):** Text-only inference is implemented. Image/video encoder tensors (`mmproj`), 3D M-RoPE spatial/temporal positions (`y`/`x` distinct from `t`), and image-token PLE resets for actual image embeddings are unsupported and fail explicitly rather than silently substituting text embeddings.
- **MTP (Multi-Token Prediction) speculative decoding:** MTP block weights (layer 40+) are accounted for in `qwen4-rt inspect`, but native speculative decoding is deferred until full 35B autoregressive profiling establishes whether MTP improves local decode throughput.
- **Higher-precision BF16/F16 full-35B checkpoint comparison:** A full BF16 `Qwen4-35B-A3B` (~70 GB) does not fit in 32 GB VRAM without heavy host offloading; differential fidelity targets the verified `Q4_K_M` GGUF against pinned `llama.cpp` (`e86f02bc`).
- **Additional GGML quantization types:** `NativeCudaEngine` supports `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` on GPU and `F32`/`F16`/`BF16`/`Q8_0`/`IQ4_NL` for host PLE/token embeddings. Other exotic quants (`IQ2_*`, `IQ3_*`, `TQ*`) fail explicitly on load rather than silently approximating.

## 3. Explicitly Deferred Product Scope
- Non-Qwen4 model architectures
- Generalized CPU-only inference backend (CPU build supports CLI/agent/session/`llama-ref` only; native inference requires `--features cuda`)
- WASM, distributed multi-GPU serving, multi-user batching, OpenAI-compatible HTTP server
- CUDA graph capture (deferred until real 35B decode profiling confirms kernel launch overhead is material)
- Plugin ecosystems, MCP servers, vector databases, sub-agent orchestration, web UI
