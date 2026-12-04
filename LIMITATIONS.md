# Documented Limitations & Experimental Validation Status

In accordance with PRD Sections 4, 15, and 17, every unsupported capability and unmeasured production claim is documented explicitly below.

## 1. Production 40-Layer `Qwen4-35B-A3B` Experimental Validation (NOT YET COMPLETE)
- **Implementation milestone:** Reached and frozen (`git` committed).
- **Experimental validation milestone:** **Not yet reached.**
- **Current artifact state:** Shard 1 (`Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, 10.9 MB) and all 8 pinned tokenizer/config artifacts from `Qwen/Qwen4-35B-A3B` (`849378c8`) are present and verified locally. Shards 2 (27.99 GB) and 3 (4.90 GB) stalled under Hugging Face's 30-day account egress quota throttle.
- **Not yet empirically measured on production 40-layer `Qwen4-35B-A3B-Q4_K_M`:**
  1. Full 40-layer numerical fidelity against pinned `llama.cpp` (`e86f02bc`) and 248K tokenizer parity via `llama-ref-worker` (requires all 3 split shards on disk).
  2. Actual production TTFT, prefill throughput, decode throughput, p50/p95 ITL, host RAM RSS, and 32 GB RTX 5090 VRAM residency across `128..32768` tokens.
  3. Full 40-layer context reconstruction invariance and `66.16 MiB` checkpoint restore latency.
  4. Controlled Freehand, `FreehandNoEdit`, `Conventional`, `OrdinaryPrefix`, `CheckpointAware`, and compute-aware meter ablations (`Conditions A–F`).
  5. Primary research metric: total inference compute time per successfully completed agent task across the 20-task suite.
- **Reduced-model caveat:** All differential fidelity, context-edit speedup (`15.4×–20.0×` on late-history backward edits, `0.93×` parity on pure appends), and throughput figures in [README.md](README.md) were measured on a **reduced 4-layer `qwen4exp` test model** (in both `F32` and `Q4_K_M`). They establish implementation correctness and synchronization integrity only, NOT production 35B speed or agent effectiveness.
- **Turnkey production validation command:** Once Shards 2 & 3 are placed in `~/models/Qwen4-35B-A3B-GGUF/`, run:
  ```bash
  bash scripts/run_full_35b_eval.sh
  ```

## 2. Quantization Precision Note Observed During Reduced `Q4_K_M` Testing
- `NativeCudaEngine` dequantizes quantized weights (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q5_0`, `Q4_0`) directly against FP32 activations, whereas `llama.cpp` quantizes activations to 8-bit (`Q8_1` on GPU / `Q8_K` on CPU). On untrained random Gaussian weights (where logit margins between competing experts/tokens are `~0.005`), that `~7e-3` RMSE difference can occasionally flip a discrete top-K MoE router tie (observed on 1 of 7 random seeds in `reduced-Q4_K_M` testing). Production 40-layer `Qwen4-35B-A3B` logit fidelity and greedy agreement must be measured directly on the trained weights once Shards 2 & 3 arrive.

## 3. Unsupported Qwen4 Model Capabilities (Explicitly Deferred)
- **Multimodal inputs (vision / video / audio):** Text-only inference is implemented. Image/video encoder tensors (`mmproj`), 3D M-RoPE spatial/temporal positions (`y`/`x` distinct from `t`), and image-token embeddings are unsupported and fail explicitly.
- **MTP (Multi-Token Prediction) speculative decoding:** MTP tensors are accounted for in `qwen4-rt inspect`, but native speculative decoding is deferred until full 35B autoregressive profiling establishes whether MTP improves local decode throughput.
- **Higher-precision BF16/F16 full-35B checkpoint comparison:** A full BF16 `Qwen4-35B-A3B` checkpoint totals **~111 GB** (~70 GB for the ~35B main trunk & MoE weights plus ~41 GB for the 20.48B-parameter `160M × 128` PLE n-gram table), exceeding 32 GB VRAM without heavy host offloading; differential fidelity targets the verified `Q4_K_M` GGUF against pinned `llama.cpp` (`e86f02bc`).
- **Unsupported quantization types:** `NativeCudaEngine` supports `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` on GPU and those plus `IQ4_NL` for host PLE/token embeddings. Any other GGML quant type fails explicitly on load (`weights.rs` / `ple.rs`) with no silent substitution.

## 4. Explicitly Deferred Product Scope
- Non-Qwen4 model architectures
- Generalized CPU-only inference backend (non-CUDA build supports CLI/agent/session/`llama-ref` only)
- WASM, distributed multi-GPU serving, multi-user batching, OpenAI-compatible HTTP server
- CUDA graph capture (deferred until real 35B decode profiling establishes launch overhead)
- Plugin ecosystems, MCP servers, vector databases, sub-agent orchestration, web UI
