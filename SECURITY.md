# Security & Threat Model

## Scope

`rt` is a local inference runtime and Bash-capable agent harness. It intentionally executes
model-generated shell commands in agent mode (`rt agent` / TUI Agent mode). Understanding and
enforcing execution boundaries is therefore a first-class design requirement.

## Trust Boundaries

1. **No Network Server or Listening Sockets**
   - `rt` runs zero HTTP servers, zero REST gateways, and binds zero TCP/UDP ports.
   - Communication between `rt-bin` and `llama-ref-worker` occurs strictly over private stdin/stdout pipes.
   - After local model acquisition (`rt pull`), inference and agent execution run 100% offline.

2. **Agent Sandbox Isolation (`bwrap`)**
   - In evaluation and isolated agent runs (`QWEN4_SANDBOX=bwrap`, default in `evals/agent_suite.py` and `evals/long_horizon_pressure.py`), every Bash tool invocation executes inside a Linux `bubblewrap` (`bwrap`) namespace:
     - Read-only root filesystem (`--ro-bind / /`) with writable access restricted to the task workspace and active `transcript.json` (when Freehand editing is enabled).
     - Network disabled (`--unshare-net`).
     - PID namespace isolation (`--unshare-pid --die-with-parent`).
     - Process-group (`setsid` / `-pgid`) timeout and cancellation reaping so runaway child processes do not survive turn cancellation or timeouts.
   - Session execution traces (`events.jsonl`, `metrics.jsonl`) and evaluation validators are kept outside the writable workspace so the model cannot tamper with evaluation metrics.
   - When running interactive `rt agent --workspace .` without `bwrap`, shell commands run with the invoking user's permissions inside the target workspace — treat interactive agent mode like giving a local shell to an automated script.

3. **Prompt & Special-Token Anti-Injection**
   - User messages and tool outputs are tokenized with `parse_special = false` via `llama.cpp`'s `common_chat_prompt` part boundaries (`is_input = true`), preventing untrusted file contents or shell outputs containing `<|im_end|>`, `<|eot_id|>`, or `<tool_call>` markers from forging control tokens.

4. **Model Acquisition Integrity (`rt pull`)**
   - Downloads verify file size and cryptographic SHA-256 digests against Hugging Face LFS `oid` metadata before marking a checkpoint ready.
   - Optional `HF_TOKEN` environment variables are passed for gated repository access without logging credentials to stdout/stderr or session files.
   - GGUF files are untrusted binary inputs; `rt` relies on `llama.cpp` GGUF bounds checking and never executes arbitrary code from checkpoints (no pickle/Python model loading).

5. **Transactional Context Editing (`Freehand` Mode)**
   - External edits to `transcript.json` are schema-validated before commit. Malformed JSON or invalid message structures are rejected atomically, preserving the last valid transcript revision.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on this repository rather than opening a public issue.
