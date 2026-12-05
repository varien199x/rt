# JSONL Worker Protocol (`rt worker --jsonl`)

`rt worker` exposes a versioned, line-delimited JSON protocol over `stdin` / `stdout`
with resident model weights and zero HTTP server or network sockets.

All messages are single-line UTF-8 JSON objects carrying `"version": 1`.

---

## Startup Handshake (`stdout`)

Immediately after loading the GGUF model and discovering its chat template and capabilities,
the worker emits one `ready` event:

```json
{
  "version": 1,
  "type": "ready",
  "backend": "llama.cpp-ref",
  "model": "Meta-Llama-3.1-8B-Instruct",
  "architecture": "llama",
  "quant": "Q4_K_M",
  "supports_tools": true,
  "supports_thinking": false,
  "context_limit": 32768,
  "load_time_ms": 1420.5
}
```

---

## Requests (`stdin`)

### 1. `generate`

Generates a response from either `messages` (structured chat history) or a single `prompt` string.
The worker applies the model's GGUF chat template (or `--chat-template` override) with
anti-injection tokenization and reuses prefix/checkpoint inference state according to `--cache-policy`.

```json
{
  "request_id": "req-1",
  "type": "generate",
  "messages": [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "What is 2 + 2?"}
  ],
  "temperature": 0.0,
  "top_p": 0.95,
  "top_k": 20,
  "seed": 42,
  "max_tokens": 512
}
```

Shorthand single-turn form:

```json
{"request_id": "req-2", "type": "generate", "prompt": "Explain RAII in one sentence.", "max_tokens": 128}
```

### 2. `info`

Returns the active `EngineInfo` metadata and discovered model capabilities.

```json
{"request_id": "i-1", "type": "info"}
```

### 3. `reset`

Clears active KV/recurrent state and retained checkpoints without reloading model weights.

```json
{"request_id": "rst-1", "type": "reset"}
```

### 4. `checkpoint`

Saves a bounded inference-state checkpoint (active only when `--cache-policy checkpoint-aware`).

```json
{"request_id": "ck-1", "type": "checkpoint", "label": "turn_1"}
```

### 5. `shutdown`

Cleanly terminates the underlying `llama-ref-worker` subprocess and exits 0.

```json
{"type": "shutdown"}
```

---

## Streaming Events (`stdout`)

For each `generate` request, the worker emits:

1. **`start`**:
   ```json
   {"version": 1, "type": "start", "request_id": "req-1"}
   ```
2. **Zero or more `token` deltas**:
   ```json
   {"version": 1, "type": "token", "request_id": "req-1", "id": 19, "text": "4"}
   ```
3. **One terminal `done` (or `error`) message**:
   ```json
   {
     "version": 1,
     "type": "done",
     "request_id": "req-1",
     "finish_reason": "stop",
     "text": "4",
     "content": "4",
     "reasoning": "",
     "tool_calls": [],
     "reconcile": {
       "previous_tokens": 0,
       "current_tokens": 24,
       "common_prefix_tokens": 0,
       "restored_checkpoint_tokens": 0,
       "replayed_tokens": 24,
       "restore_ms": 0.0,
       "replay_ms": 8.4,
       "checkpoint_hit": false,
       "fresh_prefill": true
     },
     "metrics": {
       "backend": "llama.cpp-ref",
       "prompt_tokens": 24,
       "cached_prefix_tokens": 0,
       "replayed_tokens": 24,
       "newly_prefilled_tokens": 24,
       "generated_tokens": 1,
       "ttft_ms": 14.2,
       "prefill_ms": 8.4,
       "decode_ms": 5.8,
       "restore_ms": 0.0,
       "ipc_overhead_ms": 0.4,
       "prefill_tok_per_s": 2857.1,
       "decode_tok_per_s": 172.4,
       "inter_token_latencies_ms": [],
       "checkpoint_count": 0,
       "checkpoint_memory_bytes": 0,
       "vram_used_bytes": 5400000000,
       "vram_total_bytes": 34359738368,
       "ram_rss_bytes": 412000000
     }
   }
   ```

Error event format:

```json
{"version": 1, "type": "error", "request_id": "req-1", "error": "descriptive message"}
```
