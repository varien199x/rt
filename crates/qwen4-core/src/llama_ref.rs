use crate::chat::{
    ChatMessage, ParsedAssistantOutput, ReasoningEffort, Role, ToolCall, ToolSchema,
};
use crate::engine::{
    BackendKind, CachePolicy, CheckpointSummary, EngineInfo, FormattedPrompt, GenerateResult,
    InferenceEngine, ReconcileReport, SamplingParams, TurnMetrics, query_gpu_memory,
    query_process_rss_bytes,
};
use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Persistent model-agnostic inference backend bridged directly to pinned `llama.cpp` (`e86f02bc`)
/// via `llama-ref-worker` over stdio JSONL (zero HTTP/localhost networking, resident weights).
pub struct LlamaRefEngine {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    info: EngineInfo,
    checkpoints: Vec<CheckpointSummary>,
    next_ckpt_id: u64,
    active_stops: Vec<String>,
}

impl LlamaRefEngine {
    pub fn spawn(
        worker_bin: &Path,
        model_path: &Path,
        ctx_size: usize,
        n_gpu_layers: i32,
        cache_policy: CachePolicy,
        checkpoint_budget_bytes: u64,
    ) -> Result<Self> {
        Self::spawn_with_options(
            worker_bin,
            model_path,
            ctx_size,
            n_gpu_layers,
            cache_policy,
            checkpoint_budget_bytes,
            None,
        )
    }

    pub fn spawn_with_options(
        worker_bin: &Path,
        model_path: &Path,
        ctx_size: usize,
        n_gpu_layers: i32,
        cache_policy: CachePolicy,
        checkpoint_budget_bytes: u64,
        chat_template_override: Option<&str>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let mut cmd = Command::new(worker_bin);
        cmd.arg("-m")
            .arg(model_path)
            .arg("-c")
            .arg(ctx_size.to_string())
            .arg("-ngl")
            .arg(n_gpu_layers.to_string())
            .arg("--ckpt-budget-mb")
            .arg((checkpoint_budget_bytes / (1024 * 1024)).to_string());
        if let Some(tmpl) = chat_template_override {
            if !tmpl.is_empty() {
                cmd.arg("--chat-template").arg(tmpl);
            }
        }
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("failed to spawn {}", worker_bin.display()))?;

        let stdin = BufWriter::new(child.stdin.take().context("missing worker stdin")?);
        let mut stdout = BufReader::new(child.stdout.take().context("missing worker stdout")?);

        let mut ready_line = String::new();
        stdout
            .read_line(&mut ready_line)
            .context("failed reading ready message from llama-ref-worker")?;
        if ready_line.is_empty() {
            bail!("llama-ref-worker exited before sending ready handshake");
        }
        let ready: Value = serde_json::from_str(&ready_line)
            .with_context(|| format!("invalid ready json from llama-ref-worker: {ready_line}"))?;
        if ready.get("type").and_then(Value::as_str) != Some("ready") {
            bail!("unexpected handshake from llama-ref-worker: {ready_line}");
        }

        let load_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (gpu_name, vram_used_bytes, vram_total_bytes) = query_gpu_memory();

        let fallback_name = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();

        let mut engine = Self {
            child,
            stdin,
            stdout,
            info: EngineInfo {
                backend: BackendKind::LlamaRef,
                model_path: model_path.display().to_string(),
                model_name: ready
                    .get("model_name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&fallback_name)
                    .to_string(),
                architecture: ready
                    .get("architecture")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown")
                    .to_string(),
                quant: ready
                    .get("quant")
                    .and_then(Value::as_str)
                    .unwrap_or("GGUF")
                    .to_string(),
                context_limit: ready
                    .get("ctx_size")
                    .and_then(Value::as_u64)
                    .unwrap_or(ctx_size as u64) as usize,
                n_ctx_train: ready
                    .get("n_ctx_train")
                    .and_then(Value::as_u64)
                    .unwrap_or(ctx_size as u64) as usize,
                has_chat_template: ready
                    .get("has_chat_template")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                supports_tools: ready
                    .get("supports_tools")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                supports_thinking: ready
                    .get("supports_thinking")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                supports_system_role: ready
                    .get("supports_system_role")
                    .and_then(Value::as_bool)
                    .unwrap_or(true),
                load_time_ms,
                gpu_name,
                vram_total_bytes,
                vram_used_bytes,
                checkpoint_budget_bytes,
                cache_policy,
            },
            checkpoints: Vec::new(),
            next_ckpt_id: 1,
            active_stops: Vec::new(),
        };
        engine.set_cache_policy(cache_policy);
        Ok(engine)
    }

    pub fn default_worker_path() -> PathBuf {
        for var in ["RT_LLAMA_REF_WORKER", "QWEN4_LLAMA_REF_WORKER"] {
            if let Ok(p) = std::env::var(var) {
                if !p.is_empty() {
                    return PathBuf::from(p);
                }
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let cand = dir.join("llama-ref-worker");
                if cand.is_file() {
                    return cand;
                }
                if let Some(parent) = dir.parent() {
                    let cand2 = parent.join("llama-ref-worker");
                    if cand2.is_file() {
                        return cand2;
                    }
                    let cand3 = parent.join("bin").join("llama-ref-worker");
                    if cand3.is_file() {
                        return cand3;
                    }
                }
            }
        }
        if let Some(home) = std::env::var_os("HOME") {
            let cand = PathBuf::from(home).join("bin").join("llama-ref-worker");
            if cand.is_file() {
                return cand;
            }
        }
        PathBuf::from("llama-ref-worker")
    }

    fn send_cmd(&mut self, val: &Value) -> Result<()> {
        serde_json::to_writer(&mut self.stdin, val)?;
        self.stdin.write_all(b"\n")?;
        self.stdin.flush()?;
        Ok(())
    }

    fn read_msg(&mut self) -> Result<Value> {
        let mut line = String::new();
        let n = self.stdout.read_line(&mut line)?;
        if n == 0 {
            bail!("llama-ref-worker closed stdout unexpectedly");
        }
        serde_json::from_str(&line)
            .with_context(|| format!("invalid json from llama-ref-worker: {line}"))
    }

    /// Reference tokenization via pinned llama.cpp.
    pub fn ref_tokenize(&mut self, text: &str, parse_special: bool) -> Result<Vec<u32>> {
        self.send_cmd(&json!({
            "cmd": "tokenize",
            "text": text,
            "parse_special": parse_special
        }))?;
        let resp = self.read_msg()?;
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            bail!("llama-ref tokenize error: {err}");
        }
        let ids: Vec<u32> = serde_json::from_value(resp["tokens"].clone())?;
        Ok(ids)
    }

    pub fn detokenize(&mut self, tokens: &[u32]) -> Result<String> {
        self.send_cmd(&json!({
            "cmd": "detokenize",
            "tokens": tokens,
        }))?;
        let resp = self.read_msg()?;
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            bail!("llama-ref detokenize error: {err}");
        }
        Ok(resp
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string())
    }
}

impl Drop for LlamaRefEngine {
    fn drop(&mut self) {
        let _ = self.send_cmd(&json!({"cmd": "shutdown"}));
        let _ = self.child.wait();
    }
}

fn role_str(role: &Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::Developer => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

impl InferenceEngine for LlamaRefEngine {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn tokenize_text(&mut self, text: &str, parse_special: bool) -> Result<Option<Vec<u32>>> {
        Ok(Some(self.ref_tokenize(text, parse_special)?))
    }

    fn format_chat(
        &mut self,
        messages: &[ChatMessage],
        tools: &[ToolSchema],
        effort: ReasoningEffort,
        preserve_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<Option<FormattedPrompt>> {
        let last_user_idx = messages
            .iter()
            .rposition(|m| m.role == Role::User)
            .map(|i| i as isize)
            .unwrap_or(-1);

        let msgs_json: Vec<Value> = messages
            .iter()
            .enumerate()
            .map(|(idx, m)| {
                let reasoning = if !preserve_thinking && (idx as isize) < last_user_idx {
                    None
                } else {
                    m.reasoning_content.as_deref()
                };
                let tcs: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        json!({
                            "id": tc.id.clone().unwrap_or_default(),
                            "name": tc.name,
                            "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                        })
                    })
                    .collect();
                let mut obj = Map::new();
                obj.insert("role".into(), json!(role_str(&m.role)));
                obj.insert("content".into(), json!(m.content));
                if let Some(r) = reasoning {
                    if !r.is_empty() {
                        obj.insert("reasoning_content".into(), json!(r));
                    }
                }
                if !tcs.is_empty() {
                    obj.insert("tool_calls".into(), Value::Array(tcs));
                }
                if let Some(id) = &m.tool_call_id {
                    obj.insert("tool_call_id".into(), json!(id));
                }
                Value::Object(obj)
            })
            .collect();

        let tools_json: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                })
            })
            .collect();

        self.send_cmd(&json!({
            "cmd": "format_chat",
            "messages": msgs_json,
            "tools": tools_json,
            "reasoning_effort": effort.as_str(),
            "enable_thinking": effort != ReasoningEffort::Off,
            "add_generation_prompt": add_generation_prompt,
        }))?;

        let resp = self.read_msg()?;
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            bail!("llama-ref format_chat error: {err}");
        }
        let tokens: Vec<u32> = serde_json::from_value(resp["tokens"].clone())?;
        let additional_stops: Vec<String> = resp
            .get("additional_stops")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let format_name = resp
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or("content-only")
            .to_string();
        if add_generation_prompt {
            self.active_stops = additional_stops.clone();
        }
        Ok(Some(FormattedPrompt {
            tokens,
            additional_stops,
            format_name,
        }))
    }

    fn parse_chat_output(
        &mut self,
        raw: &str,
        token_ids: &[u32],
        _effort: ReasoningEffort,
    ) -> Result<Option<ParsedAssistantOutput>> {
        self.send_cmd(&json!({
            "cmd": "parse_chat",
            "text": raw,
            "token_ids": token_ids,
        }))?;
        let resp = self.read_msg()?;
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            bail!("llama-ref parse_chat error: {err}");
        }
        let content = resp
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let reasoning = resp
            .get("reasoning")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut tool_calls = Vec::new();
        if let Some(arr) = resp.get("tool_calls").and_then(Value::as_array) {
            for item in arr {
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let id = item
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string());
                let arguments = match item.get("arguments") {
                    Some(Value::Object(map)) => map.clone(),
                    Some(Value::String(s)) => {
                        let parsed: Value = serde_json::from_str(s).with_context(|| {
                            format!("malformed tool call JSON arguments for `{name}`: {s}")
                        })?;
                        match parsed {
                            Value::Object(map) => map,
                            other => {
                                bail!("tool call `{name}` arguments must be JSON object, got {other}")
                            }
                        }
                    }
                    Some(Value::Null) | None => Map::new(),
                    Some(other) => {
                        bail!("tool call `{name}` arguments must be JSON object, got {other}")
                    }
                };
                if !name.is_empty() {
                    tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
            }
        }
        Ok(Some(ParsedAssistantOutput {
            reasoning,
            content,
            tool_calls,
            raw: raw.to_string(),
        }))
    }

    fn set_stop_strings(&mut self, stops: Vec<String>) {
        self.active_stops = stops;
    }

    fn reconcile_and_prefill(&mut self, tokens: &[u32]) -> Result<ReconcileReport> {
        self.send_cmd(&json!({
            "cmd": "prefill",
            "tokens": tokens,
            "policy": self.info.cache_policy,
        }))?;
        let resp = self.read_msg()?;
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            bail!("llama-ref prefill error: {err}");
        }
        Ok(serde_json::from_value(resp["reconcile"].clone())?)
    }

    fn generate(
        &mut self,
        tokens: &[u32],
        sampling: &SamplingParams,
        cancel: &Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, &str),
    ) -> Result<GenerateResult> {
        let t_call0 = Instant::now();
        self.send_cmd(&json!({
            "cmd": "generate",
            "tokens": tokens,
            "policy": self.info.cache_policy,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
            "seed": sampling.seed,
            "max_tokens": sampling.max_tokens,
            "stops": self.active_stops,
        }))?;

        let mut gen_ids = Vec::new();
        let mut full_text = String::new();
        let mut cancel_sent = false;

        loop {
            if cancel.load(Ordering::Relaxed) && !cancel_sent {
                let _ = self.send_cmd(&json!({"cmd": "cancel"}));
                cancel_sent = true;
            }
            let msg = self.read_msg()?;
            match msg.get("type").and_then(Value::as_str) {
                Some("token") => {
                    let id = msg["id"].as_u64().unwrap_or(0) as u32;
                    let piece = msg["text"].as_str().unwrap_or("");
                    gen_ids.push(id);
                    full_text.push_str(piece);
                    on_token(id, piece);
                }
                Some("done") => {
                    let outer_wall_ms = t_call0.elapsed().as_secs_f64() * 1000.0;
                    let reconcile: ReconcileReport =
                        serde_json::from_value(msg["reconcile"].clone())?;
                    let mut metrics: TurnMetrics =
                        serde_json::from_value(msg["metrics"].clone())?;
                    metrics.backend = BackendKind::LlamaRef.label().to_string();
                    let pure_compute_ms =
                        metrics.prefill_ms + metrics.decode_ms + metrics.restore_ms;
                    metrics.ipc_overhead_ms =
                        (outer_wall_ms - pure_compute_ms).max(metrics.ipc_overhead_ms);
                    let (_, vram_used, vram_total) = query_gpu_memory();
                    metrics.vram_used_bytes = vram_used;
                    metrics.vram_total_bytes = vram_total;
                    // Preserve worker RSS reported from inside llama-ref-worker and add parent CLI RSS
                    metrics.ram_rss_bytes =
                        metrics.ram_rss_bytes.saturating_add(query_process_rss_bytes());
                    let finish_reason = msg
                        .get("finish_reason")
                        .and_then(Value::as_str)
                        .unwrap_or("stop")
                        .to_string();
                    if let Some(trimmed) = msg.get("text").and_then(Value::as_str) {
                        full_text = trimmed.to_string();
                    }
                    return Ok(GenerateResult {
                        generated_token_ids: gen_ids,
                        text: full_text,
                        finish_reason,
                        reconcile,
                        metrics,
                    });
                }
                Some("error") => {
                    bail!(
                        "llama-ref generate error: {}",
                        msg.get("error").and_then(Value::as_str).unwrap_or("unknown")
                    );
                }
                other => bail!("unexpected message from llama-ref-worker: {other:?}"),
            }
        }
    }

    fn eval_logits(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, ReconcileReport)> {
        self.send_cmd(&json!({
            "cmd": "eval_logits",
            "tokens": tokens,
            "policy": self.info.cache_policy,
        }))?;
        let resp = self.read_msg()?;
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            bail!("llama-ref eval_logits error: {err}");
        }
        let reconcile: ReconcileReport = serde_json::from_value(resp["reconcile"].clone())?;
        let logits_path = resp["logits_bin_path"]
            .as_str()
            .context("missing logits_bin_path in llama-ref response")?;
        let raw = std::fs::read(logits_path)?;
        let _ = std::fs::remove_file(logits_path);
        if raw.len() % 4 != 0 {
            bail!("invalid float32 logits byte length {}", raw.len());
        }
        let mut logits = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            logits.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok((logits, reconcile))
    }

    fn save_checkpoint(&mut self, label: &str) -> Result<Option<CheckpointSummary>> {
        if self.info.cache_policy != CachePolicy::CheckpointAware {
            return Ok(None);
        }
        let id = self.next_ckpt_id;
        self.next_ckpt_id += 1;
        self.send_cmd(&json!({
            "cmd": "save_checkpoint",
            "id": id,
            "label": label,
        }))?;
        let resp = self.read_msg()?;
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            bail!("llama-ref save_checkpoint error: {err}");
        }
        if resp["saved"].as_bool() == Some(true) {
            let summary = CheckpointSummary {
                id,
                token_len: resp["token_len"].as_u64().unwrap_or(0) as usize,
                bytes: resp["bytes"].as_u64().unwrap_or(0),
                label: label.to_string(),
                save_ms: resp["save_ms"].as_f64().unwrap_or(0.0),
                evicted_count: resp["evicted_count"].as_u64().unwrap_or(0) as usize,
                evicted_bytes: resp["evicted_bytes"].as_u64().unwrap_or(0),
            };
            self.checkpoints.push(summary.clone());
            // Keep list synced with worker evictions
            if let Some(ids) = resp.get("retained_ids").and_then(Value::as_array) {
                let keep: Vec<u64> = ids.iter().filter_map(Value::as_u64).collect();
                self.checkpoints.retain(|c| keep.contains(&c.id));
            }
            Ok(Some(summary))
        } else {
            Ok(None)
        }
    }

    fn list_checkpoints(&self) -> Vec<CheckpointSummary> {
        self.checkpoints.clone()
    }

    fn reset_state(&mut self) -> Result<()> {
        self.send_cmd(&json!({"cmd": "reset"}))?;
        let resp = self.read_msg()?;
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            bail!("llama-ref reset error: {err}");
        }
        self.checkpoints.clear();
        Ok(())
    }

    fn set_cache_policy(&mut self, policy: CachePolicy) {
        self.info.cache_policy = policy;
        let _ = self.send_cmd(&json!({"cmd": "set_policy", "policy": policy}));
        let _ = self.read_msg();
    }
}
