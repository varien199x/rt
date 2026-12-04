use crate::engine::{
    BackendKind, CachePolicy, CheckpointSummary, EngineInfo, GenerateResult, InferenceEngine,
    ReconcileReport, SamplingParams, TurnMetrics, query_gpu_memory, query_process_rss_bytes,
};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Persistent reference backend bridged directly to pinned `llama.cpp` (`e86f02bc`) via
/// `llama-ref-worker` over stdio JSONL (zero HTTP/localhost networking, resident weights).
pub struct LlamaRefEngine {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    info: EngineInfo,
    checkpoints: Vec<CheckpointSummary>,
    next_ckpt_id: u64,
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
        let t0 = Instant::now();
        let mut child = Command::new(worker_bin)
            .arg("-m")
            .arg(model_path)
            .arg("-c")
            .arg(ctx_size.to_string())
            .arg("-ngl")
            .arg(n_gpu_layers.to_string())
            .arg("--ckpt-budget-mb")
            .arg((checkpoint_budget_bytes / (1024 * 1024)).to_string())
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

        let mut engine = Self {
            child,
            stdin,
            stdout,
            info: EngineInfo {
                backend: BackendKind::LlamaRef,
                model_path: model_path.display().to_string(),
                quant: ready
                    .get("quant")
                    .and_then(Value::as_str)
                    .unwrap_or("Q4_K_M")
                    .to_string(),
                context_limit: ready
                    .get("ctx_size")
                    .and_then(Value::as_u64)
                    .unwrap_or(ctx_size as u64) as usize,
                load_time_ms,
                gpu_name,
                vram_total_bytes,
                vram_used_bytes,
                checkpoint_budget_bytes,
                cache_policy,
            },
            checkpoints: Vec::new(),
            next_ckpt_id: 1,
        };
        engine.set_cache_policy(cache_policy);
        Ok(engine)
    }

    pub fn default_worker_path() -> PathBuf {
        if let Ok(p) = std::env::var("QWEN4_LLAMA_REF_WORKER") {
            return PathBuf::from(p);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let cand = dir.join("llama-ref-worker");
                if cand.is_file() {
                    return cand;
                }
            }
        }
        PathBuf::from("/home/b4ph/bin/llama-ref-worker")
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

    /// Reference tokenization via pinned llama.cpp for exact tokenization agreement tests.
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
}

impl Drop for LlamaRefEngine {
    fn drop(&mut self) {
        let _ = self.send_cmd(&json!({"cmd": "shutdown"}));
        let _ = self.child.wait();
    }
}

impl InferenceEngine for LlamaRefEngine {
    fn info(&self) -> EngineInfo {
        self.info.clone()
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
