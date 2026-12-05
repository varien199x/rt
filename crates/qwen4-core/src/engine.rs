use crate::chat::{ChatMessage, ParsedAssistantOutput, ReasoningEffort, ToolSchema};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    LlamaRef,
    NativeCuda,
}

impl BackendKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::LlamaRef => "llama.cpp-ref",
            Self::NativeCuda => "rust-cuda-native",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CachePolicy {
    /// Always reset state and run fresh prefill (oracle / ablation baseline).
    FreshPrefill,
    /// Reuse state only when the new tokens strictly extend the active sequence.
    OrdinaryPrefix,
    /// Bounded inference-state checkpoints at natural boundaries + suffix replay.
    CheckpointAware,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub max_tokens: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        // Matches Qwen4 official generation_config.json
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            seed: 42,
            max_tokens: 4096,
        }
    }
}

impl SamplingParams {
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: 42,
            max_tokens,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReconcileReport {
    pub previous_tokens: usize,
    pub current_tokens: usize,
    pub common_prefix_tokens: usize,
    pub restored_checkpoint_tokens: usize,
    pub replayed_tokens: usize,
    pub restore_ms: f64,
    pub replay_ms: f64,
    pub checkpoint_hit: bool,
    pub fresh_prefill: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurnMetrics {
    pub backend: String,
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub replayed_tokens: usize,
    pub newly_prefilled_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub restore_ms: f64,
    #[serde(default)]
    pub ipc_overhead_ms: f64,
    pub prefill_tok_per_s: f64,
    pub decode_tok_per_s: f64,
    pub inter_token_latencies_ms: Vec<f64>,
    pub checkpoint_count: usize,
    pub checkpoint_memory_bytes: u64,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub ram_rss_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResult {
    pub generated_token_ids: Vec<u32>,
    pub text: String,
    pub finish_reason: String,
    pub reconcile: ReconcileReport,
    pub metrics: TurnMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormattedPrompt {
    pub tokens: Vec<u32>,
    #[serde(default)]
    pub additional_stops: Vec<String>,
    #[serde(default)]
    pub format_name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineInfo {
    pub backend: BackendKind,
    pub model_path: String,
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub architecture: String,
    pub quant: String,
    pub context_limit: usize,
    #[serde(default)]
    pub n_ctx_train: usize,
    #[serde(default)]
    pub has_chat_template: bool,
    #[serde(default)]
    pub supports_tools: bool,
    #[serde(default)]
    pub supports_thinking: bool,
    #[serde(default = "default_true")]
    pub supports_system_role: bool,
    pub load_time_ms: f64,
    pub gpu_name: String,
    pub vram_total_bytes: u64,
    pub vram_used_bytes: u64,
    pub checkpoint_budget_bytes: u64,
    pub cache_policy: CachePolicy,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointSummary {
    pub id: u64,
    pub token_len: usize,
    pub bytes: u64,
    pub label: String,
    #[serde(default)]
    pub save_ms: f64,
    #[serde(default)]
    pub evicted_count: usize,
    #[serde(default)]
    pub evicted_bytes: u64,
}

/// Core local inference runtime trait implemented by both `LlamaRefEngine` and `NativeCudaEngine`.
pub trait InferenceEngine: Send {
    fn info(&self) -> EngineInfo;

    /// Optional backend-native tokenization (delegated to `llama.cpp` for model-agnostic execution).
    fn tokenize_text(&mut self, _text: &str, _parse_special: bool) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }

    /// Optional backend-native chat template application with anti-injection tokenization.
    fn format_chat(
        &mut self,
        _messages: &[ChatMessage],
        _tools: &[ToolSchema],
        _effort: ReasoningEffort,
        _preserve_thinking: bool,
        _add_generation_prompt: bool,
    ) -> Result<Option<FormattedPrompt>> {
        Ok(None)
    }

    /// Optional backend-native output parsing (reasoning + tool calls via upstream `llama.cpp`).
    fn parse_chat_output(
        &mut self,
        _raw: &str,
        _token_ids: &[u32],
        _effort: ReasoningEffort,
    ) -> Result<Option<ParsedAssistantOutput>> {
        Ok(None)
    }

    /// Sets additional stop strings (e.g. template-derived stops) for the next `generate` call.
    fn set_stop_strings(&mut self, _stops: Vec<String>) {}

    /// Reconciles active inference state to `tokens`, restoring from a checkpoint when valid,
    /// and prefilling any remaining suffix. Leaves logits ready for the final token in `tokens`.
    fn reconcile_and_prefill(&mut self, tokens: &[u32]) -> Result<ReconcileReport>;

    /// Evaluates `tokens` (using prefix/checkpoint reconciliation) and generates up to `sampling.max_tokens`.
    fn generate(
        &mut self,
        tokens: &[u32],
        sampling: &SamplingParams,
        cancel: &Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, &str),
    ) -> Result<GenerateResult>;

    /// Evaluates `tokens` and returns the raw float32 logits vector `[vocab_size]` for the last token.
    /// Used for numerical fidelity and context-reconstruction invariance verification.
    fn eval_logits(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, ReconcileReport)>;

    /// Saves a bounded checkpoint of the current inference state (if supported by policy).
    fn save_checkpoint(&mut self, label: &str) -> Result<Option<CheckpointSummary>>;

    /// Lists currently retained inference-state checkpoints.
    fn list_checkpoints(&self) -> Vec<CheckpointSummary>;

    /// Clears active inference state and all checkpoints (e.g. between independent eval tasks).
    fn reset_state(&mut self) -> Result<()>;

    /// Sets the active cache/checkpoint policy for controlled ablations (Conditions D/E/F).
    fn set_cache_policy(&mut self, policy: CachePolicy);
}

/// Queries live GPU VRAM usage via `nvidia-smi` (non-intrusive, never called per-token).
pub fn query_gpu_memory() -> (String, u64, u64) {
    let candidates = ["nvidia-smi", "/usr/bin/nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"];
    for bin in candidates {
        let out = std::process::Command::new(bin)
            .args([
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output();
        if let Ok(o) = out {
            if o.status.success() {
                let s = String::from_utf8_lossy(&o.stdout);
                if let Some(line) = s.lines().next() {
                    let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
                    if parts.len() >= 3 {
                        let name = parts[0].to_string();
                        let used = parts[1].parse::<u64>().unwrap_or(0) * 1024 * 1024;
                        let total = parts[2].parse::<u64>().unwrap_or(0) * 1024 * 1024;
                        return (name, used, total);
                    }
                }
            }
        }
    }
    ("Unknown GPU".to_string(), 0, 0)
}

/// Reads current process RSS from `/proc/self/statm` on Linux.
pub fn query_process_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/self/statm") {
            if let Some(rss_pages) = s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()) {
                return rss_pages * 4096;
            }
        }
    }
    0
}
