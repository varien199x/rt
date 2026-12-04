use qwen4_core::engine::ReconcileReport;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MeterMode {
    /// Basic Freehand resource meter (turn, context size, generated tokens, elapsed time).
    Basic,
    /// Full compute-aware local inference meter (Condition F): adds cached prefix, replay tokens,
    /// inference time, shell time, remaining budget, and explicit context-edit cost report.
    ComputeAware,
    /// Meter suppressed (for controlled ablations).
    Off,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CumulativeMeter {
    pub turn: usize,
    pub active_context_tokens: usize,
    pub context_limit: usize,
    pub newly_processed_tokens: usize,
    pub reused_prefix_tokens: usize,
    pub replayed_tokens: usize,
    pub cumulative_generated_tokens: usize,
    pub cumulative_prefill_tokens: usize,
    pub cumulative_replayed_tokens: usize,
    pub cumulative_cached_prefix_tokens: usize,
    pub cumulative_infer_ms: f64,
    pub cumulative_shell_ms: f64,
    pub cumulative_checkpoint_save_ms: f64,
    pub cumulative_checkpoint_restore_ms: f64,
    pub cumulative_ipc_overhead_ms: f64,
    pub checkpoint_saves: usize,
    pub checkpoint_evictions: usize,
    pub peak_checkpoint_bytes: u64,
    pub task_budget_s: Option<f64>,
    pub elapsed_wall_s: f64,
    pub context_edit_count: usize,
    pub tool_call_count: usize,
}

impl CumulativeMeter {
    pub fn remaining_context(&self) -> usize {
        self.context_limit.saturating_sub(self.active_context_tokens)
    }

    pub fn remaining_budget_s(&self) -> Option<f64> {
        self.task_budget_s
            .map(|b| (b - self.elapsed_wall_s).max(0.0))
    }

    /// Formats the compact model-facing status footer appended at turn end (PRD Section 10).
    /// Placed at the end of the turn so volatile telemetry never invalidates reusable prefix state.
    pub fn format_footer(&self, mode: MeterMode) -> Option<String> {
        match mode {
            MeterMode::Off => None,
            MeterMode::Basic => Some(format!(
                "[meter] turn={} ctx={}/{} generated={} elapsed={:.1}s",
                self.turn,
                self.active_context_tokens,
                self.context_limit,
                self.cumulative_generated_tokens,
                self.elapsed_wall_s,
            )),
            MeterMode::ComputeAware => {
                let rem = match self.remaining_budget_s() {
                    Some(s) => format!(" remaining={:.0}s", s),
                    None => String::new(),
                };
                Some(format!(
                    "[meter] turn={} ctx={}/{} rem_ctx={} new={} cached={} replay={} generated={} infer={:.1}s shell={:.1}s{}",
                    self.turn,
                    self.active_context_tokens,
                    self.context_limit,
                    self.remaining_context(),
                    self.newly_processed_tokens,
                    self.reused_prefix_tokens,
                    self.replayed_tokens,
                    self.cumulative_generated_tokens,
                    self.cumulative_infer_ms / 1000.0,
                    self.cumulative_shell_ms / 1000.0,
                    rem,
                ))
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEditEvent {
    pub event: String,
    pub revision: u64,
    pub previous_tokens: usize,
    pub current_tokens: usize,
    pub common_prefix_tokens: usize,
    pub restored_checkpoint_tokens: usize,
    pub replayed_tokens: usize,
    pub restore_ms: f64,
    pub replay_ms: f64,
}

impl ContextEditEvent {
    pub fn from_reconcile(revision: u64, r: &ReconcileReport) -> Self {
        Self {
            event: "context_edit".to_string(),
            revision,
            previous_tokens: r.previous_tokens,
            current_tokens: r.current_tokens,
            common_prefix_tokens: r.common_prefix_tokens,
            restored_checkpoint_tokens: r.restored_checkpoint_tokens,
            replayed_tokens: r.replayed_tokens,
            restore_ms: (r.restore_ms * 100.0).round() / 100.0,
            replay_ms: (r.replay_ms * 100.0).round() / 100.0,
        }
    }
}
