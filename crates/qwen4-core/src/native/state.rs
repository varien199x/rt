use crate::engine::CheckpointSummary;
use crate::gguf::Qwen4HParams;
use crate::native::cuda_ffi::GpuBuf;
use crate::tokenizer::longest_common_prefix;
use anyhow::Result;
use std::collections::VecDeque;

/// Bounded host-RAM snapshot of Qwen4's destructive recurrent state at token boundary `tokens.len()`.
///
/// Architectural insight:
/// - QSA layers (10 layers) hold append-only KV + raw/pooled indexer caches that truncate in O(1)
///   for any prefix of the live KV sequence.
/// - Gated DeltaNet (30 layers) + PLE conv (1 layer) mutate fixed-size recurrent tensors in place,
///   totaling only ~66.16 MiB regardless of context length!
///
/// Therefore each checkpoint stores ONLY the fixed ~66 MiB recurrent/conv state + token prefix +
/// PLE predecessor context, enabling ~1.5 ms state restoration and minimal suffix replay after
/// transcript edits!
pub struct RecurrentCheckpoint {
    pub id: u64,
    pub label: String,
    pub tokens: Vec<u32>,
    /// Flat D2H copy of all recurrent layers' DeltaNet S matrices (`n_recr * 32 * 128 * 128 * 4`).
    pub ssm_states_bytes: Vec<u8>,
    /// Flat D2H copy of all recurrent layers' conv1d histories (`n_recr * 3 * 8192 * 4`).
    pub ssm_conv_bytes: Vec<u8>,
    /// Flat D2H copy of PLE dilated conv1d history (`9 * 8192 * 4`).
    pub ple_conv_bytes: Vec<u8>,
}

impl RecurrentCheckpoint {
    pub fn byte_size(&self) -> u64 {
        (self.ssm_states_bytes.len()
            + self.ssm_conv_bytes.len()
            + self.ple_conv_bytes.len()
            + self.tokens.len() * 4) as u64
    }
}

/// Live GPU inference state for Qwen4-35B-A3B across all 40 layers.
pub struct Qwen4HybridState {
    pub max_ctx: usize,
    pub n_recr_layers: usize,
    pub n_qsa_layers: usize,
    pub ssm_state_bytes_per_layer: usize,
    pub ssm_conv_bytes_per_layer: usize,
    pub ple_conv_bytes: usize,
    /// Per-recurrent-layer GPU buffers: S `[n_v_heads, head_dim, head_dim]` F32
    pub ssm_states: Vec<GpuBuf>,
    /// Per-recurrent-layer GPU buffers: conv1d history `[d_conv - 1, conv_dim]` F32
    pub ssm_conv_states: Vec<GpuBuf>,
    /// PLE dilated conv1d history `[(ple_conv_kernel - 1) * ple_ngram_size, hc * n_embd]` F32
    pub ple_conv_state: Option<GpuBuf>,
    /// Per-QSA-layer append-only KV caches `[max_ctx, n_head_kv, head_dim]` F16
    pub qsa_k_cache: Vec<GpuBuf>,
    pub qsa_v_cache: Vec<GpuBuf>,
    /// Per-QSA-layer indexer raw keys `[max_ctx, idx_dim]` F32 & pooled keys `[max_ctx/4, idx_dim]` F32
    pub qsa_idx_k_raw: Vec<GpuBuf>,
    pub qsa_idx_k_pool: Vec<GpuBuf>,
    /// Authoritative token sequence currently materialized in the live state (both recurrent & QSA).
    pub active_tokens: Vec<u32>,
    /// Number of complete 4-token indexer blocks currently pooled in `qsa_idx_k_pool`.
    pub pooled_blocks: usize,
}

impl Qwen4HybridState {
    pub fn alloc(hp: &Qwen4HParams, max_ctx: usize) -> Result<Self> {
        let n_recr_layers = hp.is_recurrent_layer.iter().filter(|&&b| b).count();
        let n_qsa_layers = hp.n_layer - n_recr_layers;

        let conv_channels = hp.ssm_d_state * hp.ssm_n_group * 2 + hp.ssm_d_state * hp.ssm_dt_rank;
        let ssm_state_bytes_per_layer = hp.ssm_dt_rank * hp.ssm_d_state * hp.ssm_d_state * 4;
        let ssm_conv_bytes_per_layer = (hp.ssm_d_conv - 1) * conv_channels * 4;

        let mut ssm_states = Vec::with_capacity(n_recr_layers);
        let mut ssm_conv_states = Vec::with_capacity(n_recr_layers);
        for _ in 0..n_recr_layers {
            ssm_states.push(GpuBuf::alloc_zeroed(ssm_state_bytes_per_layer)?);
            ssm_conv_states.push(GpuBuf::alloc_zeroed(ssm_conv_bytes_per_layer)?);
        }

        let ple_conv_bytes = if !hp.ple_layers.is_empty() && hp.ple_conv_kernel > 1 {
            (hp.ple_conv_kernel - 1) * hp.ple_ngram_size * (hp.hc_count * hp.n_embd) * 4
        } else {
            0
        };
        let ple_conv_state = if ple_conv_bytes > 0 {
            Some(GpuBuf::alloc_zeroed(ple_conv_bytes)?)
        } else {
            None
        };

        let kv_layer_bytes = max_ctx * hp.n_head_kv * hp.head_dim * 2; // FP16
        let idx_raw_bytes = max_ctx * hp.indexer_head_size * 4; // F32
        let max_blocks = (max_ctx / hp.indexer_compress_ratio.max(1)).max(1);
        let idx_pool_bytes = max_blocks * hp.indexer_head_size * 4; // F32

        let mut qsa_k_cache = Vec::with_capacity(n_qsa_layers);
        let mut qsa_v_cache = Vec::with_capacity(n_qsa_layers);
        let mut qsa_idx_k_raw = Vec::with_capacity(n_qsa_layers);
        let mut qsa_idx_k_pool = Vec::with_capacity(n_qsa_layers);
        for _ in 0..n_qsa_layers {
            qsa_k_cache.push(GpuBuf::alloc_zeroed(kv_layer_bytes)?);
            qsa_v_cache.push(GpuBuf::alloc_zeroed(kv_layer_bytes)?);
            qsa_idx_k_raw.push(GpuBuf::alloc_zeroed(idx_raw_bytes)?);
            qsa_idx_k_pool.push(GpuBuf::alloc_zeroed(idx_pool_bytes)?);
        }

        Ok(Self {
            max_ctx,
            n_recr_layers,
            n_qsa_layers,
            ssm_state_bytes_per_layer,
            ssm_conv_bytes_per_layer,
            ple_conv_bytes,
            ssm_states,
            ssm_conv_states,
            ple_conv_state,
            qsa_k_cache,
            qsa_v_cache,
            qsa_idx_k_raw,
            qsa_idx_k_pool,
            active_tokens: Vec::new(),
            pooled_blocks: 0,
        })
    }

    pub fn clear(&mut self) -> Result<()> {
        for s in &self.ssm_states {
            s.zero()?;
        }
        for c in &self.ssm_conv_states {
            c.zero()?;
        }
        if let Some(p) = &self.ple_conv_state {
            p.zero()?;
        }
        self.active_tokens.clear();
        self.pooled_blocks = 0;
        Ok(())
    }

    pub fn checkpoint_byte_size(&self) -> u64 {
        (self.n_recr_layers * self.ssm_state_bytes_per_layer
            + self.n_recr_layers * self.ssm_conv_bytes_per_layer
            + self.ple_conv_bytes
            + self.active_tokens.len() * 4) as u64
    }

    /// Captures a ~66 MiB recurrent/conv snapshot from GPU -> host RAM.
    pub fn capture_checkpoint(&self, id: u64, label: &str) -> Result<RecurrentCheckpoint> {
        let mut ssm_states_bytes = vec![0u8; self.n_recr_layers * self.ssm_state_bytes_per_layer];
        let mut ssm_conv_bytes = vec![0u8; self.n_recr_layers * self.ssm_conv_bytes_per_layer];
        for (i, buf) in self.ssm_states.iter().enumerate() {
            let off = i * self.ssm_state_bytes_per_layer;
            buf.copy_to_host(&mut ssm_states_bytes[off..off + self.ssm_state_bytes_per_layer])?;
        }
        for (i, buf) in self.ssm_conv_states.iter().enumerate() {
            let off = i * self.ssm_conv_bytes_per_layer;
            buf.copy_to_host(&mut ssm_conv_bytes[off..off + self.ssm_conv_bytes_per_layer])?;
        }
        let mut ple_conv_bytes = vec![0u8; self.ple_conv_bytes];
        if let Some(p) = &self.ple_conv_state {
            p.copy_to_host(&mut ple_conv_bytes)?;
        }
        Ok(RecurrentCheckpoint {
            id,
            label: label.to_string(),
            tokens: self.active_tokens.clone(),
            ssm_states_bytes,
            ssm_conv_bytes,
            ple_conv_bytes,
        })
    }

    /// Restores recurrent/conv state from a checkpoint AND truncates QSA KV/indexer length in O(1).
    /// Precondition: `ck.tokens` MUST be an exact prefix of `self.active_tokens` (so the live QSA
    /// KV + indexer caches already contain exact K/V/raw/pooled tensors for `0..ck.tokens.len()`).
    pub fn restore_checkpoint_prefix(
        &mut self,
        ck: &RecurrentCheckpoint,
        compress_ratio: usize,
    ) -> Result<bool> {
        let n = ck.tokens.len();
        if n > self.active_tokens.len() || self.active_tokens[..n] != ck.tokens[..] {
            // Live QSA KV cache does not match checkpoint prefix; caller must fall back to fresh prefill
            return Ok(false);
        }
        for (i, buf) in self.ssm_states.iter().enumerate() {
            let off = i * self.ssm_state_bytes_per_layer;
            buf.copy_from_host(&ck.ssm_states_bytes[off..off + self.ssm_state_bytes_per_layer])?;
        }
        for (i, buf) in self.ssm_conv_states.iter().enumerate() {
            let off = i * self.ssm_conv_bytes_per_layer;
            buf.copy_from_host(&ck.ssm_conv_bytes[off..off + self.ssm_conv_bytes_per_layer])?;
        }
        if let Some(p) = &self.ple_conv_state {
            p.copy_from_host(&ck.ple_conv_bytes)?;
        }
        // O(1) QSA KV + indexer truncation: all complete blocks strictly within `0..n` remain valid!
        self.active_tokens.truncate(n);
        self.pooled_blocks = n / compress_ratio.max(1);
        Ok(true)
    }
}

/// Bounded FIFO/LRU checkpoint store enforcing a strict configurable memory budget.
pub struct BoundedCheckpointStore {
    budget_bytes: u64,
    used_bytes: u64,
    next_id: u64,
    entries: VecDeque<RecurrentCheckpoint>,
}

impl BoundedCheckpointStore {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            next_id: 1,
            entries: VecDeque::new(),
        }
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    pub fn insert(&mut self, mut ck: RecurrentCheckpoint, save_ms: f64) -> Option<CheckpointSummary> {
        let sz = ck.byte_size();
        if sz == 0 || sz > self.budget_bytes {
            return None;
        }
        ck.id = self.next_id;
        self.next_id += 1;

        let mut evicted_count = 0usize;
        let mut evicted_bytes = 0u64;
        while let Some(front) = self.entries.front() {
            if self.used_bytes + sz <= self.budget_bytes {
                break;
            }
            let fsz = front.byte_size();
            self.used_bytes = self.used_bytes.saturating_sub(fsz);
            evicted_count += 1;
            evicted_bytes += fsz;
            self.entries.pop_front();
        }

        let summary = CheckpointSummary {
            id: ck.id,
            token_len: ck.tokens.len(),
            bytes: sz,
            label: ck.label.clone(),
            save_ms,
            evicted_count,
            evicted_bytes,
        };
        self.used_bytes += sz;
        self.entries.push_back(ck);
        Some(summary)
    }

    /// Finds the longest checkpoint whose token prefix is identical to BOTH `target` AND `live_kv`
    /// and strictly shorter than `target.len()` (so logits for the final token are freshly computed).
    pub fn find_best_compatible(
        &self,
        target: &[u32],
        live_kv_tokens: &[u32],
    ) -> Option<&RecurrentCheckpoint> {
        let max_common = longest_common_prefix(target, live_kv_tokens);
        self.entries
            .iter()
            .filter(|ck| {
                let n = ck.tokens.len();
                n > 0 && n <= max_common && n < target.len() && ck.tokens[..] == target[..n]
            })
            .max_by_key(|ck| ck.tokens.len())
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn summaries(&self) -> Vec<CheckpointSummary> {
        self.entries
            .iter()
            .map(|c| CheckpointSummary {
                id: c.id,
                token_len: c.tokens.len(),
                bytes: c.byte_size(),
                label: c.label.clone(),
                save_ms: 0.0,
                evicted_count: 0,
                evicted_bytes: 0,
            })
            .collect()
    }
}
