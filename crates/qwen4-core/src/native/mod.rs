pub mod cuda_ffi;
pub mod ple;
pub mod state;
pub mod weights;

use crate::engine::{
    BackendKind, CachePolicy, CheckpointSummary, EngineInfo, GenerateResult, InferenceEngine,
    ReconcileReport, SamplingParams, TurnMetrics, query_gpu_memory, query_process_rss_bytes,
};
use crate::gguf::{GgmlType, GgufModel, Qwen4HParams};
use crate::native::cuda_ffi::{GpuBuf, cuda_mem_info, cuda_sync};
use crate::native::ple::{HostPleTable, dequantize_row_to_f32};
use crate::native::state::{BoundedCheckpointStore, Qwen4HybridState};
use crate::native::weights::{
    HcWeights, MergedOrSplit, Qwen4GpuWeights, TokenMixerWeights,
};
use crate::sampler::{Rng, sample_token};
use crate::tokenizer::{Qwen4Tokenizer, longest_common_prefix};
use anyhow::{Context, Result, bail};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const MAX_CHUNK_TOKENS: usize = 128;

/// Preallocated reusable GPU scratch buffers (zero dynamic `cudaMalloc` during prefill or decode).
#[allow(dead_code)]
struct ScratchBufs {
    max_t: usize,
    emb: GpuBuf,          // [max_t, n_embd]
    res_hc: GpuBuf,       // [max_t, hc * n_embd]
    xn: GpuBuf,           // [max_t, hc * n_embd]
    hc_lo: GpuBuf,        // [max_t, hc_low_rank + hc]
    hc_lo_only: GpuBuf,   // [max_t, hc_low_rank]
    hc_inject: GpuBuf,    // [max_t, hc]
    hc_gate: GpuBuf,      // [max_t, hc * n_embd]
    cur: GpuBuf,          // [max_t, n_embd]
    block_out: GpuBuf,    // [max_t, n_embd]
    // PLE scratch
    ple_emb: GpuBuf,      // [max_t, n_embd]
    ple_key: GpuBuf,      // [max_t, hc * n_embd]
    ple_val: GpuBuf,      // [max_t, n_embd]
    ple_key_n: GpuBuf,    // [max_t, hc * n_embd]
    ple_qry_n: GpuBuf,    // [max_t, hc * n_embd]
    ple_gated: GpuBuf,    // [max_t, hc * n_embd]
    ple_conv_in: GpuBuf,  // [max_t, hc * n_embd]
    // DeltaNet scratch
    gdn_qkvz: GpuBuf,     // [max_t, conv_dim + value_dim]
    gdn_qkv_conv: GpuBuf, // [max_t, conv_dim]
    gdn_ba: GpuBuf,       // [max_t, 2 * n_v_heads]
    gdn_beta: GpuBuf,     // [max_t, n_v_heads]
    gdn_gate: GpuBuf,     // [max_t, n_v_heads]
    gdn_out: GpuBuf,      // [max_t, value_dim]
    gdn_normed: GpuBuf,   // [max_t, value_dim]
    // QSA scratch
    qsa_qfull: GpuBuf,    // [max_t, n_head * 2 * head_dim]
    qsa_q: GpuBuf,        // [max_t, n_head * head_dim]
    qsa_gate: GpuBuf,     // [max_t, n_head * head_dim]
    qsa_k: GpuBuf,        // [max_t, n_head_kv * head_dim]
    qsa_v: GpuBuf,        // [max_t, n_head_kv * head_dim]
    qsa_out: GpuBuf,      // [max_t, n_head * head_dim]
    qsa_idx_q: GpuBuf,    // [max_t, indexer_n_head * indexer_head_size]
    qsa_idx_k: GpuBuf,    // [max_t, indexer_head_size]
    qsa_scores: GpuBuf,   // [max_t, max_blocks]
    qsa_sel: GpuBuf,      // [max_t, max_top_blocks] i32
    // MoE scratch
    moe_router: GpuBuf,   // [max_t, n_expert]
    moe_top_idx: GpuBuf,  // [max_t, n_expert_used] i32
    moe_top_w: GpuBuf,    // [max_t, n_expert_used] f32
    moe_h: GpuBuf,        // [max_t, n_expert_used * n_ff_exp]
    sh_gate_in: GpuBuf,   // [max_t, 1]
    sh_gate: GpuBuf,      // [max_t, n_ff_shexp]
    sh_up: GpuBuf,        // [max_t, n_ff_shexp]
    sh_h: GpuBuf,         // [max_t, n_ff_shexp]
    sh_out: GpuBuf,       // [max_t, n_embd]
    // Output logits
    logits_gpu: GpuBuf,   // [vocab_size] f32
}

impl ScratchBufs {
    fn alloc(hp: &Qwen4HParams, max_ctx: usize, max_t: usize) -> Result<Self> {
        let f = |elems: usize| GpuBuf::alloc(elems * 4);
        let hc_dim = hp.hc_count * hp.n_embd;
        let key_dim = hp.ssm_d_state * hp.ssm_n_group;
        let val_dim = hp.ssm_d_state * hp.ssm_dt_rank;
        let conv_dim = key_dim * 2 + val_dim;
        let max_blocks = (max_ctx / hp.indexer_compress_ratio.max(1)).max(1);
        let max_top_blocks = (hp.indexer_top_k / hp.indexer_compress_ratio.max(1)).max(1);

        Ok(Self {
            max_t,
            emb: f(max_t * hp.n_embd)?,
            res_hc: f(max_t * hc_dim)?,
            xn: f(max_t * hc_dim)?,
            hc_lo: f(max_t * (hp.hc_low_rank + hp.hc_count))?,
            hc_lo_only: f(max_t * hp.hc_low_rank)?,
            hc_inject: f(max_t * hp.hc_count)?,
            hc_gate: f(max_t * hc_dim)?,
            cur: f(max_t * hp.n_embd)?,
            block_out: f(max_t * hp.n_embd)?,
            ple_emb: f(max_t * hp.n_embd)?,
            ple_key: f(max_t * hc_dim)?,
            ple_val: f(max_t * hp.n_embd)?,
            ple_key_n: f(max_t * hc_dim)?,
            ple_qry_n: f(max_t * hc_dim)?,
            ple_gated: f(max_t * hc_dim)?,
            ple_conv_in: f(max_t * hc_dim)?,
            gdn_qkvz: f(max_t * (conv_dim + val_dim))?,
            gdn_qkv_conv: f(max_t * conv_dim)?,
            gdn_ba: f(max_t * 2 * hp.ssm_dt_rank)?,
            gdn_beta: f(max_t * hp.ssm_dt_rank)?,
            gdn_gate: f(max_t * hp.ssm_dt_rank)?,
            gdn_out: f(max_t * val_dim)?,
            gdn_normed: f(max_t * val_dim)?,
            qsa_qfull: f(max_t * hp.n_head * 2 * hp.head_dim)?,
            qsa_q: f(max_t * hp.n_head * hp.head_dim)?,
            qsa_gate: f(max_t * hp.n_head * hp.head_dim)?,
            qsa_k: f(max_t * hp.n_head_kv * hp.head_dim)?,
            qsa_v: f(max_t * hp.n_head_kv * hp.head_dim)?,
            qsa_out: f(max_t * hp.n_head * hp.head_dim)?,
            qsa_idx_q: f(max_t * hp.indexer_n_head * hp.indexer_head_size)?,
            qsa_idx_k: f(max_t * hp.indexer_head_size)?,
            qsa_scores: f(max_t * max_blocks)?,
            qsa_sel: f(max_t * max_top_blocks)?,
            moe_router: f(max_t * hp.n_expert)?,
            moe_top_idx: f(max_t * hp.n_expert_used)?,
            moe_top_w: f(max_t * hp.n_expert_used)?,
            moe_h: f(max_t * hp.n_expert_used * hp.n_ff_exp)?,
            sh_gate_in: f(max_t)?,
            sh_gate: f(max_t * hp.n_ff_shexp)?,
            sh_up: f(max_t * hp.n_ff_shexp)?,
            sh_h: f(max_t * hp.n_ff_shexp)?,
            sh_out: f(max_t * hp.n_embd)?,
            logits_gpu: f(hp.vocab_size)?,
        })
    }
}

pub fn is_cuda_compiled() -> bool {
    cfg!(feature = "cuda")
}

/// Genuine Rust-native CUDA/Blackwell Qwen4-35B-A3B inference engine.
pub struct NativeCudaEngine {
    gguf: GgufModel,
    hp: Qwen4HParams,
    tokenizer: Arc<Qwen4Tokenizer>,
    weights: Qwen4GpuWeights,
    state: Qwen4HybridState,
    scratch: ScratchBufs,
    checkpoints: BoundedCheckpointStore,
    info: EngineInfo,
    tok_embd_type: GgmlType,
    tok_embd_row_bytes: usize,
    host_emb_buf: Vec<f32>,
    host_ple_buf: Vec<f32>,
    host_logits: Vec<f32>,
}

impl NativeCudaEngine {
    pub fn load(
        model_path: &Path,
        ctx_size: usize,
        cache_policy: CachePolicy,
        checkpoint_budget_bytes: u64,
    ) -> Result<Self> {
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (model_path, ctx_size, cache_policy, checkpoint_budget_bytes);
            bail!("NativeCudaEngine requires compiling with `--features cuda`");
        }
        #[cfg(feature = "cuda")]
        {
            let t0 = Instant::now();
            let gguf = GgufModel::open(model_path)?;
            let hp = gguf.qwen4_hparams()?;
            let tokenizer = Arc::new(Qwen4Tokenizer::from_gguf(&gguf)?);
            let weights = Qwen4GpuWeights::load(&gguf, &hp)?;
            let state = Qwen4HybridState::alloc(&hp, ctx_size)?;
            let scratch = ScratchBufs::alloc(&hp, ctx_size, MAX_CHUNK_TOKENS)?;

            let (tok_embd_type, tok_embd_row_bytes) = {
                let tok_info = gguf
                    .tensors
                    .get("token_embd.weight")
                    .context("missing token_embd.weight")?;
                let (blk_e, blk_b) = tok_info.ggml_type.block_layout();
                (
                    tok_info.ggml_type,
                    ((hp.n_embd as u64 / blk_e) * blk_b) as usize,
                )
            };

            let load_time_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let (gpu_name, mut vram_used_bytes, mut vram_total_bytes) = query_gpu_memory();
            let (cu_used, cu_total) = cuda_mem_info();
            if cu_total > 0 {
                vram_used_bytes = cu_used;
                vram_total_bytes = cu_total;
            }

            let model_name = gguf
                .metadata
                .get("general.name")
                .and_then(|v| v.as_str())
                .unwrap_or("Qwen4-35B-A3B")
                .to_string();
            let info = EngineInfo {
                backend: BackendKind::NativeCuda,
                model_path: model_path.display().to_string(),
                model_name,
                architecture: hp.architecture.clone(),
                quant: "Q4_K_M".to_string(),
                context_limit: ctx_size,
                n_ctx_train: hp.context_length,
                has_chat_template: true,
                supports_tools: true,
                supports_thinking: true,
                supports_system_role: true,
                load_time_ms,
                gpu_name,
                vram_total_bytes,
                vram_used_bytes,
                checkpoint_budget_bytes,
                cache_policy,
            };

            let vocab_size = hp.vocab_size;
            Ok(Self {
                gguf,
                hp,
                tokenizer,
                weights,
                state,
                scratch,
                checkpoints: BoundedCheckpointStore::new(checkpoint_budget_bytes),
                info,
                tok_embd_type,
                tok_embd_row_bytes,
                host_emb_buf: Vec::new(),
                host_ple_buf: Vec::new(),
                host_logits: vec![0.0f32; vocab_size],
            })
        }
    }

    pub fn tokenizer(&self) -> Arc<Qwen4Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    /// Runs a forward pass over `chunk` tokens starting at `start_pos`, updating live hybrid state
    /// and (when `compute_logits` is true) computing `[vocab_size]` float32 logits for the last token.
    #[cfg(feature = "cuda")]
    fn forward_chunk(
        &mut self,
        chunk: &[u32],
        start_pos: usize,
        prev_tokens: &[i32],
        compute_logits: bool,
    ) -> Result<()> {
        use crate::native::cuda_ffi::*;
        let t = chunk.len();
        if t == 0 || t > self.scratch.max_t {
            bail!("invalid chunk size {t} (max {})", self.scratch.max_t);
        }
        if start_pos + t > self.state.max_ctx {
            bail!("context overflow: {} + {} > {}", start_pos, t, self.state.max_ctx);
        }

        let n_embd = self.hp.n_embd;
        let hc = self.hp.hc_count;
        let hc_dim = hc * n_embd;
        let hc_lr = self.hp.hc_low_rank;
        let eps = self.hp.rms_norm_eps;

        // 1. Host gather token embeddings -> H2D -> repeat into hc streams
        let tok_data = self.gguf.tensor_bytes("token_embd.weight")?;
        self.host_emb_buf.resize(t * n_embd, 0.0);
        for (i, &tok_id) in chunk.iter().enumerate() {
            let off = (tok_id as usize) * self.tok_embd_row_bytes;
            let row = &tok_data[off..off + self.tok_embd_row_bytes];
            dequantize_row_to_f32(
                self.tok_embd_type,
                row,
                &mut self.host_emb_buf[i * n_embd..(i + 1) * n_embd],
            )?;
        }
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(
                self.host_emb_buf.as_ptr() as *const u8,
                self.host_emb_buf.len() * 4,
            )
        };
        self.scratch.emb.copy_from_host(emb_bytes)?;
        cuda_check(
            unsafe {
                q4_cuda_hc_init(
                    self.scratch.emb.as_f32_ptr(),
                    self.scratch.res_hc.as_f32_ptr(),
                    n_embd as i32,
                    hc as i32,
                    t as i32,
                )
            },
            "hc_init",
        )?;

        // 2. Host PLE n-gram gather from mmap'd IQ4_NL table (if model has PLE)
        let has_ple = !self.hp.ple_layers.is_empty();
        if has_ple {
            if let Some(table) = HostPleTable::from_gguf(&self.gguf, &self.hp)? {
                table.gather_tokens(&self.hp, chunk, prev_tokens, &mut self.host_ple_buf)?;
                let ple_bytes = unsafe {
                    std::slice::from_raw_parts(
                        self.host_ple_buf.as_ptr() as *const u8,
                        self.host_ple_buf.len() * 4,
                    )
                };
                self.scratch.ple_emb.copy_from_host(ple_bytes)?;
            }
        }

        // Helper for HC mix (pre-attention, pre-FFN, and final head)
        let run_hc_mix = |hc_w: &HcWeights, with_inject: bool, sc: &ScratchBufs| -> Result<()> {
            cuda_check(
                unsafe {
                    q4_cuda_grouped_rmsnorm(
                        sc.res_hc.as_f32_ptr(),
                        hc_w.norm.ptr(),
                        hc_w.norm.type_id(),
                        sc.xn.as_f32_ptr(),
                        n_embd as i32,
                        hc as i32,
                        hc as i32,
                        t as i32,
                        eps,
                    )
                },
                "hc_rmsnorm",
            )?;
            let inv_hc = 1.0f32 / (hc as f32);
            match &hc_w.down_inject {
                MergedOrSplit::Merged(m) => {
                    let out_n = hc_lr + hc;
                    cuda_check(
                        unsafe {
                            q4_cuda_qmatvec_batched(
                                m.ptr(),
                                m.type_id(),
                                sc.xn.as_f32_ptr(),
                                sc.hc_lo.as_f32_ptr(),
                                out_n as i32,
                                hc_dim as i32,
                                t as i32,
                                inv_hc,
                            )
                        },
                        "hc_down_inject",
                    )?;
                    // Single fused kernel: split [t, hc_lr + hc] -> silu(lo) + inject (zero host loop!)
                    let inj_ptr = if with_inject {
                        sc.hc_inject.as_f32_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    cuda_check(
                        unsafe {
                            q4_cuda_split_hc_lo_inject_silu(
                                sc.hc_lo.as_f32_ptr(),
                                sc.hc_lo_only.as_f32_ptr(),
                                inj_ptr,
                                hc_lr as i32,
                                hc as i32,
                                t as i32,
                            )
                        },
                        "hc_split_silu",
                    )?;
                }
                MergedOrSplit::Split(down, inject) => {
                    cuda_check(
                        unsafe {
                            q4_cuda_qmatvec_batched(
                                down.ptr(),
                                down.type_id(),
                                sc.xn.as_f32_ptr(),
                                sc.hc_lo_only.as_f32_ptr(),
                                hc_lr as i32,
                                hc_dim as i32,
                                t as i32,
                                inv_hc,
                            )
                        },
                        "hc_down",
                    )?;
                    if with_inject {
                        cuda_check(
                            unsafe {
                                q4_cuda_qmatvec_batched(
                                    inject.ptr(),
                                    inject.type_id(),
                                    sc.xn.as_f32_ptr(),
                                    sc.hc_inject.as_f32_ptr(),
                                    hc as i32,
                                    hc_dim as i32,
                                    t as i32,
                                    inv_hc,
                                )
                            },
                            "hc_inject",
                        )?;
                    }
                    cuda_check(
                        unsafe { q4_cuda_silu_inplace(sc.hc_lo_only.as_f32_ptr(), (t * hc_lr) as i32) },
                        "hc_silu",
                    )?;
                }
            }
            cuda_check(
                unsafe {
                    q4_cuda_qmatvec_batched(
                        hc_w.up.ptr(),
                        hc_w.up.type_id(),
                        sc.hc_lo_only.as_f32_ptr(),
                        sc.hc_gate.as_f32_ptr(),
                        hc_dim as i32,
                        hc_lr as i32,
                        t as i32,
                        1.0,
                    )
                },
                "hc_up",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_hc_pre_gated(
                        sc.xn.as_f32_ptr(),
                        sc.hc_gate.as_f32_ptr(),
                        sc.cur.as_f32_ptr(),
                        n_embd as i32,
                        hc as i32,
                        t as i32,
                    )
                },
                "hc_pre_gated",
            )?;
            Ok(())
        };

        let mut recr_idx = 0usize;
        let mut qsa_idx = 0usize;

        // 3. All 40 Qwen4 layers
        for il in 0..self.hp.n_layer {
            let layer = &self.weights.layers[il];

            // 3a. PLE module (layer il == 1)
            if let Some(ple_w) = &layer.ple {
                cuda_check(
                    unsafe {
                        q4_cuda_qmatvec_batched(
                            ple_w.key.ptr(),
                            ple_w.key.type_id(),
                            self.scratch.ple_emb.as_f32_ptr(),
                            self.scratch.ple_key.as_f32_ptr(),
                            hc_dim as i32,
                            n_embd as i32,
                            t as i32,
                            1.0,
                        )
                    },
                    "ple_key",
                )?;
                cuda_check(
                    unsafe {
                        q4_cuda_qmatvec_batched(
                            ple_w.value.ptr(),
                            ple_w.value.type_id(),
                            self.scratch.ple_emb.as_f32_ptr(),
                            self.scratch.ple_val.as_f32_ptr(),
                            n_embd as i32,
                            n_embd as i32,
                            t as i32,
                            1.0,
                        )
                    },
                    "ple_value",
                )?;
                cuda_check(
                    unsafe {
                        q4_cuda_grouped_rmsnorm(
                            self.scratch.ple_key.as_f32_ptr(),
                            ple_w.norm_key.ptr(),
                            ple_w.norm_key.type_id(),
                            self.scratch.ple_key_n.as_f32_ptr(),
                            n_embd as i32,
                            hc as i32,
                            hc as i32,
                            t as i32,
                            eps,
                        )
                    },
                    "ple_norm_key",
                )?;
                cuda_check(
                    unsafe {
                        q4_cuda_grouped_rmsnorm(
                            self.scratch.res_hc.as_f32_ptr(),
                            ple_w.norm_query.ptr(),
                            ple_w.norm_query.type_id(),
                            self.scratch.ple_qry_n.as_f32_ptr(),
                            n_embd as i32,
                            hc as i32,
                            hc as i32,
                            t as i32,
                            eps,
                        )
                    },
                    "ple_norm_query",
                )?;
                cuda_check(
                    unsafe {
                        q4_cuda_ple_gate_value(
                            self.scratch.ple_key_n.as_f32_ptr(),
                            self.scratch.ple_qry_n.as_f32_ptr(),
                            self.scratch.ple_val.as_f32_ptr(),
                            self.scratch.ple_gated.as_f32_ptr(),
                            n_embd as i32,
                            hc as i32,
                            t as i32,
                        )
                    },
                    "ple_gate_value",
                )?;
                cuda_check(
                    unsafe {
                        q4_cuda_grouped_rmsnorm(
                            self.scratch.ple_gated.as_f32_ptr(),
                            ple_w.norm_conv.ptr(),
                            ple_w.norm_conv.type_id(),
                            self.scratch.ple_conv_in.as_f32_ptr(),
                            n_embd as i32,
                            hc as i32,
                            hc as i32,
                            t as i32,
                            eps,
                        )
                    },
                    "ple_norm_conv",
                )?;
                let ple_st = self
                    .state
                    .ple_conv_state
                    .as_ref()
                    .context("missing ple_conv_state")?;
                cuda_check(
                    unsafe {
                        q4_cuda_ple_dilated_conv_add(
                            ple_st.as_f32_ptr(),
                            self.scratch.ple_conv_in.as_f32_ptr(),
                            ple_w.conv1d.ptr(),
                            ple_w.conv1d.type_id(),
                            self.scratch.ple_gated.as_f32_ptr(),
                            self.scratch.res_hc.as_f32_ptr(),
                            hc_dim as i32,
                            t as i32,
                            self.hp.ple_conv_kernel as i32,
                            self.hp.ple_ngram_size as i32,
                        )
                    },
                    "ple_dilated_conv_add",
                )?;
            }

            // 3b. Pre-attention HC mix
            run_hc_mix(&layer.hc_attn, true, &self.scratch)?;

            // 3c. Token mixer (DeltaNet OR QSA)
            match &layer.mixer {
                TokenMixerWeights::DeltaNet(gdn) => {
                    let head_d = self.hp.ssm_d_state;
                    let nk = self.hp.ssm_n_group;
                    let nv = self.hp.ssm_dt_rank;
                    let key_dim = head_d * nk;
                    let val_dim = head_d * nv;
                    let conv_dim = key_dim * 2 + val_dim;

                    let (z_stride, z_offset) = match &gdn.qkv_z {
                        MergedOrSplit::Merged(m) => {
                            let tot = conv_dim + val_dim;
                            cuda_check(
                                unsafe {
                                    q4_cuda_qmatvec_batched(
                                        m.ptr(),
                                        m.type_id(),
                                        self.scratch.cur.as_f32_ptr(),
                                        self.scratch.gdn_qkvz.as_f32_ptr(),
                                        tot as i32,
                                        n_embd as i32,
                                        t as i32,
                                        1.0,
                                    )
                                },
                                "gdn_qkvz",
                            )?;
                            (tot, conv_dim)
                        }
                        MergedOrSplit::Split(wqkv, wgate) => {
                            cuda_check(
                                unsafe {
                                    q4_cuda_qmatvec_batched(
                                        wqkv.ptr(),
                                        wqkv.type_id(),
                                        self.scratch.cur.as_f32_ptr(),
                                        self.scratch.gdn_qkvz.as_f32_ptr(),
                                        conv_dim as i32,
                                        n_embd as i32,
                                        t as i32,
                                        1.0,
                                    )
                                },
                                "gdn_wqkv",
                            )?;
                            // Store z right after conv_dim * t
                            let z_ptr = unsafe { self.scratch.gdn_qkvz.as_f32_ptr().add(conv_dim * t) };
                            cuda_check(
                                unsafe {
                                    q4_cuda_qmatvec_batched(
                                        wgate.ptr(),
                                        wgate.type_id(),
                                        self.scratch.cur.as_f32_ptr(),
                                        z_ptr,
                                        val_dim as i32,
                                        n_embd as i32,
                                        t as i32,
                                        1.0,
                                    )
                                },
                                "gdn_wgate",
                            )?;
                            (val_dim, conv_dim * t)
                        }
                    };

                    match &gdn.beta_alpha {
                        MergedOrSplit::Merged(m) => {
                            cuda_check(
                                unsafe {
                                    q4_cuda_qmatvec_batched(
                                        m.ptr(),
                                        m.type_id(),
                                        self.scratch.cur.as_f32_ptr(),
                                        self.scratch.gdn_ba.as_f32_ptr(),
                                        (2 * nv) as i32,
                                        n_embd as i32,
                                        t as i32,
                                        1.0,
                                    )
                                },
                                "gdn_ba",
                            )?;
                        }
                        MergedOrSplit::Split(wb, wa) => {
                            // Compute beta into gdn_beta, alpha into gdn_gate, pack into gdn_ba
                            cuda_check(
                                unsafe {
                                    q4_cuda_qmatvec_batched(
                                        wb.ptr(),
                                        wb.type_id(),
                                        self.scratch.cur.as_f32_ptr(),
                                        self.scratch.gdn_beta.as_f32_ptr(),
                                        nv as i32,
                                        n_embd as i32,
                                        t as i32,
                                        1.0,
                                    )
                                },
                                "gdn_beta_proj",
                            )?;
                            cuda_check(
                                unsafe {
                                    q4_cuda_qmatvec_batched(
                                        wa.ptr(),
                                        wa.type_id(),
                                        self.scratch.cur.as_f32_ptr(),
                                        self.scratch.gdn_gate.as_f32_ptr(),
                                        nv as i32,
                                        n_embd as i32,
                                        t as i32,
                                        1.0,
                                    )
                                },
                                "gdn_alpha_proj",
                            )?;
                            cuda_check(
                                unsafe {
                                    q4_cuda_pack_gdn_ba(
                                        self.scratch.gdn_beta.as_f32_ptr(),
                                        self.scratch.gdn_gate.as_f32_ptr(),
                                        self.scratch.gdn_ba.as_f32_ptr(),
                                        nv as i32,
                                        t as i32,
                                    )
                                },
                                "pack_gdn_ba",
                            )?;
                        }
                    }

                    cuda_check(
                        unsafe {
                            q4_cuda_gdn_beta_gate(
                                self.scratch.gdn_ba.as_f32_ptr(),
                                gdn.ssm_dt.f32_ptr(),
                                gdn.ssm_a.f32_ptr(),
                                self.scratch.gdn_beta.as_f32_ptr(),
                                self.scratch.gdn_gate.as_f32_ptr(),
                                nv as i32,
                                t as i32,
                            )
                        },
                        "gdn_beta_gate",
                    )?;

                    let qkv_stride = if matches!(gdn.qkv_z, MergedOrSplit::Merged(_)) {
                        conv_dim + val_dim
                    } else {
                        conv_dim
                    };
                    cuda_check(
                        unsafe {
                            q4_cuda_gdn_conv1d_silu(
                                self.state.ssm_conv_states[recr_idx].as_f32_ptr(),
                                self.scratch.gdn_qkvz.as_f32_ptr(),
                                gdn.ssm_conv1d.f32_ptr(),
                                self.scratch.gdn_qkv_conv.as_f32_ptr(),
                                conv_dim as i32,
                                t as i32,
                                self.hp.ssm_d_conv as i32,
                                qkv_stride as i32,
                            )
                        },
                        "gdn_conv1d",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_gdn_l2_norm_qk(
                                self.scratch.gdn_qkv_conv.as_f32_ptr(),
                                conv_dim as i32,
                                head_d as i32,
                                nk as i32,
                                t as i32,
                                eps,
                            )
                        },
                        "gdn_l2_norm",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_gdn_recurrence(
                                self.scratch.gdn_qkv_conv.as_f32_ptr(),
                                self.scratch.gdn_gate.as_f32_ptr(),
                                self.scratch.gdn_beta.as_f32_ptr(),
                                self.state.ssm_states[recr_idx].as_f32_ptr(),
                                self.scratch.gdn_out.as_f32_ptr(),
                                conv_dim as i32,
                                nk as i32,
                                nv as i32,
                                head_d as i32,
                                t as i32,
                            )
                        },
                        "gdn_recurrence",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_gdn_norm_sigmoid_gate(
                                self.scratch.gdn_out.as_f32_ptr(),
                                self.scratch.gdn_qkvz.as_f32_ptr(),
                                gdn.ssm_norm.ptr(),
                                gdn.ssm_norm.type_id(),
                                self.scratch.gdn_normed.as_f32_ptr(),
                                nv as i32,
                                head_d as i32,
                                z_stride as i32,
                                z_offset as i32,
                                t as i32,
                                eps,
                            )
                        },
                        "gdn_norm_gate",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_qmatvec_batched(
                                gdn.ssm_out.ptr(),
                                gdn.ssm_out.type_id(),
                                self.scratch.gdn_normed.as_f32_ptr(),
                                self.scratch.block_out.as_f32_ptr(),
                                n_embd as i32,
                                val_dim as i32,
                                t as i32,
                                1.0,
                            )
                        },
                        "gdn_ssm_out",
                    )?;
                    recr_idx += 1;
                }
                TokenMixerWeights::Qsa(qsa) => {
                    let n_head = self.hp.n_head;
                    let n_kv = self.hp.n_head_kv;
                    let hd = self.hp.head_dim;
                    let rdim = self.hp.rope_dim;
                    let rtheta = self.hp.rope_theta;
                    let idx_dim = self.hp.indexer_head_size;
                    let n_idx_h = self.hp.indexer_n_head;
                    let kpool = self.hp.indexer_compress_ratio;
                    let top_blocks = self.hp.indexer_top_k / kpool;

                    // Indexer K raw -> append to cache -> pool any newly completed 4-token blocks
                    cuda_check(
                        unsafe {
                            q4_cuda_qmatvec_batched(
                                qsa.index_k_proj.ptr(),
                                qsa.index_k_proj.type_id(),
                                self.scratch.cur.as_f32_ptr(),
                                self.scratch.qsa_idx_k.as_f32_ptr(),
                                idx_dim as i32,
                                n_embd as i32,
                                t as i32,
                                1.0,
                            )
                        },
                        "qsa_idx_k",
                    )?;
                    unsafe {
                        let dst = self.state.qsa_idx_k_raw[qsa_idx]
                            .as_f32_ptr()
                            .add(start_pos * idx_dim);
                        cuda_check(
                            cudaMemcpy(
                                dst as *mut _,
                                self.scratch.qsa_idx_k.as_f32_ptr() as *const _,
                                t * idx_dim * 4,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            ),
                            "store_idx_k_raw",
                        )?;
                    }
                    let total_after = start_pos + t;
                    let total_blocks = total_after / kpool;
                    let first_new_block = self.state.pooled_blocks;
                    let n_new_blocks = total_blocks.saturating_sub(first_new_block);
                    if n_new_blocks > 0 {
                        cuda_check(
                            unsafe {
                                q4_cuda_qsa_pool_blocks(
                                    self.state.qsa_idx_k_raw[qsa_idx].as_f32_ptr(),
                                    qsa.index_k_norm.ptr(),
                                    qsa.index_k_norm.type_id(),
                                    self.state.qsa_idx_k_pool[qsa_idx].as_f32_ptr(),
                                    first_new_block as i32,
                                    n_new_blocks as i32,
                                    kpool as i32,
                                    idx_dim as i32,
                                    rdim as i32,
                                    rtheta,
                                    eps,
                                )
                            },
                            "qsa_pool_blocks",
                        )?;
                    }

                    // Select top-K blocks only when total complete blocks exceed the sparse budget (512 blocks = 2048 tokens)
                    let use_sparse = total_blocks > top_blocks;
                    let sel_ptr: *const i32 = if use_sparse {
                        cuda_check(
                            unsafe {
                                q4_cuda_qmatvec_batched(
                                    qsa.index_q_proj.ptr(),
                                    qsa.index_q_proj.type_id(),
                                    self.scratch.cur.as_f32_ptr(),
                                    self.scratch.qsa_idx_q.as_f32_ptr(),
                                    (n_idx_h * idx_dim) as i32,
                                    n_embd as i32,
                                    t as i32,
                                    1.0,
                                )
                            },
                            "qsa_idx_q",
                        )?;
                        cuda_check(
                            unsafe {
                                q4_cuda_grouped_rmsnorm(
                                    self.scratch.qsa_idx_q.as_f32_ptr(),
                                    qsa.index_q_norm.ptr(),
                                    qsa.index_q_norm.type_id(),
                                    self.scratch.qsa_idx_q.as_f32_ptr(),
                                    idx_dim as i32,
                                    n_idx_h as i32,
                                    1,
                                    t as i32,
                                    eps,
                                )
                            },
                            "qsa_idx_q_norm",
                        )?;
                        cuda_check(
                            unsafe {
                                q4_cuda_neox_partial_rope(
                                    self.scratch.qsa_idx_q.as_f32_ptr(),
                                    n_idx_h as i32,
                                    idx_dim as i32,
                                    rdim as i32,
                                    start_pos as i32,
                                    1,
                                    t as i32,
                                    rtheta,
                                )
                            },
                            "qsa_idx_q_rope",
                        )?;
                        cuda_check(
                            unsafe {
                                q4_cuda_qsa_indexer_scores(
                                    self.scratch.qsa_idx_q.as_f32_ptr(),
                                    self.state.qsa_idx_k_pool[qsa_idx].as_f32_ptr(),
                                    self.scratch.qsa_scores.as_f32_ptr(),
                                    total_blocks as i32,
                                    n_idx_h as i32,
                                    idx_dim as i32,
                                    kpool as i32,
                                    start_pos as i32,
                                    t as i32,
                                )
                            },
                            "qsa_idx_scores",
                        )?;
                        // Exact on-GPU top-K selection (zero host sync!)
                        cuda_check(
                            unsafe {
                                q4_cuda_qsa_select_topk_blocks(
                                    self.scratch.qsa_scores.as_f32_ptr(),
                                    self.scratch.qsa_sel.as_i32_ptr(),
                                    total_blocks as i32,
                                    top_blocks as i32,
                                    t as i32,
                                )
                            },
                            "qsa_select_topk",
                        )?;
                        self.scratch.qsa_sel.as_i32_ptr() as *const i32
                    } else {
                        std::ptr::null()
                    };

                    // Main Q, gate, K, V projections
                    cuda_check(
                        unsafe {
                            q4_cuda_qmatvec_batched(
                                qsa.wq.ptr(),
                                qsa.wq.type_id(),
                                self.scratch.cur.as_f32_ptr(),
                                self.scratch.qsa_qfull.as_f32_ptr(),
                                (n_head * 2 * hd) as i32,
                                n_embd as i32,
                                t as i32,
                                1.0,
                            )
                        },
                        "qsa_wq",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_split_q_gate(
                                self.scratch.qsa_qfull.as_f32_ptr(),
                                self.scratch.qsa_q.as_f32_ptr(),
                                self.scratch.qsa_gate.as_f32_ptr(),
                                n_head as i32,
                                hd as i32,
                                t as i32,
                            )
                        },
                        "qsa_split_q_gate",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_grouped_rmsnorm(
                                self.scratch.qsa_q.as_f32_ptr(),
                                qsa.attn_q_norm.ptr(),
                                qsa.attn_q_norm.type_id(),
                                self.scratch.qsa_q.as_f32_ptr(),
                                hd as i32,
                                n_head as i32,
                                1,
                                t as i32,
                                eps,
                            )
                        },
                        "qsa_q_norm",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_qmatvec_batched(
                                qsa.wk.ptr(),
                                qsa.wk.type_id(),
                                self.scratch.cur.as_f32_ptr(),
                                self.scratch.qsa_k.as_f32_ptr(),
                                (n_kv * hd) as i32,
                                n_embd as i32,
                                t as i32,
                                1.0,
                            )
                        },
                        "qsa_wk",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_grouped_rmsnorm(
                                self.scratch.qsa_k.as_f32_ptr(),
                                qsa.attn_k_norm.ptr(),
                                qsa.attn_k_norm.type_id(),
                                self.scratch.qsa_k.as_f32_ptr(),
                                hd as i32,
                                n_kv as i32,
                                1,
                                t as i32,
                                eps,
                            )
                        },
                        "qsa_k_norm",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_qmatvec_batched(
                                qsa.wv.ptr(),
                                qsa.wv.type_id(),
                                self.scratch.cur.as_f32_ptr(),
                                self.scratch.qsa_v.as_f32_ptr(),
                                (n_kv * hd) as i32,
                                n_embd as i32,
                                t as i32,
                                1.0,
                            )
                        },
                        "qsa_wv",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_neox_partial_rope(
                                self.scratch.qsa_q.as_f32_ptr(),
                                n_head as i32,
                                hd as i32,
                                rdim as i32,
                                start_pos as i32,
                                1,
                                t as i32,
                                rtheta,
                            )
                        },
                        "qsa_q_rope",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_neox_partial_rope(
                                self.scratch.qsa_k.as_f32_ptr(),
                                n_kv as i32,
                                hd as i32,
                                rdim as i32,
                                start_pos as i32,
                                1,
                                t as i32,
                                rtheta,
                            )
                        },
                        "qsa_k_rope",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_store_kv_f16(
                                self.scratch.qsa_k.as_f32_ptr(),
                                self.scratch.qsa_v.as_f32_ptr(),
                                self.state.qsa_k_cache[qsa_idx].ptr(),
                                self.state.qsa_v_cache[qsa_idx].ptr(),
                                n_kv as i32,
                                hd as i32,
                                start_pos as i32,
                                t as i32,
                            )
                        },
                        "qsa_store_kv",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_qsa_sparse_gqa_gated(
                                self.scratch.qsa_q.as_f32_ptr(),
                                self.scratch.qsa_gate.as_f32_ptr(),
                                self.state.qsa_k_cache[qsa_idx].ptr(),
                                self.state.qsa_v_cache[qsa_idx].ptr(),
                                sel_ptr,
                                top_blocks as i32,
                                self.scratch.qsa_out.as_f32_ptr(),
                                n_head as i32,
                                n_kv as i32,
                                hd as i32,
                                kpool as i32,
                                start_pos as i32,
                                t as i32,
                            )
                        },
                        "qsa_sparse_gqa",
                    )?;
                    cuda_check(
                        unsafe {
                            q4_cuda_qmatvec_batched(
                                qsa.wo.ptr(),
                                qsa.wo.type_id(),
                                self.scratch.qsa_out.as_f32_ptr(),
                                self.scratch.block_out.as_f32_ptr(),
                                n_embd as i32,
                                (n_head * hd) as i32,
                                t as i32,
                                1.0,
                            )
                        },
                        "qsa_wo",
                    )?;
                    qsa_idx += 1;
                }
            }

            // 3d. Post-attention HC combine
            cuda_check(
                unsafe {
                    q4_cuda_hc_post_combine(
                        self.scratch.res_hc.as_f32_ptr(),
                        self.scratch.block_out.as_f32_ptr(),
                        self.scratch.hc_inject.as_f32_ptr(),
                        n_embd as i32,
                        hc as i32,
                        t as i32,
                    )
                },
                "hc_attn_combine",
            )?;

            // 3e. Pre-FFN HC mix
            run_hc_mix(&layer.hc_ffn, true, &self.scratch)?;

            // 3f. MoE FFN + Gated Shared Expert
            let ffn = &layer.ffn;
            cuda_check(
                unsafe {
                    q4_cuda_qmatvec_batched(
                        ffn.gate_inp.ptr(),
                        ffn.gate_inp.type_id(),
                        self.scratch.cur.as_f32_ptr(),
                        self.scratch.moe_router.as_f32_ptr(),
                        self.hp.n_expert as i32,
                        n_embd as i32,
                        t as i32,
                        1.0,
                    )
                },
                "moe_router",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_moe_router_topk(
                        self.scratch.moe_router.as_f32_ptr(),
                        self.scratch.moe_top_idx.as_i32_ptr(),
                        self.scratch.moe_top_w.as_f32_ptr(),
                        self.hp.n_expert as i32,
                        self.hp.n_expert_used as i32,
                        t as i32,
                    )
                },
                "moe_topk",
            )?;
            match &ffn.gate_up_exps {
                MergedOrSplit::Split(wg, wu) => {
                    cuda_check(
                        unsafe {
                            q4_cuda_moe_gate_up_swiglu(
                                wg.ptr(),
                                wg.type_id(),
                                wu.ptr(),
                                wu.type_id(),
                                self.scratch.cur.as_f32_ptr(),
                                self.scratch.moe_top_idx.as_i32_ptr(),
                                self.scratch.moe_h.as_f32_ptr(),
                                self.hp.n_ff_exp as i32,
                                n_embd as i32,
                                self.hp.n_expert_used as i32,
                                t as i32,
                            )
                        },
                        "moe_gate_up",
                    )?;
                }
                MergedOrSplit::Merged(wgu) => {
                    cuda_check(
                        unsafe {
                            q4_cuda_moe_gate_up_merged_swiglu(
                                wgu.ptr(),
                                wgu.type_id(),
                                self.scratch.cur.as_f32_ptr(),
                                self.scratch.moe_top_idx.as_i32_ptr(),
                                self.scratch.moe_h.as_f32_ptr(),
                                self.hp.n_ff_exp as i32,
                                n_embd as i32,
                                self.hp.n_expert_used as i32,
                                t as i32,
                            )
                        },
                        "moe_gate_up_merged",
                    )?;
                }
            }
            cuda_check(
                unsafe {
                    q4_cuda_moe_down_accum(
                        ffn.down_exps.ptr(),
                        ffn.down_exps.type_id(),
                        self.scratch.moe_h.as_f32_ptr(),
                        self.scratch.moe_top_idx.as_i32_ptr(),
                        self.scratch.moe_top_w.as_f32_ptr(),
                        self.scratch.block_out.as_f32_ptr(),
                        n_embd as i32,
                        self.hp.n_ff_exp as i32,
                        self.hp.n_expert_used as i32,
                        t as i32,
                    )
                },
                "moe_down",
            )?;

            // Shared expert + sigmoid gate
            let n_sh = self.hp.n_ff_shexp;
            cuda_check(
                unsafe {
                    q4_cuda_qmatvec_batched(
                        ffn.shexp_gate.ptr(),
                        ffn.shexp_gate.type_id(),
                        self.scratch.cur.as_f32_ptr(),
                        self.scratch.sh_gate.as_f32_ptr(),
                        n_sh as i32,
                        n_embd as i32,
                        t as i32,
                        1.0,
                    )
                },
                "shexp_gate",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_qmatvec_batched(
                        ffn.shexp_up.ptr(),
                        ffn.shexp_up.type_id(),
                        self.scratch.cur.as_f32_ptr(),
                        self.scratch.sh_up.as_f32_ptr(),
                        n_sh as i32,
                        n_embd as i32,
                        t as i32,
                        1.0,
                    )
                },
                "shexp_up",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_swiglu(
                        self.scratch.sh_gate.as_f32_ptr(),
                        self.scratch.sh_up.as_f32_ptr(),
                        self.scratch.sh_h.as_f32_ptr(),
                        (t * n_sh) as i32,
                    )
                },
                "shexp_swiglu",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_qmatvec_batched(
                        ffn.shexp_down.ptr(),
                        ffn.shexp_down.type_id(),
                        self.scratch.sh_h.as_f32_ptr(),
                        self.scratch.sh_out.as_f32_ptr(),
                        n_embd as i32,
                        n_sh as i32,
                        t as i32,
                        1.0,
                    )
                },
                "shexp_down",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_qmatvec_batched(
                        ffn.shexp_gate_inp.ptr(),
                        ffn.shexp_gate_inp.type_id(),
                        self.scratch.cur.as_f32_ptr(),
                        self.scratch.sh_gate_in.as_f32_ptr(),
                        1,
                        n_embd as i32,
                        t as i32,
                        1.0,
                    )
                },
                "shexp_gate_inp",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_add_shared_expert(
                        self.scratch.block_out.as_f32_ptr(),
                        self.scratch.sh_out.as_f32_ptr(),
                        self.scratch.sh_gate_in.as_f32_ptr(),
                        n_embd as i32,
                        t as i32,
                    )
                },
                "add_shexp",
            )?;

            // 3g. Post-FFN HC combine
            cuda_check(
                unsafe {
                    q4_cuda_hc_post_combine(
                        self.scratch.res_hc.as_f32_ptr(),
                        self.scratch.block_out.as_f32_ptr(),
                        self.scratch.hc_inject.as_f32_ptr(),
                        n_embd as i32,
                        hc as i32,
                        t as i32,
                    )
                },
                "hc_ffn_combine",
            )?;
        }

        // Update pooled_blocks watermark once all QSA layers advanced
        self.state.pooled_blocks = (start_pos + t) / self.hp.indexer_compress_ratio.max(1);

        // 4. Final HC head norm/mix + output projection (only for last token when requested)
        if compute_logits {
            // Copy last token's res_hc [hc_dim] into slot 0 of xn/res_hc for single-token head mix
            if t > 1 {
                unsafe {
                    cuda_check(
                        cudaMemcpy(
                            self.scratch.res_hc.as_f32_ptr() as *mut _,
                            self.scratch.res_hc.as_f32_ptr().add((t - 1) * hc_dim) as *const _,
                            hc_dim * 4,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        ),
                        "copy_last_res_hc",
                    )?;
                }
            }
            cuda_check(
                unsafe {
                    q4_cuda_grouped_rmsnorm(
                        self.scratch.res_hc.as_f32_ptr(),
                        self.weights.hc_head_norm.ptr(),
                        self.weights.hc_head_norm.type_id(),
                        self.scratch.xn.as_f32_ptr(),
                        n_embd as i32,
                        hc as i32,
                        hc as i32,
                        1,
                        eps,
                    )
                },
                "head_norm",
            )?;
            let inv_hc = 1.0f32 / (hc as f32);
            cuda_check(
                unsafe {
                    q4_cuda_qmatvec_batched(
                        self.weights.hc_head_down.ptr(),
                        self.weights.hc_head_down.type_id(),
                        self.scratch.xn.as_f32_ptr(),
                        self.scratch.hc_lo_only.as_f32_ptr(),
                        hc_lr as i32,
                        hc_dim as i32,
                        1,
                        inv_hc,
                    )
                },
                "head_down",
            )?;
            cuda_check(
                unsafe { q4_cuda_silu_inplace(self.scratch.hc_lo_only.as_f32_ptr(), hc_lr as i32) },
                "head_silu",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_qmatvec_batched(
                        self.weights.hc_head_up.ptr(),
                        self.weights.hc_head_up.type_id(),
                        self.scratch.hc_lo_only.as_f32_ptr(),
                        self.scratch.hc_gate.as_f32_ptr(),
                        hc_dim as i32,
                        hc_lr as i32,
                        1,
                        1.0,
                    )
                },
                "head_up",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_hc_pre_gated(
                        self.scratch.xn.as_f32_ptr(),
                        self.scratch.hc_gate.as_f32_ptr(),
                        self.scratch.cur.as_f32_ptr(),
                        n_embd as i32,
                        hc as i32,
                        1,
                    )
                },
                "head_pre_gated",
            )?;
            cuda_check(
                unsafe {
                    q4_cuda_qmatvec_batched(
                        self.weights.output.ptr(),
                        self.weights.output.type_id(),
                        self.scratch.cur.as_f32_ptr(),
                        self.scratch.logits_gpu.as_f32_ptr(),
                        self.hp.vocab_size as i32,
                        n_embd as i32,
                        1,
                        1.0,
                    )
                },
                "lm_head",
            )?;
            let out_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    self.host_logits.as_mut_ptr() as *mut u8,
                    self.host_logits.len() * 4,
                )
            };
            self.scratch.logits_gpu.copy_to_host(out_bytes)?;
        }

        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    fn forward_chunk(
        &mut self,
        _chunk: &[u32],
        _start_pos: usize,
        _prev_tokens: &[i32],
        _compute_logits: bool,
    ) -> Result<()> {
        bail!("CUDA disabled")
    }

    fn prefill_range(&mut self, full_tokens: &[u32], from_pos: usize) -> Result<()> {
        let n_prev = self.hp.ple_ngram_size.saturating_sub(1);
        let mut pos = from_pos;
        while pos < full_tokens.len() {
            let end = (pos + MAX_CHUNK_TOKENS).min(full_tokens.len());
            let is_last = end == full_tokens.len();
            let mut prev = vec![-1i32; n_prev];
            for k in 0..n_prev {
                let back = n_prev - k;
                if pos >= back {
                    prev[k] = full_tokens[pos - back] as i32;
                }
            }
            self.forward_chunk(&full_tokens[pos..end], pos, &prev, is_last)?;
            pos = end;
        }
        self.state.active_tokens = full_tokens.to_vec();
        Ok(())
    }
}

impl InferenceEngine for NativeCudaEngine {
    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn tokenize_text(&mut self, text: &str, _parse_special: bool) -> Result<Option<Vec<u32>>> {
        Ok(Some(self.tokenizer.encode_ordinary(text)?))
    }

    fn format_chat(
        &mut self,
        messages: &[crate::chat::ChatMessage],
        tools: &[crate::chat::ToolSchema],
        effort: crate::chat::ReasoningEffort,
        preserve_thinking: bool,
        add_generation_prompt: bool,
    ) -> Result<Option<crate::engine::FormattedPrompt>> {
        let tokens = self.tokenizer.encode_chat(
            messages,
            tools,
            effort,
            preserve_thinking,
            add_generation_prompt,
        )?;
        Ok(Some(crate::engine::FormattedPrompt {
            tokens,
            additional_stops: Vec::new(),
            format_name: "qwen4-native".to_string(),
        }))
    }

    fn parse_chat_output(
        &mut self,
        raw: &str,
        _token_ids: &[u32],
        effort: crate::chat::ReasoningEffort,
    ) -> Result<Option<crate::chat::ParsedAssistantOutput>> {
        Ok(Some(crate::chat::parse_qwen4_output(raw, effort)?))
    }

    fn reconcile_and_prefill(&mut self, tokens: &[u32]) -> Result<ReconcileReport> {
        let prev_len = self.state.active_tokens.len();
        let cur_len = tokens.len();
        let common = longest_common_prefix(&self.state.active_tokens, tokens);

        let mut restore_ms = 0.0;
        let mut replay_ms = 0.0;
        let mut restored_pos = 0usize;
        let mut ckpt_hit = false;
        let mut fresh = false;

        match self.info.cache_policy {
            CachePolicy::FreshPrefill => {
                self.state.clear()?;
                fresh = true;
            }
            CachePolicy::OrdinaryPrefix => {
                if common == prev_len && prev_len > 0 && cur_len > prev_len {
                    restored_pos = prev_len;
                } else if common == prev_len && prev_len == cur_len && prev_len > 0 {
                    restored_pos = cur_len;
                } else {
                    self.state.clear()?;
                    fresh = true;
                }
            }
            CachePolicy::CheckpointAware => {
                if common == prev_len && prev_len > 0 && cur_len >= prev_len {
                    // Pure append or exact match: reuse live state directly with zero rollback/replay
                    restored_pos = prev_len;
                } else if let Some(ck_tokens_len) = self
                    .checkpoints
                    .find_best_compatible(tokens, &self.state.active_tokens)
                    .map(|c| c.tokens.len())
                {
                    // Restore matching bounded checkpoint + O(1) QSA KV truncate
                    cuda_sync()?;
                    let tr0 = Instant::now();
                    let best = self
                        .checkpoints
                        .find_best_compatible(tokens, &self.state.active_tokens)
                        .unwrap();
                    let ok = self
                        .state
                        .restore_checkpoint_prefix(best, self.hp.indexer_compress_ratio)?;
                    cuda_sync()?;
                    restore_ms = tr0.elapsed().as_secs_f64() * 1000.0;
                    if ok {
                        restored_pos = ck_tokens_len;
                        ckpt_hit = true;
                    } else {
                        self.state.clear()?;
                        fresh = true;
                    }
                } else {
                    self.state.clear()?;
                    fresh = true;
                }
            }
        }

        let replayed = cur_len.saturating_sub(restored_pos);
        if replayed > 0 {
            cuda_sync()?;
            let tp0 = Instant::now();
            self.prefill_range(tokens, restored_pos)?;
            cuda_sync()?;
            replay_ms = tp0.elapsed().as_secs_f64() * 1000.0;
        }

        Ok(ReconcileReport {
            previous_tokens: prev_len,
            current_tokens: cur_len,
            common_prefix_tokens: common,
            restored_checkpoint_tokens: restored_pos,
            replayed_tokens: replayed,
            restore_ms,
            replay_ms,
            checkpoint_hit: ckpt_hit,
            fresh_prefill: fresh,
        })
    }

    fn generate(
        &mut self,
        tokens: &[u32],
        sampling: &SamplingParams,
        cancel: &Arc<AtomicBool>,
        on_token: &mut dyn FnMut(u32, &str),
    ) -> Result<GenerateResult> {
        let t_turn0 = Instant::now();
        let reconcile = self.reconcile_and_prefill(tokens)?;
        let mut rng = Rng::from_seed(sampling.seed);

        let mut gen_ids = Vec::new();
        let mut text = String::new();
        let mut itl_ms = Vec::new();
        let mut ttft_ms = 0.0;
        let mut decode_steps_done = 0usize;
        let mut t_decode0 = Instant::now();
        let mut t_last_tok = Instant::now();
        let mut finish_reason = "length".to_string();
        let n_prev = self.hp.ple_ngram_size.saturating_sub(1);

        for step in 0..sampling.max_tokens {
            if cancel.load(Ordering::Relaxed) {
                finish_reason = "cancelled".to_string();
                break;
            }
            cuda_sync()?;
            let next_id = sample_token(&self.host_logits, sampling, &mut rng);
            let now = Instant::now();
            if step == 0 {
                ttft_ms = now.duration_since(t_turn0).as_secs_f64() * 1000.0;
                t_decode0 = now;
                t_last_tok = now;
            } else {
                itl_ms.push(now.duration_since(t_last_tok).as_secs_f64() * 1000.0);
                t_last_tok = now;
            }

            if self.tokenizer.is_stop_token(next_id) {
                finish_reason = "stop".to_string();
                break;
            }

            let piece = String::from_utf8_lossy(self.tokenizer.decode_token_bytes(next_id)).into_owned();
            on_token(next_id, &piece);
            gen_ids.push(next_id);
            text.push_str(&piece);

            let pos = self.state.active_tokens.len();
            if pos + 2 >= self.state.max_ctx {
                finish_reason = "context_limit".to_string();
                break;
            }
            let mut prev = vec![-1i32; n_prev];
            for k in 0..n_prev {
                let back = n_prev - k;
                if pos >= back {
                    prev[k] = self.state.active_tokens[pos - back] as i32;
                }
            }
            self.forward_chunk(&[next_id], pos, &prev, true)?;
            cuda_sync()?;
            self.state.active_tokens.push(next_id);
            decode_steps_done += 1;
        }

        let decode_ms = if decode_steps_done > 0 {
            t_decode0.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let prefill_tps = if reconcile.replay_ms > 0.0 {
            (reconcile.replayed_tokens as f64) * 1000.0 / reconcile.replay_ms
        } else {
            0.0
        };
        let decode_tps = if decode_ms > 0.0 && decode_steps_done > 0 {
            (decode_steps_done as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        let (vram_used_bytes, vram_total_bytes) = cuda_mem_info();

        let metrics = TurnMetrics {
            backend: BackendKind::NativeCuda.label().to_string(),
            prompt_tokens: tokens.len(),
            cached_prefix_tokens: reconcile.restored_checkpoint_tokens,
            replayed_tokens: reconcile.replayed_tokens,
            newly_prefilled_tokens: reconcile.replayed_tokens,
            generated_tokens: gen_ids.len(),
            ttft_ms,
            prefill_ms: reconcile.replay_ms,
            decode_ms,
            restore_ms: reconcile.restore_ms,
            ipc_overhead_ms: 0.0,
            prefill_tok_per_s: prefill_tps,
            decode_tok_per_s: decode_tps,
            inter_token_latencies_ms: itl_ms,
            checkpoint_count: self.checkpoints.len(),
            checkpoint_memory_bytes: self.checkpoints.used_bytes(),
            vram_used_bytes,
            vram_total_bytes,
            ram_rss_bytes: query_process_rss_bytes(),
        };

        Ok(GenerateResult {
            generated_token_ids: gen_ids,
            text,
            finish_reason,
            reconcile,
            metrics,
        })
    }

    fn eval_logits(&mut self, tokens: &[u32]) -> Result<(Vec<f32>, ReconcileReport)> {
        let rec = self.reconcile_and_prefill(tokens)?;
        Ok((self.host_logits.clone(), rec))
    }

    fn save_checkpoint(&mut self, label: &str) -> Result<Option<CheckpointSummary>> {
        if self.info.cache_policy != CachePolicy::CheckpointAware || self.state.active_tokens.is_empty() {
            return Ok(None);
        }
        let est_sz = self.state.checkpoint_byte_size();
        if est_sz == 0 || est_sz > self.checkpoints.budget_bytes() {
            return Ok(None);
        }
        cuda_sync()?;
        let t0 = Instant::now();
        let ck = self.state.capture_checkpoint(0, label)?;
        cuda_sync()?;
        let mut summary = self.checkpoints.insert(ck, 0.0);
        let save_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(ref mut s) = summary {
            s.save_ms = save_ms;
        }
        Ok(summary)
    }

    fn list_checkpoints(&self) -> Vec<CheckpointSummary> {
        self.checkpoints.summaries()
    }

    fn reset_state(&mut self) -> Result<()> {
        self.state.clear()?;
        self.checkpoints.clear();
        Ok(())
    }

    fn set_cache_policy(&mut self, policy: CachePolicy) {
        self.info.cache_policy = policy;
    }
}
