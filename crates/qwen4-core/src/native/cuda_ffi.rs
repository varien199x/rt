#![allow(dead_code)]

use anyhow::{Result, bail};
use std::ffi::c_void;
use std::ptr;

pub const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    pub fn cudaFree(dev_ptr: *mut c_void) -> i32;
    pub fn cudaMemset(dev_ptr: *mut c_void, value: i32, count: usize) -> i32;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
    pub fn cudaDeviceSynchronize() -> i32;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;

    pub fn q4_cuda_qmatvec_batched(
        w: *const c_void,
        w_type: i32,
        x: *const f32,
        y: *mut f32,
        n: i32,
        k: i32,
        t: i32,
        scale: f32,
    ) -> i32;
    pub fn q4_cuda_grouped_rmsnorm(
        x: *const f32,
        w: *const c_void,
        w_type: i32,
        out: *mut f32,
        dim: i32,
        n_groups: i32,
        w_groups: i32,
        t: i32,
        eps: f32,
    ) -> i32;
    pub fn q4_cuda_hc_init(emb: *const f32, res_hc: *mut f32, n_embd: i32, hc: i32, t: i32) -> i32;
    pub fn q4_cuda_hc_pre_gated(
        xn: *const f32,
        gate: *const f32,
        mixed: *mut f32,
        n_embd: i32,
        hc: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_hc_post_combine(
        res_hc: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        n_embd: i32,
        hc: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_silu_inplace(x: *mut f32, n: i32) -> i32;
    pub fn q4_cuda_split_hc_lo_inject_silu(
        packed: *const f32,
        lo_out: *mut f32,
        inject_out: *mut f32,
        hc_lr: i32,
        hc: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_pack_gdn_ba(
        beta_in: *const f32,
        alpha_in: *const f32,
        ba_out: *mut f32,
        nv: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_swiglu(gate: *const f32, up: *const f32, out: *mut f32, n: i32) -> i32;
    pub fn q4_cuda_ple_gate_value(
        key_norm: *const f32,
        query_norm: *const f32,
        value: *const f32,
        gated: *mut f32,
        n_embd: i32,
        hc: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_ple_dilated_conv_add(
        state: *mut f32,
        x: *const f32,
        w: *const c_void,
        w_type: i32,
        gated: *const f32,
        res_hc: *mut f32,
        channels: i32,
        t: i32,
        kern: i32,
        dil: i32,
    ) -> i32;
    pub fn q4_cuda_gdn_beta_gate(
        ba: *const f32,
        ssm_dt: *const f32,
        ssm_a: *const f32,
        beta_out: *mut f32,
        gate_out: *mut f32,
        h: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_gdn_conv1d_silu(
        conv_state: *mut f32,
        qkv_in: *const f32,
        conv_w: *const f32,
        qkv_out: *mut f32,
        conv_dim: i32,
        t: i32,
        kern: i32,
        qkvz_stride: i32,
    ) -> i32;
    pub fn q4_cuda_gdn_l2_norm_qk(
        qkv: *mut f32,
        conv_dim: i32,
        head_dim: i32,
        n_k_heads: i32,
        t: i32,
        eps: f32,
    ) -> i32;
    pub fn q4_cuda_gdn_recurrence(
        qkv: *const f32,
        gate: *const f32,
        beta: *const f32,
        state: *mut f32,
        out: *mut f32,
        conv_dim: i32,
        n_k_heads: i32,
        n_v_heads: i32,
        head_dim: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_gdn_norm_sigmoid_gate(
        x: *const f32,
        z: *const f32,
        w: *const c_void,
        w_type: i32,
        out: *mut f32,
        n_v_heads: i32,
        head_dim: i32,
        z_stride: i32,
        z_offset: i32,
        t: i32,
        eps: f32,
    ) -> i32;
    pub fn q4_cuda_neox_partial_rope(
        vec: *mut f32,
        n_heads: i32,
        head_dim: i32,
        rope_dim: i32,
        start_pos: i32,
        pos_step: i32,
        t: i32,
        rope_theta: f32,
    ) -> i32;
    pub fn q4_cuda_split_q_gate(
        q_full: *const f32,
        q_out: *mut f32,
        gate_out: *mut f32,
        n_head: i32,
        head_dim: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_store_kv_f16(
        k_cur: *const f32,
        v_cur: *const f32,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        n_kv: i32,
        head_dim: i32,
        start_pos: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_qsa_pool_blocks(
        idx_k_raw_cache: *const f32,
        idx_k_norm_w: *const c_void,
        w_type: i32,
        idx_k_pool_cache: *mut f32,
        first_block: i32,
        n_new_blocks: i32,
        kpool: i32,
        idx_dim: i32,
        rope_dim: i32,
        rope_theta: f32,
        eps: f32,
    ) -> i32;
    pub fn q4_cuda_qsa_indexer_scores(
        idx_q: *const f32,
        idx_k_pool: *const f32,
        scores: *mut f32,
        n_blocks: i32,
        n_idx_h: i32,
        idx_dim: i32,
        kpool: i32,
        start_pos: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_qsa_select_topk_blocks(
        scores: *const f32,
        sel_blocks: *mut i32,
        n_blocks: i32,
        top_k: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_qsa_sparse_gqa_gated(
        q: *const f32,
        gate: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        sel_blocks: *const i32,
        n_sel_blocks: i32,
        out: *mut f32,
        n_head: i32,
        n_kv: i32,
        head_dim: i32,
        kpool: i32,
        start_pos: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_moe_router_topk(
        logits: *const f32,
        top_idx: *mut i32,
        top_w: *mut f32,
        n_expert: i32,
        top_k: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_moe_gate_up_swiglu(
        w_gate: *const c_void,
        gate_type: i32,
        w_up: *const c_void,
        up_type: i32,
        x: *const f32,
        top_idx: *const i32,
        h_out: *mut f32,
        n_ff: i32,
        n_embd: i32,
        top_k: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_moe_gate_up_merged_swiglu(
        w_gate_up: *const c_void,
        w_type: i32,
        x: *const f32,
        top_idx: *const i32,
        h_out: *mut f32,
        n_ff: i32,
        n_embd: i32,
        top_k: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_moe_down_accum(
        w_down: *const c_void,
        down_type: i32,
        h_in: *const f32,
        top_idx: *const i32,
        top_w: *const f32,
        y_out: *mut f32,
        n_embd: i32,
        n_ff: i32,
        top_k: i32,
        t: i32,
    ) -> i32;
    pub fn q4_cuda_add_shared_expert(
        moe_out: *mut f32,
        sh_out: *const f32,
        sh_gate: *const f32,
        n_embd: i32,
        t: i32,
    ) -> i32;
}

#[inline]
pub fn cuda_check(rc: i32, ctx: &str) -> Result<()> {
    if rc != 0 {
        bail!("CUDA error {rc} in {ctx}");
    }
    Ok(())
}

/// Owned GPU allocation with explicit RAII Drop (Zig-like explicit lifetime, zero GC/pool magic).
pub struct GpuBuf {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for GpuBuf {}

impl GpuBuf {
    #[cfg(feature = "cuda")]
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr: *mut c_void = ptr::null_mut();
        if bytes > 0 {
            let rc = unsafe { cudaMalloc(&mut ptr, bytes) };
            cuda_check(rc, &format!("cudaMalloc({bytes})"))?;
        }
        Ok(Self { ptr, bytes })
    }

    #[cfg(not(feature = "cuda"))]
    pub fn alloc(_bytes: usize) -> Result<Self> {
        bail!("qwen4-core built without `--features cuda`")
    }

    #[cfg(feature = "cuda")]
    pub fn alloc_zeroed(bytes: usize) -> Result<Self> {
        let buf = Self::alloc(bytes)?;
        buf.zero()?;
        Ok(buf)
    }

    #[cfg(not(feature = "cuda"))]
    pub fn alloc_zeroed(_bytes: usize) -> Result<Self> {
        bail!("qwen4-core built without `--features cuda`")
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn as_f32_ptr(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    pub fn as_i32_ptr(&self) -> *mut i32 {
        self.ptr as *mut i32
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    #[cfg(feature = "cuda")]
    pub fn zero(&self) -> Result<()> {
        if self.bytes > 0 {
            let rc = unsafe { cudaMemset(self.ptr, 0, self.bytes) };
            cuda_check(rc, "cudaMemset")?;
        }
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    pub fn zero(&self) -> Result<()> {
        bail!("CUDA disabled")
    }

    #[cfg(feature = "cuda")]
    pub fn copy_from_host(&self, src: &[u8]) -> Result<()> {
        if src.len() > self.bytes {
            bail!("H2D copy overflow: {} > {}", src.len(), self.bytes);
        }
        if !src.is_empty() {
            let rc = unsafe {
                cudaMemcpy(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            };
            cuda_check(rc, "cudaMemcpy H2D")?;
        }
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    pub fn copy_from_host(&self, _src: &[u8]) -> Result<()> {
        bail!("CUDA disabled")
    }

    #[cfg(feature = "cuda")]
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.bytes {
            bail!("D2H copy overflow: {} > {}", dst.len(), self.bytes);
        }
        if !dst.is_empty() {
            let rc = unsafe {
                cudaMemcpy(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    dst.len(),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            };
            cuda_check(rc, "cudaMemcpy D2H")?;
        }
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    pub fn copy_to_host(&self, _dst: &mut [u8]) -> Result<()> {
        bail!("CUDA disabled")
    }

    #[cfg(feature = "cuda")]
    pub fn copy_from_host_offset(&self, byte_offset: usize, src: &[u8]) -> Result<()> {
        if byte_offset + src.len() > self.bytes {
            bail!("H2D offset copy overflow");
        }
        if !src.is_empty() {
            let rc = unsafe {
                cudaMemcpy(
                    (self.ptr as *mut u8).add(byte_offset) as *mut c_void,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            };
            cuda_check(rc, "cudaMemcpy H2D offset")?;
        }
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    pub fn copy_from_host_offset(&self, _byte_offset: usize, _src: &[u8]) -> Result<()> {
        bail!("CUDA disabled")
    }
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFree(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

#[cfg(feature = "cuda")]
pub fn cuda_sync() -> Result<()> {
    cuda_check(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")
}

#[cfg(not(feature = "cuda"))]
pub fn cuda_sync() -> Result<()> {
    bail!("CUDA disabled")
}

#[cfg(feature = "cuda")]
pub fn cuda_mem_info() -> (u64, u64) {
    let mut free = 0usize;
    let mut total = 0usize;
    if unsafe { cudaMemGetInfo(&mut free, &mut total) } == 0 {
        ((total - free) as u64, total as u64)
    } else {
        (0, 0)
    }
}

#[cfg(not(feature = "cuda"))]
pub fn cuda_mem_info() -> (u64, u64) {
    (0, 0)
}
