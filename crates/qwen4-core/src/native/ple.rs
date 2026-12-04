use crate::gguf::{GgmlType, GgufModel, Qwen4HParams};
use anyhow::{Context, Result, bail};
use half::f16;

/// Exact ggml IQ4_NL 4-bit non-linear quantization codebook (`kvalues_iq4nl`).
pub const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Computes the exact Qwen4 PLE n-gram hash row indices for a sequence of `tokens` given the
/// preceding `prev_tokens` (oldest-first, length `ngram_size - 1`; use `-1` before sequence start).
/// Matches `llm_graph_input_qwen4exp_ple::set_input` in `llama_qwen4exp.cpp:1344-1370`.
pub fn compute_ple_row_indices(
    hp: &Qwen4HParams,
    tokens: &[u32],
    prev_tokens: &[i32],
) -> Vec<u32> {
    let n_tokens = tokens.len();
    let n_gram = hp.ple_ngram_size;
    let n_heads = hp.ple_n_heads;
    let per_gram = hp.ple_heads_per_ngram;
    let eos = hp.ple_eos_token_id as i64;
    let n_prev = n_gram.saturating_sub(1);

    let mut out = vec![0u32; n_tokens * n_heads];
    if n_heads == 0 || n_gram < 2 {
        return out;
    }

    let mut ctx = vec![0i64; n_gram];
    for i in 0..n_tokens {
        ctx[0] = tokens[i] as i64;
        let mut cut = false;
        for s in 1..n_gram {
            let pred: i64 = if cut {
                -1
            } else if i >= s {
                tokens[i - s] as i64
            } else {
                let back = s - i; // 1..=n_prev
                if back <= prev_tokens.len() {
                    prev_tokens[prev_tokens.len() - back] as i64
                } else {
                    -1
                }
            };
            cut = cut || pred < 0 || pred == eos;
            ctx[s] = if cut { eos } else { pred };
        }

        for n in 2..=n_gram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(hp.ple_layer_multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(hp.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let vocab = hp.ple_head_vocab_sizes[h_i] as u64;
                let offset = hp.ple_head_offsets[h_i] as u64;
                out[i * n_heads + h_i] = ((mixed % vocab) + offset) as u32;
            }
        }
    }
    let _ = n_prev;
    out
}

/// Dequantizes a single row of length `n_cols` from `row_bytes` according to `ggml_type`.
pub fn dequantize_row_to_f32(ggml_type: GgmlType, row_bytes: &[u8], out: &mut [f32]) -> Result<()> {
    let n = out.len();
    match ggml_type {
        GgmlType::F32 => {
            for (i, c) in row_bytes.chunks_exact(4).take(n).enumerate() {
                out[i] = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (i, c) in row_bytes.chunks_exact(2).take(n).enumerate() {
                out[i] = f16::from_le_bytes(c.try_into().unwrap()).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (i, c) in row_bytes.chunks_exact(2).take(n).enumerate() {
                let bits = (u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16;
                out[i] = f32::from_bits(bits);
            }
        }
        GgmlType::Q8_0 => {
            // Block: f16 d (2B) + 32 x i8 qs (32B) = 34B
            let n_blocks = n / 32;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * 34..(b + 1) * 34];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    dst[j] = d * (blk[2 + j] as i8 as f32);
                }
            }
        }
        GgmlType::Q4_0 => {
            let n_blocks = n / 32;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[2 + j];
                    dst[j] = d * ((byte & 0x0F) as i32 - 8) as f32;
                    dst[j + 16] = d * ((byte >> 4) as i32 - 8) as f32;
                }
            }
        }
        GgmlType::Q5_0 => {
            // Block: f16 d (2B) + u32 qh (4B) + 16B qs = 22B
            let n_blocks = n / 32;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * 22..(b + 1) * 22];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[6 + j];
                    let xh_0 = (((qh >> j) & 1) << 4) as i32;
                    let xh_1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                    dst[j] = d * (((byte & 0x0F) as i32 | xh_0) - 16) as f32;
                    dst[j + 16] = d * (((byte >> 4) as i32 | xh_1) - 16) as f32;
                }
            }
        }
        GgmlType::Q4K => {
            let n_blocks = n / 256;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * 144..(b + 1) * 144];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let get_sm = |j: usize| -> (u8, u8) {
                    if j < 4 {
                        (sc[j] & 63, sc[j + 4] & 63)
                    } else {
                        ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
                    }
                };
                for j in 0..4 {
                    let (s0, m0) = get_sm(2 * j);
                    let (s1, m1) = get_sm(2 * j + 1);
                    let d0 = d * s0 as f32;
                    let min0 = dmin * m0 as f32;
                    let d1 = d * s1 as f32;
                    let min1 = dmin * m1 as f32;
                    for l in 0..32 {
                        let q = qs[j * 32 + l];
                        dst[j * 64 + l] = d0 * (q & 0x0F) as f32 - min0;
                        dst[j * 64 + 32 + l] = d1 * (q >> 4) as f32 - min1;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            let n_blocks = n / 256;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * 176..(b + 1) * 176];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let dst = &mut out[b * 256..(b + 1) * 256];
                let get_sm = |j: usize| -> (u8, u8) {
                    if j < 4 {
                        (sc[j] & 63, sc[j + 4] & 63)
                    } else {
                        ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
                    }
                };
                for j in 0..4 {
                    let (s0, m0) = get_sm(2 * j);
                    let (s1, m1) = get_sm(2 * j + 1);
                    let d0 = d * s0 as f32;
                    let min0 = dmin * m0 as f32;
                    let d1 = d * s1 as f32;
                    let min1 = dmin * m1 as f32;
                    let u0 = 1u8 << (2 * j);
                    let u1 = 1u8 << (2 * j + 1);
                    for l in 0..32 {
                        let q = qs[j * 32 + l];
                        let q0 = (q & 0x0F) + if (qh[l] & u0) != 0 { 16 } else { 0 };
                        let q1 = (q >> 4) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        dst[j * 64 + l] = d0 * q0 as f32 - min0;
                        dst[j * 64 + 32 + l] = d1 * q1 as f32 - min1;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            let n_blocks = n / 256;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * 210..(b + 1) * 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                let dst = &mut out[b * 256..(b + 1) * 256];
                for hi in 0..2 {
                    let qlp = &ql[hi * 64..];
                    let qhp = &qh[hi * 32..];
                    let scp = &sc[hi * 8..];
                    let dp = &mut dst[hi * 128..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((qlp[l] & 0x0F) | (((qhp[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) as i32 - 32;
                        dp[l] = d * (scp[is] as i8 as f32) * (q1 as f32);
                        dp[l + 32] = d * (scp[is + 2] as i8 as f32) * (q2 as f32);
                        dp[l + 64] = d * (scp[is + 4] as i8 as f32) * (q3 as f32);
                        dp[l + 96] = d * (scp[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::IQ4NL => {
            // Block: f16 d (2B) + 16B packed nibbles (low nibbles -> 0..16, high nibbles -> 16..32)
            let n_blocks = n / 32;
            for b in 0..n_blocks {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[2 + j];
                    let lo = (byte & 0x0F) as usize;
                    let hi = (byte >> 4) as usize;
                    dst[j] = d * (KVALUES_IQ4_NL[lo] as f32);
                    dst[j + 16] = d * (KVALUES_IQ4_NL[hi] as f32);
                }
            }
        }
        other => bail!("unsupported host gather tensor type for PLE/embd: {:?}", other),
    }
    Ok(())
}

/// Host-side mmap-backed PLE n-gram table handle (keeps the ~20B table out of 32GB VRAM).
pub struct HostPleTable<'a> {
    pub ggml_type: GgmlType,
    pub head_dim: usize,
    pub n_rows: usize,
    pub row_bytes: usize,
    pub scale: f32,
    pub data: &'a [u8],
}

impl<'a> HostPleTable<'a> {
    pub fn from_gguf(gguf: &'a GgufModel, hp: &Qwen4HParams) -> Result<Option<Self>> {
        if hp.ple_n_heads == 0 {
            return Ok(None);
        }
        let info = gguf
            .tensors
            .get("per_layer_token_embd.weight")
            .context("GGUF declares PLE layers but is missing per_layer_token_embd.weight")?;
        let head_dim = info.dims[0] as usize;
        let n_rows = info.dims[1] as usize;
        let (blk_e, blk_b) = info.ggml_type.block_layout();
        let row_bytes = ((head_dim as u64 / blk_e) * blk_b) as usize;
        let data = gguf.tensor_bytes("per_layer_token_embd.weight")?;
        let scale = if let Ok(sbytes) = gguf.tensor_bytes("per_layer_token_embd.scale") {
            if sbytes.len() >= 4 {
                f32::from_le_bytes(sbytes[0..4].try_into().unwrap())
            } else {
                1.0
            }
        } else {
            1.0
        };
        Ok(Some(Self {
            ggml_type: info.ggml_type,
            head_dim,
            n_rows,
            row_bytes,
            scale,
            data,
        }))
    }

    /// Gathers and dequantizes `[n_heads * head_dim, tokens.len()]` F32 into `out`.
    pub fn gather_tokens(
        &self,
        hp: &Qwen4HParams,
        tokens: &[u32],
        prev_tokens: &[i32],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let row_idxs = compute_ple_row_indices(hp, tokens, prev_tokens);
        let total_floats = row_idxs.len() * self.head_dim;
        out.resize(total_floats, 0.0);

        // Issue OS page prefetch hints only when backed by a large multi-GB mmap table
        #[cfg(target_os = "linux")]
        if self.data.len() >= 64 * 1024 * 1024 {
            for &r in &row_idxs {
                let off = (r as usize) * self.row_bytes;
                if off + self.row_bytes <= self.data.len() {
                    let page_off = off & !4095usize;
                    let page_len = ((off + self.row_bytes) - page_off + 4095) & !4095usize;
                    unsafe {
                        libc::madvise(
                            self.data.as_ptr().add(page_off) as *mut libc::c_void,
                            page_len,
                            libc::MADV_WILLNEED,
                        );
                    }
                }
            }
        }

        for (slot, &r) in row_idxs.iter().enumerate() {
            let r_usize = r as usize;
            if r_usize >= self.n_rows {
                bail!("PLE row index {r_usize} out of bounds (n_rows={})", self.n_rows);
            }
            let off = r_usize * self.row_bytes;
            let row_slice = &self.data[off..off + self.row_bytes];
            let dst = &mut out[slot * self.head_dim..(slot + 1) * self.head_dim];
            dequantize_row_to_f32(self.ggml_type, row_slice, dst)?;
            if self.scale != 1.0 {
                for v in dst.iter_mut() {
                    *v *= self.scale;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq4_nl_dequant_matches_codebook() {
        // scale = 1.0 (0x3C00), all nibbles = 0 -> lo=0 (-127), hi=0 (-127)
        let mut blk = [0u8; 18];
        blk[0] = 0x00;
        blk[1] = 0x3C;
        blk[2] = 0xF8; // lo=8 (+1), hi=15 (+113)
        let mut out = [0.0f32; 32];
        dequantize_row_to_f32(GgmlType::IQ4NL, &blk, &mut out).unwrap();
        assert_eq!(out[0], 1.0);
        assert_eq!(out[16], 113.0);
        assert_eq!(out[1], -127.0);
    }
}
