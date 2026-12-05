#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <float.h>

// GGML tensor type IDs matching gguf.rs
enum Q4Type : int {
    T_F32    = 0,
    T_F16    = 1,
    T_Q4_0   = 2,
    T_Q5_0   = 6,
    T_Q8_0   = 8,
    T_Q4_K   = 12,
    T_Q5_K   = 13,
    T_Q6_K   = 14,
    T_BF16   = 30,
};

struct __attribute__((packed)) block_q4_0 {
    uint16_t d;
    uint8_t qs[16];
};

struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};

struct __attribute__((packed)) block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct __attribute__((packed)) block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};

struct __attribute__((packed)) block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};

__device__ __forceinline__ float fp16_to_f32(uint16_t bits) {
    __half h;
    memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    return __int_as_float((int)u);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Computes dot(W_row, x) where W_row has `K` elements stored in GGML format `w_type`.
// Called by a single 32-thread warp (`lane = threadIdx.x & 31`).
__device__ float warp_dot_row(const uint8_t * w_row, int w_type, const float * x, int K, int lane) {
    float acc = 0.0f;
    if (w_type == T_F32) {
        const float * wf = reinterpret_cast<const float *>(w_row);
        for (int i = lane; i < K; i += 32) {
            acc += wf[i] * x[i];
        }
    } else if (w_type == T_F16) {
        const uint16_t * wh = reinterpret_cast<const uint16_t *>(w_row);
        for (int i = lane; i < K; i += 32) {
            acc += fp16_to_f32(wh[i]) * x[i];
        }
    } else if (w_type == T_BF16) {
        const uint16_t * wb = reinterpret_cast<const uint16_t *>(w_row);
        for (int i = lane; i < K; i += 32) {
            acc += bf16_to_f32(wb[i]) * x[i];
        }
    } else if (w_type == T_Q8_0) {
        const int nb = K / 32;
        for (int b = lane; b < nb; b += 32) {
            const uint8_t * blk = w_row + (size_t)b * 34;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = fp16_to_f32(d_bits);
            const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
            const float * xb = x + b * 32;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                s += (float)qs[j] * xb[j];
            }
            acc += d * s;
        }
    } else if (w_type == T_Q4_0) {
        const int nb = K / 32;
        for (int b = lane; b < nb; b += 32) {
            const uint8_t * blk = w_row + (size_t)b * 18;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = fp16_to_f32(d_bits);
            const uint8_t * qs = blk + 2;
            const float * xb = x + b * 32;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int lo = (qs[j] & 0x0F) - 8;
                int hi = (qs[j] >> 4) - 8;
                s += (float)lo * xb[j] + (float)hi * xb[j + 16];
            }
            acc += d * s;
        }
    } else if (w_type == T_Q5_0) {
        const int nb = K / 32;
        for (int b = lane; b < nb; b += 32) {
            const uint8_t * blk = w_row + (size_t)b * 22;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = fp16_to_f32(d_bits);
            uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
            const uint8_t * qs = blk + 6;
            const float * xb = x + b * 32;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int xh0 = ((qh >> j) & 1u) << 4;
                int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                int lo = ((qs[j] & 0x0F) | xh0) - 16;
                int hi = ((qs[j] >> 4) | xh1) - 16;
                s += (float)lo * xb[j] + (float)hi * xb[j + 16];
            }
            acc += d * s;
        }
    } else if (w_type == T_Q4_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = w_row + (size_t)b * 144;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t m_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            float d = fp16_to_f32(d_bits);
            float dmin = fp16_to_f32(m_bits);
            const uint8_t * scales = blk + 4;
            const uint8_t * qs = blk + 16;
            const float * xb = x + b * 256;
            // 4 chunks of 64 elements; 32 threads -> each thread handles 1 byte per chunk (2 elements)
            int l = lane;
            int chunk = 0;
            for (int is = 0; is < 8; is += 2, chunk++) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(is, scales, sc0, m0);
                get_scale_min_k4(is + 1, scales, sc1, m1);
                float d1 = d * (float)sc0;
                float min1 = dmin * (float)m0;
                float d2 = d * (float)sc1;
                float min2 = dmin * (float)m1;
                uint8_t byte = qs[chunk * 32 + l];
                float v_lo = d1 * (float)(byte & 0x0F) - min1;
                float v_hi = d2 * (float)(byte >> 4) - min2;
                acc += v_lo * xb[chunk * 64 + l] + v_hi * xb[chunk * 64 + 32 + l];
            }
        }
    } else if (w_type == T_Q5_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = w_row + (size_t)b * 176;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t m_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            float d = fp16_to_f32(d_bits);
            float dmin = fp16_to_f32(m_bits);
            const uint8_t * scales = blk + 4;
            const uint8_t * qh = blk + 16;
            const uint8_t * qs = blk + 48;
            const float * xb = x + b * 256;
            int l = lane;
            uint8_t u1 = 1, u2 = 2;
            for (int chunk = 0; chunk < 4; ++chunk) {
                int is = chunk * 2;
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(is, scales, sc0, m0);
                get_scale_min_k4(is + 1, scales, sc1, m1);
                float d1 = d * (float)sc0, min1 = dmin * (float)m0;
                float d2 = d * (float)sc1, min2 = dmin * (float)m1;
                uint8_t byte = qs[chunk * 32 + l];
                uint8_t hb = qh[l];
                int qlo = (byte & 0x0F) + ((hb & u1) ? 16 : 0);
                int qhi = (byte >> 4) + ((hb & u2) ? 16 : 0);
                acc += (d1 * (float)qlo - min1) * xb[chunk * 64 + l]
                     + (d2 * (float)qhi - min2) * xb[chunk * 64 + 32 + l];
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    } else if (w_type == T_Q6_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = w_row + (size_t)b * 210;
            const uint8_t * ql = blk;
            const uint8_t * qh = blk + 128;
            const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192);
            uint16_t d_bits = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
            float d = fp16_to_f32(d_bits);
            const float * xb = x + b * 256;
            int l = lane; // 0..31
            int is = l / 16; // 0 or 1
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint8_t * qlp = ql + half_idx * 64;
                const uint8_t * qhp = qh + half_idx * 32;
                const int8_t * scp = sc + half_idx * 8;
                const float * xbp = xb + half_idx * 128;
                int q1 = (int)((qlp[l] & 0x0F) | (((qhp[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((qlp[l + 32] & 0x0F) | (((qhp[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) - 32;
                acc += d * ((float)scp[is + 0] * (float)q1 * xbp[l + 0]
                          + (float)scp[is + 2] * (float)q2 * xbp[l + 32]
                          + (float)scp[is + 4] * (float)q3 * xbp[l + 64]
                          + (float)scp[is + 6] * (float)q4 * xbp[l + 96]);
            }
        }
    }
    return warp_reduce_sum(acc);
}

__device__ __forceinline__ size_t row_byte_stride(int w_type, int K) {
    switch (w_type) {
        case T_F32:  return (size_t)K * 4;
        case T_F16:  return (size_t)K * 2;
        case T_BF16: return (size_t)K * 2;
        case T_Q4_0: return (size_t)(K / 32) * 18;
        case T_Q5_0: return (size_t)(K / 32) * 22;
        case T_Q8_0: return (size_t)(K / 32) * 34;
        case T_Q4_K: return (size_t)(K / 256) * 144;
        case T_Q5_K: return (size_t)(K / 256) * 176;
        case T_Q6_K: return (size_t)(K / 256) * 210;
        default:     return 0;
    }
}

// Tiled multi-token quantized GEMM: reads each weight block ONCE per TILE_T tokens!
// Grid: ((N + 3) / 4, (T + TILE_T - 1) / TILE_T), Block: 128
template <int TILE_T>
__global__ void k_qmatvec_tiled(
    const uint8_t * __restrict__ W,
    int w_type,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int N,
    int K,
    int T,
    float scale
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int tok0 = blockIdx.y * TILE_T;
    if (row >= N || tok0 >= T) return;
    const int nt = min(TILE_T, T - tok0);

    const size_t stride = row_byte_stride(w_type, K);
    const uint8_t * w_row = W + (size_t)row * stride;
    const float * x_base = X + (size_t)tok0 * K;

    float acc[TILE_T];
    #pragma unroll
    for (int ti = 0; ti < TILE_T; ++ti) acc[ti] = 0.0f;

    if (w_type == T_F32) {
        const float * wf = reinterpret_cast<const float *>(w_row);
        if ((K & 3) == 0) {
            const float4 * wf4 = reinterpret_cast<const float4 *>(wf);
            const int k4 = K >> 2;
            for (int i = lane; i < k4; i += 32) {
                float4 wv = wf4[i];
                for (int ti = 0; ti < nt; ++ti) {
                    float4 xv = reinterpret_cast<const float4 *>(x_base + (size_t)ti * K)[i];
                    acc[ti] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        } else {
            for (int i = lane; i < K; i += 32) {
                float wv = wf[i];
                for (int ti = 0; ti < nt; ++ti) {
                    acc[ti] += wv * x_base[(size_t)ti * K + i];
                }
            }
        }
    } else if (w_type == T_F16) {
        const uint16_t * wh = reinterpret_cast<const uint16_t *>(w_row);
        for (int i = lane; i < K; i += 32) {
            float wv = fp16_to_f32(wh[i]);
            for (int ti = 0; ti < nt; ++ti) {
                acc[ti] += wv * x_base[(size_t)ti * K + i];
            }
        }
    } else if (w_type == T_BF16) {
        const uint16_t * wb = reinterpret_cast<const uint16_t *>(w_row);
        for (int i = lane; i < K; i += 32) {
            float wv = bf16_to_f32(wb[i]);
            for (int ti = 0; ti < nt; ++ti) {
                acc[ti] += wv * x_base[(size_t)ti * K + i];
            }
        }
    } else if (w_type == T_Q8_0) {
        const int nb = K / 32;
        for (int b = lane; b < nb; b += 32) {
            const uint8_t * blk = w_row + (size_t)b * 34;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = fp16_to_f32(d_bits);
            const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
            float s[TILE_T];
            #pragma unroll
            for (int ti = 0; ti < TILE_T; ++ti) s[ti] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                float qf = (float)qs[j];
                for (int ti = 0; ti < nt; ++ti) {
                    s[ti] += qf * x_base[(size_t)ti * K + b * 32 + j];
                }
            }
            for (int ti = 0; ti < nt; ++ti) acc[ti] += d * s[ti];
        }
    } else if (w_type == T_Q4_0) {
        const int nb = K / 32;
        for (int b = lane; b < nb; b += 32) {
            const uint8_t * blk = w_row + (size_t)b * 18;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = fp16_to_f32(d_bits);
            const uint8_t * qs = blk + 2;
            float s[TILE_T];
            #pragma unroll
            for (int ti = 0; ti < TILE_T; ++ti) s[ti] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float lo = (float)((qs[j] & 0x0F) - 8);
                float hi = (float)((qs[j] >> 4) - 8);
                for (int ti = 0; ti < nt; ++ti) {
                    const float * xb = x_base + (size_t)ti * K + b * 32;
                    s[ti] += lo * xb[j] + hi * xb[j + 16];
                }
            }
            for (int ti = 0; ti < nt; ++ti) acc[ti] += d * s[ti];
        }
    } else if (w_type == T_Q5_0) {
        const int nb = K / 32;
        for (int b = lane; b < nb; b += 32) {
            const uint8_t * blk = w_row + (size_t)b * 22;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float d = fp16_to_f32(d_bits);
            uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) | ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
            const uint8_t * qs = blk + 6;
            float s[TILE_T];
            #pragma unroll
            for (int ti = 0; ti < TILE_T; ++ti) s[ti] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int xh0 = ((qh >> j) & 1u) << 4;
                int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                float lo = (float)(((qs[j] & 0x0F) | xh0) - 16);
                float hi = (float)(((qs[j] >> 4) | xh1) - 16);
                for (int ti = 0; ti < nt; ++ti) {
                    const float * xb = x_base + (size_t)ti * K + b * 32;
                    s[ti] += lo * xb[j] + hi * xb[j + 16];
                }
            }
            for (int ti = 0; ti < nt; ++ti) acc[ti] += d * s[ti];
        }
    } else if (w_type == T_Q4_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = w_row + (size_t)b * 144;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t m_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            float d = fp16_to_f32(d_bits);
            float dmin = fp16_to_f32(m_bits);
            const uint8_t * scales = blk + 4;
            const uint8_t * qs = blk + 16;
            int chunk = 0;
            for (int is = 0; is < 8; is += 2, chunk++) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(is, scales, sc0, m0);
                get_scale_min_k4(is + 1, scales, sc1, m1);
                float d1 = d * (float)sc0, min1 = dmin * (float)m0;
                float d2 = d * (float)sc1, min2 = dmin * (float)m1;
                uint8_t byte = qs[chunk * 32 + lane];
                float v_lo = d1 * (float)(byte & 0x0F) - min1;
                float v_hi = d2 * (float)(byte >> 4) - min2;
                int off0 = b * 256 + chunk * 64 + lane;
                int off1 = off0 + 32;
                for (int ti = 0; ti < nt; ++ti) {
                    const float * xt = x_base + (size_t)ti * K;
                    acc[ti] += v_lo * xt[off0] + v_hi * xt[off1];
                }
            }
        }
    } else if (w_type == T_Q5_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = w_row + (size_t)b * 176;
            uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            uint16_t m_bits = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            float d = fp16_to_f32(d_bits);
            float dmin = fp16_to_f32(m_bits);
            const uint8_t * scales = blk + 4;
            const uint8_t * qh = blk + 16;
            const uint8_t * qs = blk + 48;
            uint8_t u1 = 1, u2 = 2;
            uint8_t hb = qh[lane];
            for (int chunk = 0; chunk < 4; ++chunk) {
                int is = chunk * 2;
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(is, scales, sc0, m0);
                get_scale_min_k4(is + 1, scales, sc1, m1);
                float d1 = d * (float)sc0, min1 = dmin * (float)m0;
                float d2 = d * (float)sc1, min2 = dmin * (float)m1;
                uint8_t byte = qs[chunk * 32 + lane];
                float v_lo = d1 * (float)((byte & 0x0F) + ((hb & u1) ? 16 : 0)) - min1;
                float v_hi = d2 * (float)((byte >> 4) + ((hb & u2) ? 16 : 0)) - min2;
                int off0 = b * 256 + chunk * 64 + lane;
                int off1 = off0 + 32;
                for (int ti = 0; ti < nt; ++ti) {
                    const float * xt = x_base + (size_t)ti * K;
                    acc[ti] += v_lo * xt[off0] + v_hi * xt[off1];
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    } else if (w_type == T_Q6_K) {
        const int nb = K / 256;
        const int is = lane / 16;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = w_row + (size_t)b * 210;
            const uint8_t * ql = blk;
            const uint8_t * qh = blk + 128;
            const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192);
            uint16_t d_bits = (uint16_t)blk[208] | ((uint16_t)blk[209] << 8);
            float d = fp16_to_f32(d_bits);
            for (int half_idx = 0; half_idx < 2; ++half_idx) {
                const uint8_t * qlp = ql + half_idx * 64;
                const uint8_t * qhp = qh + half_idx * 32;
                const int8_t * scp = sc + half_idx * 8;
                float w1 = d * (float)scp[is + 0] * (float)((int)((qlp[lane] & 0x0F) | (((qhp[lane] >> 0) & 3) << 4)) - 32);
                float w2 = d * (float)scp[is + 2] * (float)((int)((qlp[lane + 32] & 0x0F) | (((qhp[lane] >> 2) & 3) << 4)) - 32);
                float w3 = d * (float)scp[is + 4] * (float)((int)((qlp[lane] >> 4) | (((qhp[lane] >> 4) & 3) << 4)) - 32);
                float w4 = d * (float)scp[is + 6] * (float)((int)((qlp[lane + 32] >> 4) | (((qhp[lane] >> 6) & 3) << 4)) - 32);
                int off = b * 256 + half_idx * 128 + lane;
                for (int ti = 0; ti < nt; ++ti) {
                    const float * xt = x_base + (size_t)ti * K;
                    acc[ti] += w1 * xt[off] + w2 * xt[off + 32] + w3 * xt[off + 64] + w4 * xt[off + 96];
                }
            }
        }
    }

    for (int ti = 0; ti < nt; ++ti) {
        float sum = warp_reduce_sum(acc[ti]);
        if (lane == 0) {
            Y[(size_t)(tok0 + ti) * N + row] = sum * scale;
        }
    }
}

// Quantized GEMM / GEMV: Y[t, n] = sum_k W[n, k] * X[t, k], with 4 warps/block -> 4 rows/block.
// Grid: ((N + 3) / 4, T), Block: 128
__global__ void k_qmatvec_batched(
    const uint8_t * __restrict__ W,
    int w_type,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int N,
    int K,
    int T,
    float scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    int tok = blockIdx.y;
    if (row >= N || tok >= T) return;

    size_t stride = row_byte_stride(w_type, K);
    const uint8_t * w_row = W + (size_t)row * stride;
    const float * x_tok = X + (size_t)tok * K;
    float sum = warp_dot_row(w_row, w_type, x_tok, K, lane);
    if (lane == 0) {
        Y[(size_t)tok * N + row] = sum * scale;
    }
}

// Grouped RMSNorm: x [dim, n_groups, T], w [dim, n_groups] (F32/F16/BF16), out [dim, n_groups, T].
// Grid: (n_groups, T), Block: 256
__global__ void k_grouped_rmsnorm(
    const float * __restrict__ x,
    const uint8_t * __restrict__ w,
    int w_type,
    float * __restrict__ out,
    int dim,
    int n_groups,
    int w_groups, // n_groups (per-stream gamma) or 1 (shared gamma across heads)
    float eps
) {
    int g = blockIdx.x;
    int t = blockIdx.y;
    const float * xg = x + ((size_t)t * n_groups + g) * dim;
    float * og = out + ((size_t)t * n_groups + g) * dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = xg[i];
        ss += v * v;
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    int wg = (w_groups == 1) ? 0 : g;
    size_t w_off = (size_t)wg * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float gamma = 1.0f;
        if (w != nullptr) {
            if (w_type == T_F32) gamma = reinterpret_cast<const float *>(w)[w_off + i];
            else if (w_type == T_F16) gamma = fp16_to_f32(reinterpret_cast<const uint16_t *>(w)[w_off + i]);
            else if (w_type == T_BF16) gamma = bf16_to_f32(reinterpret_cast<const uint16_t *>(w)[w_off + i]);
        }
        og[i] = xg[i] * inv_rms * gamma;
    }
}

// Fused HC pre-gated collapse: mixed[d, t] = (1/hc) * sum_c xn[d, c, t] * sigmoid(gate[d, c, t])
// Grid: ((n_embd + 255) / 256, T), Block: 256
__global__ void k_hc_pre_gated(
    const float * __restrict__ xn,
    const float * __restrict__ gate,
    float * __restrict__ mixed,
    int n_embd,
    int hc,
    int T
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= n_embd || t >= T) return;
    float sum = 0.0f;
    size_t base = (size_t)t * hc * n_embd;
    for (int c = 0; c < hc; ++c) {
        size_t idx = base + (size_t)c * n_embd + d;
        float g = 1.0f / (1.0f + expf(-gate[idx]));
        sum += xn[idx] * g;
    }
    mixed[(size_t)t * n_embd + d] = sum / (float)hc;
}

// Fused HC post-combine: res_hc[d, c, t] += block_out[d, t] * (2.0 * sigmoid(inject[c, t]))
// Grid: ((n_embd + 255) / 256, T), Block: 256
__global__ void k_hc_post_combine(
    float * __restrict__ res_hc,
    const float * __restrict__ block_out,
    const float * __restrict__ inject,
    int n_embd,
    int hc,
    int T
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= n_embd || t >= T) return;
    float b = block_out[(size_t)t * n_embd + d];
    size_t base = (size_t)t * hc * n_embd;
    for (int c = 0; c < hc; ++c) {
        float w = 2.0f / (1.0f + expf(-inject[(size_t)t * hc + c]));
        res_hc[base + (size_t)c * n_embd + d] += b * w;
    }
}

// Elementwise SiLU in-place
__global__ void k_silu_inplace(float * __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

// Fused split + SiLU for merged hc_down_inject [T, hc_lr + hc] -> lo_silu [T, hc_lr], inject [T, hc]
__global__ void k_split_hc_lo_inject_silu(
    const float * __restrict__ packed,
    float * __restrict__ lo_out,
    float * __restrict__ inject_out, // nullable if !with_inject
    int hc_lr,
    int hc,
    int T
) {
    int out_n = hc_lr + hc;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * out_n;
    if (idx >= total) return;
    int t = idx / out_n;
    int c = idx % out_n;
    float v = packed[idx];
    if (c < hc_lr) {
        lo_out[(size_t)t * hc_lr + c] = v / (1.0f + expf(-v));
    } else if (inject_out != nullptr) {
        inject_out[(size_t)t * hc + (c - hc_lr)] = v;
    }
}

// Pack split GDN beta [T, nv] and alpha [T, nv] into interleaved ba [T, 2 * nv]
__global__ void k_pack_gdn_ba(
    const float * __restrict__ beta_in,
    const float * __restrict__ alpha_in,
    float * __restrict__ ba_out,
    int nv,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * nv;
    if (idx >= total) return;
    int t = idx / nv;
    int h = idx % nv;
    ba_out[(size_t)t * (2 * nv) + h] = beta_in[idx];
    ba_out[(size_t)t * (2 * nv) + nv + h] = alpha_in[idx];
}

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i]
__global__ void k_swiglu(const float * __restrict__ gate, const float * __restrict__ up, float * __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

// Repeat embedding into hc identical streams: res_hc[d, c, t] = emb[d, t]
__global__ void k_hc_init(const float * __restrict__ emb, float * __restrict__ res_hc, int n_embd, int hc, int T) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= n_embd || t >= T) return;
    float v = emb[(size_t)t * n_embd + d];
    size_t base = (size_t)t * hc * n_embd;
    for (int c = 0; c < hc; ++c) {
        res_hc[base + (size_t)c * n_embd + d] = v;
    }
}

// PLE per-stream dot product, signed-sqrt sigmoid gate, and gated broadcast value
// key_norm [n_embd, hc, T], query_norm [n_embd, hc, T], value [n_embd, T] -> gated [n_embd, hc, T]
// Grid: (hc, T), Block: 256
__global__ void k_ple_gate_value(
    const float * __restrict__ key_norm,
    const float * __restrict__ query_norm,
    const float * __restrict__ value,
    float * __restrict__ gated,
    int n_embd,
    int hc
) {
    int c = blockIdx.x;
    int t = blockIdx.y;
    const float * k = key_norm + ((size_t)t * hc + c) * n_embd;
    const float * q = query_norm + ((size_t)t * hc + c) * n_embd;
    const float * v = value + (size_t)t * n_embd;
    float * out = gated + ((size_t)t * hc + c) * n_embd;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        dot += k[i] * q[i];
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) {
            float s = val * rsqrtf((float)n_embd);
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            smem[0] = 1.0f / (1.0f + expf(-(sgn * mag)));
        }
    }
    __syncthreads();
    float gate = smem[0];
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x) {
        out[i] = v[i] * gate;
    }
}

// Causal dilated depthwise conv1d + SiLU + residual add for PLE:
// state [hist, channels], x [T, channels], w [kern, channels] (F32), gated [T, channels], res_hc [T, channels]
// Updates state in-place with the last `hist` steps.
// Grid: ((channels + 255) / 256), Block: 256
__global__ void k_ple_dilated_conv_add(
    float * __restrict__ state,
    const float * __restrict__ x,
    const uint8_t * __restrict__ w,
    int w_type,
    const float * __restrict__ gated,
    float * __restrict__ res_hc,
    int channels,
    int T,
    int kern,
    int dil
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    int hist = (kern - 1) * dil;

    auto read_seq = [&](int idx) -> float {
        if (idx < hist) {
            return state[(size_t)idx * channels + ch];
        } else {
            return x[(size_t)(idx - hist) * channels + ch];
        }
    };

    for (int t = 0; t < T; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            int pos = hist + t - (kern - 1 - k) * dil;
            size_t wi = (size_t)ch * kern + k;
            float wv = 0.0f;
            if (w_type == T_F32) wv = reinterpret_cast<const float *>(w)[wi];
            else if (w_type == T_F16) wv = fp16_to_f32(reinterpret_cast<const uint16_t *>(w)[wi]);
            else if (w_type == T_BF16) wv = bf16_to_f32(reinterpret_cast<const uint16_t *>(w)[wi]);
            acc += wv * read_seq(pos);
        }
        float conv_silu = acc / (1.0f + expf(-acc));
        size_t off = (size_t)t * channels + ch;
        res_hc[off] += gated[off] + conv_silu;
    }

    // Shift new tail into state (safe using small local buffer for hist <= 16)
    float next_hist[16];
    for (int i = 0; i < hist; ++i) {
        next_hist[i] = read_seq(T + i);
    }
    for (int i = 0; i < hist; ++i) {
        state[(size_t)i * channels + ch] = next_hist[i];
    }
}

// GDN beta/gate activation: beta = sigmoid(ba[0..H]), gate = softplus(ba[H..2H] + ssm_dt) * ssm_a
// Grid: ((H * T + 255) / 256), Block: 256
__global__ void k_gdn_beta_gate(
    const float * __restrict__ ba,
    const float * __restrict__ ssm_dt,
    const float * __restrict__ ssm_a,
    float * __restrict__ beta_out,
    float * __restrict__ gate_out,
    int H,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * T) return;
    int t = idx / H;
    int h = idx % H;
    float b_raw = ba[(size_t)t * (2 * H) + h];
    float a_raw = ba[(size_t)t * (2 * H) + H + h];
    beta_out[idx] = 1.0f / (1.0f + expf(-b_raw));
    float x = a_raw + ssm_dt[h];
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    gate_out[idx] = sp * ssm_a[h];
}

// GDN causal depthwise conv1d (kernel=4, hist=3) + SiLU on qkv_mixed [T, conv_dim]
// State stored as [hist, conv_dim]. Updates state in-place.
__global__ void k_gdn_conv1d_silu(
    float * __restrict__ conv_state,
    const float * __restrict__ qkv_in,
    const float * __restrict__ conv_w,
    float * __restrict__ qkv_out,
    int conv_dim,
    int T,
    int kern,
    int qkvz_stride // stride between tokens in qkv_in (conv_dim or conv_dim + z_dim)
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= conv_dim) return;
    int hist = kern - 1;

    auto read_seq = [&](int idx) -> float {
        if (idx < hist) return conv_state[(size_t)idx * conv_dim + ch];
        return qkv_in[(size_t)(idx - hist) * qkvz_stride + ch];
    };

    for (int t = 0; t < T; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < kern; ++k) {
            acc += conv_w[(size_t)ch * kern + k] * read_seq(t + k);
        }
        qkv_out[(size_t)t * conv_dim + ch] = acc / (1.0f + expf(-acc));
    }

    float next_h[8];
    for (int i = 0; i < hist; ++i) next_h[i] = read_seq(T + i);
    for (int i = 0; i < hist; ++i) conv_state[(size_t)i * conv_dim + ch] = next_h[i];
}

// Per-head L2 norm on Q and K slices inside qkv_out [T, conv_dim]:
// Q is at [0..key_dim), K is at [key_dim..2*key_dim)
// Grid: (n_k_heads * 2, T), Block: 128 (head_k_dim == 128)
__global__ void k_gdn_l2_norm_qk(
    float * __restrict__ qkv,
    int conv_dim,
    int head_dim,
    int n_k_heads,
    float eps
) {
    int slot = blockIdx.x; // 0..2*n_k_heads
    int t = blockIdx.y;
    float * vec = qkv + (size_t)t * conv_dim + (size_t)slot * head_dim;
    int i = threadIdx.x;
    float v = (i < head_dim) ? vec[i] : 0.0f;
    float ss = v * v;
    __shared__ float smem[4];
    int lane = i & 31;
    int warp = i >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = rsqrtf(fmaxf(s, eps * eps));
    }
    __syncthreads();
    if (i < head_dim) {
        vec[i] = v * smem[0];
    }
}

// Gated DeltaNet recurrence matching ggml-cuda/gated_delta_net.cu exactly:
// State layout: S[h_v, col, row] where head_dim = 128, n_v_heads = 32, n_k_heads = 16, iq1 = h_v % n_k_heads.
// Grid: (n_v_heads, head_dim), Block: 32 (1 warp per (h_v, col) -> 4 rows/lane in registers!)
__global__ void k_gdn_recurrence(
    const float * __restrict__ qkv, // [T, conv_dim]
    const float * __restrict__ gate, // [T, n_v_heads]
    const float * __restrict__ beta, // [T, n_v_heads]
    float * __restrict__ state,      // [n_v_heads, 128, 128]
    float * __restrict__ out,        // [T, n_v_heads, 128]
    int conv_dim,
    int n_k_heads,
    int n_v_heads,
    int head_dim, // 128
    int T
) {
    const int h_v = blockIdx.x;
    const int col = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int h_k = h_v % n_k_heads;
    const float scale = rsqrtf((float)head_dim);

    float * s_row = state + ((size_t)h_v * head_dim + col) * head_dim;
    float s_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_reg[r] = s_row[r * 32 + lane];
    }

    const int key_dim = n_k_heads * head_dim;
    for (int t = 0; t < T; ++t) {
        const float * q_t = qkv + (size_t)t * conv_dim + (size_t)h_k * head_dim;
        const float * k_t = qkv + (size_t)t * conv_dim + key_dim + (size_t)h_k * head_dim;
        const float v_col = qkv[(size_t)t * conv_dim + 2 * key_dim + (size_t)h_v * head_dim + col];
        const float g_val = expf(gate[(size_t)t * n_v_heads + h_v]);
        const float b_val = beta[(size_t)t * n_v_heads + h_v];

        float k_reg[4], q_reg[4];
        float kv_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = r * 32 + lane;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
            kv_part += s_reg[r] * k_reg[r];
        }
        float kv_col = __shfl_sync(0xffffffff, warp_reduce_sum(kv_part), 0);
        float delta_col = (v_col - g_val * kv_col) * b_val;

        float attn_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_reg[r] = g_val * s_reg[r] + k_reg[r] * delta_col;
            attn_part += s_reg[r] * q_reg[r];
        }
        float attn_col = warp_reduce_sum(attn_part);
        if (lane == 0) {
            out[((size_t)t * n_v_heads + h_v) * head_dim + col] = attn_col * scale;
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        s_row[r * 32 + lane] = s_reg[r];
    }
}

// GDN output norm * sigmoid(z) (Qwen4 uses sigmoid, NOT silu!)
// Grid: (n_v_heads, T), Block: 128
__global__ void k_gdn_norm_sigmoid_gate(
    const float * __restrict__ x,      // [T, n_v_heads, 128]
    const float * __restrict__ z,      // [T, z_stride] (offset by z_offset)
    const uint8_t * __restrict__ w,    // [128]
    int w_type,
    float * __restrict__ out,          // [T, n_v_heads, 128]
    int n_v_heads,
    int head_dim,
    int z_stride,
    int z_offset,
    float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    const float * xh = x + ((size_t)t * n_v_heads + h) * head_dim;
    const float * zh = z + (size_t)t * z_stride + z_offset + (size_t)h * head_dim;
    float * oh = out + ((size_t)t * n_v_heads + h) * head_dim;

    float v = (i < head_dim) ? xh[i] : 0.0f;
    float ss = v * v;
    __shared__ float smem[4];
    int lane = i & 31;
    int warp = i >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / (float)head_dim + eps);
    }
    __syncthreads();
    if (i < head_dim) {
        float gamma = 1.0f;
        if (w_type == T_F32) gamma = reinterpret_cast<const float *>(w)[i];
        else if (w_type == T_F16) gamma = fp16_to_f32(reinterpret_cast<const uint16_t *>(w)[i]);
        else if (w_type == T_BF16) gamma = bf16_to_f32(reinterpret_cast<const uint16_t *>(w)[i]);
        float g = 1.0f / (1.0f + expf(-zh[i]));
        oh[i] = v * smem[0] * gamma * g;
    }
}

// NeoX partial RoPE in-place for 1D text positions (IMRoPE reduces to standard NeoX when t=y=x=pos)
// vec: [T, n_heads, head_dim], rotates pairs (i, i + rope_dim/2) for i in 0..rope_dim/2
// Grid: (n_heads, T), Block: 32 (rope_dim/2 == 32)
__global__ void k_neox_partial_rope(
    float * __restrict__ vec,
    int n_heads,
    int head_dim,
    int rope_dim,
    int start_pos,
    int pos_step, // 1 for normal tokens, compress_ratio for pooled indexer blocks
    float rope_theta
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int half_r = rope_dim / 2;
    if (i >= half_r) return;
    float pos = (float)(start_pos + t * pos_step);
    float freq = powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
    float angle = pos * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float * ptr = vec + ((size_t)t * n_heads + h) * head_dim;
    float x0 = ptr[i];
    float x1 = ptr[i + half_r];
    ptr[i] = x0 * c - x1 * s;
    ptr[i + half_r] = x0 * s + x1 * c;
}

// Split interleaved [Q | gate] from wq output [T, n_head * 2 * head_dim] into Q [T, n_head, head_dim]
// and gate [T, n_head, head_dim]
__global__ void k_split_q_gate(
    const float * __restrict__ q_full,
    float * __restrict__ q_out,
    float * __restrict__ gate_out,
    int n_head,
    int head_dim,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * n_head * head_dim;
    if (idx >= total) return;
    int d = idx % head_dim;
    int rem = idx / head_dim;
    int h = rem % n_head;
    int t = rem / n_head;
    size_t src_base = ((size_t)t * n_head + h) * (2 * head_dim);
    q_out[idx] = q_full[src_base + d];
    gate_out[idx] = q_full[src_base + head_dim + d];
}

// Store F32 K/V [T, n_kv, head_dim] into FP16 KV cache at positions [start_pos .. start_pos + T)
__global__ void k_store_kv_f16(
    const float * __restrict__ k_cur,
    const float * __restrict__ v_cur,
    __half * __restrict__ k_cache,
    __half * __restrict__ v_cache,
    int n_kv,
    int head_dim,
    int start_pos,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * n_kv * head_dim;
    if (idx >= total) return;
    int rem = idx / (n_kv * head_dim);
    int off = idx % (n_kv * head_dim);
    size_t dst = (size_t)(start_pos + rem) * (n_kv * head_dim) + off;
    k_cache[dst] = __float2half(k_cur[idx]);
    v_cache[dst] = __float2half(v_cur[idx]);
}

// Update QSA raw indexer keys and pool newly completed 4-token blocks (mean -> RMSNorm -> partial RoPE)
// Grid: (n_new_blocks), Block: 128 (idx_dim == 128)
__global__ void k_qsa_pool_blocks(
    const float * __restrict__ idx_k_raw_cache, // [max_ctx, idx_dim]
    const uint8_t * __restrict__ idx_k_norm_w,  // [idx_dim]
    int w_type,
    float * __restrict__ idx_k_pool_cache,      // [max_ctx/4, idx_dim]
    int first_block,
    int kpool,
    int idx_dim,
    int rope_dim,
    float rope_theta,
    float eps
) {
    int b = first_block + blockIdx.x;
    int i = threadIdx.x;
    if (i >= idx_dim) return;

    float sum = 0.0f;
    for (int m = 0; m < kpool; ++m) {
        sum += idx_k_raw_cache[(size_t)(b * kpool + m) * idx_dim + i];
    }
    float mean = sum / (float)kpool;

    // RMSNorm over idx_dim
    float ss = mean * mean;
    __shared__ float smem[128];
    __shared__ float wsum[4];
    int lane = i & 31;
    int warp = i >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 4) ? wsum[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) wsum[0] = rsqrtf(s / (float)idx_dim + eps);
    }
    __syncthreads();
    float gamma = 1.0f;
    if (w_type == T_F32) gamma = reinterpret_cast<const float *>(idx_k_norm_w)[i];
    else if (w_type == T_F16) gamma = fp16_to_f32(reinterpret_cast<const uint16_t *>(idx_k_norm_w)[i]);
    else if (w_type == T_BF16) gamma = bf16_to_f32(reinterpret_cast<const uint16_t *>(idx_k_norm_w)[i]);
    smem[i] = mean * wsum[0] * gamma;
    __syncthreads();

    // NeoX partial RoPE at first member position (b * kpool)
    int half_r = rope_dim / 2;
    float out_v = smem[i];
    if (i < half_r) {
        float pos = (float)(b * kpool);
        float freq = powf(rope_theta, -2.0f * (float)i / (float)rope_dim);
        float angle = pos * freq;
        float c = cosf(angle), s = sinf(angle);
        out_v = smem[i] * c - smem[i + half_r] * s;
    } else if (i < rope_dim) {
        int j = i - half_r;
        float pos = (float)(b * kpool);
        float freq = powf(rope_theta, -2.0f * (float)j / (float)rope_dim);
        float angle = pos * freq;
        float c = cosf(angle), s = sinf(angle);
        out_v = smem[j] * s + smem[i] * c;
    }
    idx_k_pool_cache[(size_t)b * idx_dim + i] = out_v;
}

// Compute QSA lightning indexer scores for each query token t against all complete blocks b
// score[t, b] = sum_{h=0..n_idx_h-1} max(0, dot(q[t, h], k_pool[b])) / sqrt(idx_dim)
// Grid: ((n_blocks + 3) / 4, T), Block: 128 (4 warps/block)
__global__ void k_qsa_indexer_scores(
    const float * __restrict__ idx_q,        // [T, n_idx_h, idx_dim]
    const float * __restrict__ idx_k_pool,   // [n_blocks, idx_dim]
    float * __restrict__ scores,             // [T, n_blocks]
    int n_blocks,
    int n_idx_h,
    int idx_dim,
    int kpool,
    int start_pos
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.x * 4 + warp;
    int t = blockIdx.y;
    if (b >= n_blocks) return;

    int q_pos = start_pos + t;
    // Causal visibility: complete block b covers [b*kpool .. b*kpool + kpool - 1]
    if ((b + 1) * kpool - 1 > q_pos) {
        if (lane == 0) scores[(size_t)t * n_blocks + b] = -INFINITY;
        return;
    }

    const float * kp = idx_k_pool + (size_t)b * idx_dim;
    float scale = rsqrtf((float)idx_dim);
    float total = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float * qp = idx_q + ((size_t)t * n_idx_h + h) * idx_dim;
        float dot = 0.0f;
        for (int i = lane; i < idx_dim; i += 32) {
            dot += qp[i] * kp[i];
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            total += dot * scale;
        }
    }
    if (lane == 0) {
        scores[(size_t)t * n_blocks + b] = total;
    }
}

// Exact on-GPU top-K block selection for QSA lightning indexer scores (eliminates per-layer D2H/H2D sync!).
// Scores are >= 0.0f for causally visible blocks and -INFINITY for future blocks.
// Uses 31-step binary search over order-preserving IEEE-754 uint32 keys -> O(n_blocks) parallel work, <5us at 32K!
// Grid: (T), Block: 256
__global__ void k_qsa_select_topk_blocks(
    const float * __restrict__ scores, // [T, n_blocks]
    int32_t * __restrict__ sel_blocks, // [T, top_k]
    int n_blocks,
    int top_k
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float * row = scores + (size_t)t * n_blocks;
    int32_t * out = sel_blocks + (size_t)t * top_k;

    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_total;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_write_pos;

    auto block_sum_u32 = [&](uint32_t v) -> uint32_t {
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) s_warp[warp] = v;
        __syncthreads();
        if (warp == 0) {
            uint32_t w = (lane < 8) ? s_warp[lane] : 0u;
            for (int off = 4; off > 0; off >>= 1) {
                w += __shfl_down_sync(0xffffffff, w, off);
            }
            if (lane == 0) s_total = w;
        }
        __syncthreads();
        uint32_t res = s_total;
        __syncthreads();
        return res;
    };

    // Count finite (causally visible) blocks
    uint32_t local_fin = 0;
    for (int b = tid; b < n_blocks; b += 256) {
        if (isfinite(row[b])) local_fin++;
    }
    uint32_t n_fin = block_sum_u32(local_fin);

    if (tid == 0) s_write_pos = 0;
    __syncthreads();

    if ((int)n_fin <= top_k) {
        for (int b = tid; b < n_blocks; b += 256) {
            if (isfinite(row[b])) {
                uint32_t pos = atomicAdd(&s_write_pos, 1u);
                if ((int)pos < top_k) out[pos] = b;
            }
        }
        __syncthreads();
        for (int p = (int)s_write_pos + tid; p < top_k; p += 256) {
            out[p] = -1;
        }
        return;
    }

    // All visible lightning indexer scores are >= 0.0f (ReLU dot sums), so IEEE-754 uint32 is strictly monotonic.
    uint32_t thresh = 0u;
    for (int bit = 30; bit >= 0; --bit) {
        uint32_t cand = thresh | (1u << bit);
        uint32_t local_ge = 0;
        for (int b = tid; b < n_blocks; b += 256) {
            float v = row[b];
            if (isfinite(v) && __float_as_uint(v) >= cand) {
                local_ge++;
            }
        }
        uint32_t cnt = block_sum_u32(local_ge);
        if ((int)cnt >= top_k) {
            thresh = cand;
        }
    }
    if (tid == 0) s_thresh = thresh;
    __syncthreads();
    thresh = s_thresh;

    // Pass 1: emit all strictly-greater blocks
    for (int b = tid; b < n_blocks; b += 256) {
        float v = row[b];
        if (isfinite(v) && __float_as_uint(v) > thresh) {
            uint32_t pos = atomicAdd(&s_write_pos, 1u);
            if ((int)pos < top_k) out[pos] = b;
        }
    }
    __syncthreads();

    // Pass 2: fill ties at exact threshold up to top_k
    for (int b = tid; b < n_blocks; b += 256) {
        float v = row[b];
        if (isfinite(v) && __float_as_uint(v) == thresh) {
            uint32_t pos = atomicAdd(&s_write_pos, 1u);
            if ((int)pos < top_k) out[pos] = b;
        }
    }
    __syncthreads();
    for (int p = (int)s_write_pos + tid; p < top_k; p += 256) {
        out[p] = -1;
    }
}

// Sparse causal GQA attention for QSA layers with sigmoid output gate:
// When n_visible_blocks <= max_top_blocks (i.e. seq_len <= 2048), all causal positions are attended!
// When seq_len > 2048, attends to top-K selected blocks (passed in `selected_blocks`) + tail.
// Grid: (n_head, T), Block: 256 (head_dim == 256)
__global__ void k_qsa_sparse_gqa_gated(
    const float * __restrict__ q,               // [T, n_head, head_dim]
    const float * __restrict__ gate,            // [T, n_head, head_dim]
    const __half * __restrict__ k_cache,        // [max_ctx, n_kv, head_dim]
    const __half * __restrict__ v_cache,        // [max_ctx, n_kv, head_dim]
    const int32_t * __restrict__ sel_blocks,    // [T, n_sel_blocks] (nullptr if dense <= budget)
    int n_sel_blocks,
    float * __restrict__ out,                   // [T, n_head, head_dim]
    int n_head,
    int n_kv,
    int head_dim,
    int kpool,
    int start_pos
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x; // 0..255
    int q_pos = start_pos + t;
    int kv_h = h / (n_head / n_kv);
    float scale = rsqrtf((float)head_dim);

    const float * qh = q + ((size_t)t * n_head + h) * head_dim;
    const float * gh = gate + ((size_t)t * n_head + h) * head_dim;
    float q_val = qh[d];

    __shared__ float smem[8];
    __shared__ float s_score;
    int lane = d & 31;
    int warp = d >> 5;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc = 0.0f;

    auto attend_pos = [&](int p) {
        const __half * kh = k_cache + ((size_t)p * n_kv + kv_h) * head_dim;
        const __half * vh = v_cache + ((size_t)p * n_kv + kv_h) * head_dim;
        float dot = q_val * __half2float(kh[d]);
        dot = warp_reduce_sum(dot);
        if (lane == 0) smem[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float s = (lane < 8) ? smem[lane] : 0.0f;
            s = warp_reduce_sum(s);
            if (lane == 0) s_score = s * scale;
        }
        __syncthreads();
        float score = s_score;
        __syncthreads();
        float new_max = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - new_max);
        float beta = expf(score - new_max);
        acc = acc * alpha + beta * __half2float(vh[d]);
        l_sum = l_sum * alpha + beta;
        m_max = new_max;
    };

    if (sel_blocks == nullptr) {
        for (int p = 0; p <= q_pos; ++p) {
            attend_pos(p);
        }
    } else {
        const int32_t * sb = sel_blocks + (size_t)t * n_sel_blocks;
        for (int bi = 0; bi < n_sel_blocks; ++bi) {
            int b = sb[bi];
            if (b < 0) continue;
            int base = b * kpool;
            for (int m = 0; m < kpool; ++m) {
                if (base + m <= q_pos) attend_pos(base + m);
            }
        }
        // Incomplete tail [((q_pos + 1) / kpool) * kpool ..= q_pos] (empty when (q_pos + 1) % kpool == 0)
        int tail_start = ((q_pos + 1) / kpool) * kpool;
        for (int p = tail_start; p <= q_pos; ++p) {
            attend_pos(p);
        }
    }

    float g_sig = 1.0f / (1.0f + expf(-gh[d]));
    out[((size_t)t * n_head + h) * head_dim + d] = (acc / fmaxf(l_sum, 1e-20f)) * g_sig;
}

// MoE softmax + top-K routing (n_expert=256, k=8, normalized weights)
// Grid: (T), Block: 256
__global__ void k_moe_router_topk(
    const float * __restrict__ logits, // [T, n_expert]
    int32_t * __restrict__ top_idx,    // [T, top_k]
    float * __restrict__ top_w,        // [T, top_k]
    int n_expert,
    int top_k
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float vals[256];
    float v = (tid < n_expert) ? logits[(size_t)t * n_expert + tid] : -INFINITY;

    // Softmax across 256 experts
    float mx = warp_reduce_max(v);
    __shared__ float smem[8];
    __shared__ float s_max;
    __shared__ float s_sum;
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) smem[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? smem[lane] : -INFINITY;
        m = warp_reduce_max(m);
        if (lane == 0) s_max = m;
    }
    __syncthreads();
    float ex = (tid < n_expert) ? expf(v - s_max) : 0.0f;
    float sum = warp_reduce_sum(ex);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) s_sum = s;
    }
    __syncthreads();
    vals[tid] = ex / s_sum;
    __syncthreads();

    // Thread 0 picks exact top-K and normalizes (256 * 8 = 2048 ops, <2us)
    if (tid == 0) {
        float w_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int e = 0; e < n_expert; ++e) {
                if (vals[e] > best_v) {
                    best_v = vals[e];
                    best_i = e;
                }
            }
            top_idx[(size_t)t * top_k + k] = best_i;
            top_w[(size_t)t * top_k + k] = best_v;
            w_sum += best_v;
            vals[best_i] = -1.0f;
        }
        float inv = 1.0f / fmaxf(w_sum, 6.103515625e-5f);
        for (int k = 0; k < top_k; ++k) {
            top_w[(size_t)t * top_k + k] *= inv;
        }
    }
}

// Quantized MoE expert gate+up SwiGLU projection for top_k selected experts per token:
// Computes h[t, slot, o] = silu(dot(W_gate[e, o], X[t])) * dot(W_up[e, o], X[t])
// Grid: ((n_ff + 3) / 4, top_k, T), Block: 128
__global__ void k_moe_gate_up_swiglu(
    const uint8_t * __restrict__ W_gate,
    int gate_type,
    const uint8_t * __restrict__ W_up,
    int up_type,
    const float * __restrict__ X,
    const int32_t * __restrict__ top_idx,
    float * __restrict__ H_out, // [T, top_k, n_ff]
    int n_ff,
    int n_embd,
    int top_k
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int o = blockIdx.x * 4 + warp;
    int slot = blockIdx.y;
    int t = blockIdx.z;
    if (o >= n_ff) return;

    int expert = top_idx[(size_t)t * top_k + slot];
    size_t g_row_sz = row_byte_stride(gate_type, n_embd);
    size_t u_row_sz = row_byte_stride(up_type, n_embd);
    const uint8_t * g_row = W_gate + ((size_t)expert * n_ff + o) * g_row_sz;
    const uint8_t * u_row = W_up + ((size_t)expert * n_ff + o) * u_row_sz;
    const float * x_t = X + (size_t)t * n_embd;

    float g = warp_dot_row(g_row, gate_type, x_t, n_embd, lane);
    float u = warp_dot_row(u_row, up_type, x_t, n_embd, lane);
    if (lane == 0) {
        H_out[((size_t)t * top_k + slot) * n_ff + o] = (g / (1.0f + expf(-g))) * u;
    }
}

// Quantized MoE merged gate_up SwiGLU projection: W_gate_up has shape [n_embd, 2 * n_ff, n_expert]
// with rows [0..n_ff) = gate and [n_ff..2*n_ff) = up per expert (matching llama-graph.cpp:2622).
// Grid: ((n_ff + 3) / 4, top_k, T), Block: 128
__global__ void k_moe_gate_up_merged_swiglu(
    const uint8_t * __restrict__ W_gate_up,
    int w_type,
    const float * __restrict__ X,
    const int32_t * __restrict__ top_idx,
    float * __restrict__ H_out, // [T, top_k, n_ff]
    int n_ff,
    int n_embd,
    int top_k
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int o = blockIdx.x * 4 + warp;
    int slot = blockIdx.y;
    int t = blockIdx.z;
    if (o >= n_ff) return;

    int expert = top_idx[(size_t)t * top_k + slot];
    size_t row_sz = row_byte_stride(w_type, n_embd);
    const uint8_t * exp_base = W_gate_up + ((size_t)expert * (2 * n_ff)) * row_sz;
    const uint8_t * g_row = exp_base + (size_t)o * row_sz;
    const uint8_t * u_row = exp_base + (size_t)(n_ff + o) * row_sz;
    const float * x_t = X + (size_t)t * n_embd;

    float g = warp_dot_row(g_row, w_type, x_t, n_embd, lane);
    float u = warp_dot_row(u_row, w_type, x_t, n_embd, lane);
    if (lane == 0) {
        H_out[((size_t)t * top_k + slot) * n_ff + o] = (g / (1.0f + expf(-g))) * u;
    }
}

// Quantized MoE expert down projection + weighted sum across top_k experts
// Grid: ((n_embd + 3) / 4, T), Block: 128
__global__ void k_moe_down_accum(
    const uint8_t * __restrict__ W_down,
    int down_type,
    const float * __restrict__ H_in, // [T, top_k, n_ff]
    const int32_t * __restrict__ top_idx,
    const float * __restrict__ top_w,
    float * __restrict__ Y_out,      // [T, n_embd]
    int n_embd,
    int n_ff,
    int top_k
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int o = blockIdx.x * 4 + warp;
    int t = blockIdx.y;
    if (o >= n_embd) return;

    size_t d_row_sz = row_byte_stride(down_type, n_ff);
    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int expert = top_idx[(size_t)t * top_k + slot];
        float w = top_w[(size_t)t * top_k + slot];
        const uint8_t * d_row = W_down + ((size_t)expert * n_embd + o) * d_row_sz;
        const float * h_slot = H_in + ((size_t)t * top_k + slot) * n_ff;
        float v = warp_dot_row(d_row, down_type, h_slot, n_ff, lane);
        if (lane == 0) total += w * v;
    }
    if (lane == 0) {
        Y_out[(size_t)t * n_embd + o] = total;
    }
}

// Combine MoE output + sigmoid-gated shared expert output: moe_out[t, d] += sigmoid(sh_gate[t]) * sh_out[t, d]
__global__ void k_add_shared_expert(
    float * __restrict__ moe_out,
    const float * __restrict__ sh_out,
    const float * __restrict__ sh_gate,
    int n_embd,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_embd * T) return;
    int t = idx / n_embd;
    float g = 1.0f / (1.0f + expf(-sh_gate[t]));
    moe_out[idx] += g * sh_out[idx];
}

// ---------- C FFI launch wrappers ----------

extern "C" {

int q4_cuda_qmatvec_batched(const void * W, int w_type, const float * X, float * Y, int N, int K, int T, float scale) {
    if (T <= 1) {
        dim3 grid((N + 3) / 4, T);
        k_qmatvec_batched<<<grid, 128>>>((const uint8_t *)W, w_type, X, Y, N, K, T, scale);
    } else {
        dim3 grid((N + 3) / 4, (T + 7) / 8);
        k_qmatvec_tiled<8><<<grid, 128>>>((const uint8_t *)W, w_type, X, Y, N, K, T, scale);
    }
    return (int)cudaGetLastError();
}

int q4_cuda_grouped_rmsnorm(const float * x, const void * w, int w_type, float * out, int dim, int n_groups, int w_groups, int T, float eps) {
    dim3 grid(n_groups, T);
    k_grouped_rmsnorm<<<grid, 256>>>(x, (const uint8_t *)w, w_type, out, dim, n_groups, w_groups, eps);
    return (int)cudaGetLastError();
}

int q4_cuda_hc_init(const float * emb, float * res_hc, int n_embd, int hc, int T) {
    dim3 grid((n_embd + 255) / 256, T);
    k_hc_init<<<grid, 256>>>(emb, res_hc, n_embd, hc, T);
    return (int)cudaGetLastError();
}

int q4_cuda_hc_pre_gated(const float * xn, const float * gate, float * mixed, int n_embd, int hc, int T) {
    dim3 grid((n_embd + 255) / 256, T);
    k_hc_pre_gated<<<grid, 256>>>(xn, gate, mixed, n_embd, hc, T);
    return (int)cudaGetLastError();
}

int q4_cuda_hc_post_combine(float * res_hc, const float * block_out, const float * inject, int n_embd, int hc, int T) {
    dim3 grid((n_embd + 255) / 256, T);
    k_hc_post_combine<<<grid, 256>>>(res_hc, block_out, inject, n_embd, hc, T);
    return (int)cudaGetLastError();
}

int q4_cuda_silu_inplace(float * x, int n) {
    k_silu_inplace<<<(n + 255) / 256, 256>>>(x, n);
    return (int)cudaGetLastError();
}

int q4_cuda_split_hc_lo_inject_silu(const float * packed, float * lo_out, float * inject_out, int hc_lr, int hc, int T) {
    int total = T * (hc_lr + hc);
    k_split_hc_lo_inject_silu<<<(total + 255) / 256, 256>>>(packed, lo_out, inject_out, hc_lr, hc, T);
    return (int)cudaGetLastError();
}

int q4_cuda_pack_gdn_ba(const float * beta_in, const float * alpha_in, float * ba_out, int nv, int T) {
    int total = T * nv;
    k_pack_gdn_ba<<<(total + 255) / 256, 256>>>(beta_in, alpha_in, ba_out, nv, T);
    return (int)cudaGetLastError();
}

int q4_cuda_swiglu(const float * gate, const float * up, float * out, int n) {
    k_swiglu<<<(n + 255) / 256, 256>>>(gate, up, out, n);
    return (int)cudaGetLastError();
}

int q4_cuda_ple_gate_value(const float * key_norm, const float * query_norm, const float * value, float * gated, int n_embd, int hc, int T) {
    dim3 grid(hc, T);
    k_ple_gate_value<<<grid, 256>>>(key_norm, query_norm, value, gated, n_embd, hc);
    return (int)cudaGetLastError();
}

int q4_cuda_ple_dilated_conv_add(float * state, const float * x, const void * w, int w_type, const float * gated, float * res_hc, int channels, int T, int kern, int dil) {
    k_ple_dilated_conv_add<<<(channels + 255) / 256, 256>>>(state, x, (const uint8_t *)w, w_type, gated, res_hc, channels, T, kern, dil);
    return (int)cudaGetLastError();
}

int q4_cuda_gdn_beta_gate(const float * ba, const float * ssm_dt, const float * ssm_a, float * beta_out, float * gate_out, int H, int T) {
    k_gdn_beta_gate<<<(H * T + 255) / 256, 256>>>(ba, ssm_dt, ssm_a, beta_out, gate_out, H, T);
    return (int)cudaGetLastError();
}

int q4_cuda_gdn_conv1d_silu(float * conv_state, const float * qkv_in, const float * conv_w, float * qkv_out, int conv_dim, int T, int kern, int qkvz_stride) {
    k_gdn_conv1d_silu<<<(conv_dim + 255) / 256, 256>>>(conv_state, qkv_in, conv_w, qkv_out, conv_dim, T, kern, qkvz_stride);
    return (int)cudaGetLastError();
}

int q4_cuda_gdn_l2_norm_qk(float * qkv, int conv_dim, int head_dim, int n_k_heads, int T, float eps) {
    dim3 grid(n_k_heads * 2, T);
    k_gdn_l2_norm_qk<<<grid, 128>>>(qkv, conv_dim, head_dim, n_k_heads, eps);
    return (int)cudaGetLastError();
}

int q4_cuda_gdn_recurrence(const float * qkv, const float * gate, const float * beta, float * state, float * out, int conv_dim, int n_k_heads, int n_v_heads, int head_dim, int T) {
    dim3 grid(n_v_heads, head_dim);
    k_gdn_recurrence<<<grid, 32>>>(qkv, gate, beta, state, out, conv_dim, n_k_heads, n_v_heads, head_dim, T);
    return (int)cudaGetLastError();
}

int q4_cuda_gdn_norm_sigmoid_gate(const float * x, const float * z, const void * w, int w_type, float * out, int n_v_heads, int head_dim, int z_stride, int z_offset, int T, float eps) {
    dim3 grid(n_v_heads, T);
    k_gdn_norm_sigmoid_gate<<<grid, 128>>>(x, z, (const uint8_t *)w, w_type, out, n_v_heads, head_dim, z_stride, z_offset, eps);
    return (int)cudaGetLastError();
}

int q4_cuda_neox_partial_rope(float * vec, int n_heads, int head_dim, int rope_dim, int start_pos, int pos_step, int T, float rope_theta) {
    dim3 grid(n_heads, T);
    k_neox_partial_rope<<<grid, rope_dim / 2>>>(vec, n_heads, head_dim, rope_dim, start_pos, pos_step, rope_theta);
    return (int)cudaGetLastError();
}

int q4_cuda_split_q_gate(const float * q_full, float * q_out, float * gate_out, int n_head, int head_dim, int T) {
    int total = T * n_head * head_dim;
    k_split_q_gate<<<(total + 255) / 256, 256>>>(q_full, q_out, gate_out, n_head, head_dim, T);
    return (int)cudaGetLastError();
}

int q4_cuda_store_kv_f16(const float * k_cur, const float * v_cur, void * k_cache, void * v_cache, int n_kv, int head_dim, int start_pos, int T) {
    int total = T * n_kv * head_dim;
    k_store_kv_f16<<<(total + 255) / 256, 256>>>(k_cur, v_cur, (__half *)k_cache, (__half *)v_cache, n_kv, head_dim, start_pos, T);
    return (int)cudaGetLastError();
}

int q4_cuda_qsa_pool_blocks(const float * idx_k_raw_cache, const void * idx_k_norm_w, int w_type, float * idx_k_pool_cache, int first_block, int n_new_blocks, int kpool, int idx_dim, int rope_dim, float rope_theta, float eps) {
    if (n_new_blocks <= 0) return 0;
    k_qsa_pool_blocks<<<n_new_blocks, idx_dim>>>(idx_k_raw_cache, (const uint8_t *)idx_k_norm_w, w_type, idx_k_pool_cache, first_block, kpool, idx_dim, rope_dim, rope_theta, eps);
    return (int)cudaGetLastError();
}

int q4_cuda_qsa_indexer_scores(const float * idx_q, const float * idx_k_pool, float * scores, int n_blocks, int n_idx_h, int idx_dim, int kpool, int start_pos, int T) {
    if (n_blocks <= 0) return 0;
    dim3 grid((n_blocks + 3) / 4, T);
    k_qsa_indexer_scores<<<grid, 128>>>(idx_q, idx_k_pool, scores, n_blocks, n_idx_h, idx_dim, kpool, start_pos);
    return (int)cudaGetLastError();
}

int q4_cuda_qsa_select_topk_blocks(const float * scores, int32_t * sel_blocks, int n_blocks, int top_k, int T) {
    if (n_blocks <= 0 || top_k <= 0 || T <= 0) return 0;
    k_qsa_select_topk_blocks<<<T, 256>>>(scores, sel_blocks, n_blocks, top_k);
    return (int)cudaGetLastError();
}

int q4_cuda_qsa_sparse_gqa_gated(const float * q, const float * gate, const void * k_cache, const void * v_cache, const int32_t * sel_blocks, int n_sel_blocks, float * out, int n_head, int n_kv, int head_dim, int kpool, int start_pos, int T) {
    dim3 grid(n_head, T);
    k_qsa_sparse_gqa_gated<<<grid, head_dim>>>(q, gate, (const __half *)k_cache, (const __half *)v_cache, sel_blocks, n_sel_blocks, out, n_head, n_kv, head_dim, kpool, start_pos);
    return (int)cudaGetLastError();
}

int q4_cuda_moe_router_topk(const float * logits, int32_t * top_idx, float * top_w, int n_expert, int top_k, int T) {
    k_moe_router_topk<<<T, 256>>>(logits, top_idx, top_w, n_expert, top_k);
    return (int)cudaGetLastError();
}

int q4_cuda_moe_gate_up_swiglu(const void * W_gate, int gate_type, const void * W_up, int up_type, const float * X, const int32_t * top_idx, float * H_out, int n_ff, int n_embd, int top_k, int T) {
    dim3 grid((n_ff + 3) / 4, top_k, T);
    k_moe_gate_up_swiglu<<<grid, 128>>>((const uint8_t *)W_gate, gate_type, (const uint8_t *)W_up, up_type, X, top_idx, H_out, n_ff, n_embd, top_k);
    return (int)cudaGetLastError();
}

int q4_cuda_moe_gate_up_merged_swiglu(const void * W_gate_up, int w_type, const float * X, const int32_t * top_idx, float * H_out, int n_ff, int n_embd, int top_k, int T) {
    dim3 grid((n_ff + 3) / 4, top_k, T);
    k_moe_gate_up_merged_swiglu<<<grid, 128>>>((const uint8_t *)W_gate_up, w_type, X, top_idx, H_out, n_ff, n_embd, top_k);
    return (int)cudaGetLastError();
}

int q4_cuda_moe_down_accum(const void * W_down, int down_type, const float * H_in, const int32_t * top_idx, const float * top_w, float * Y_out, int n_embd, int n_ff, int top_k, int T) {
    dim3 grid((n_embd + 3) / 4, T);
    k_moe_down_accum<<<grid, 128>>>((const uint8_t *)W_down, down_type, H_in, top_idx, top_w, Y_out, n_embd, n_ff, top_k);
    return (int)cudaGetLastError();
}

int q4_cuda_add_shared_expert(float * moe_out, const float * sh_out, const float * sh_gate, int n_embd, int T) {
    k_add_shared_expert<<<(n_embd * T + 255) / 256, 256>>>(moe_out, sh_out, sh_gate, n_embd, T);
    return (int)cudaGetLastError();
}

} // extern "C"
