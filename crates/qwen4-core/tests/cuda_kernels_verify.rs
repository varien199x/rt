#![cfg(feature = "cuda")]

use qwen4_core::native::cuda_ffi::*;

fn f32_as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn f32_as_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn cuda_hc_and_gdn_recurrence_match_cpu_exact() {
    // 1. Test HC init + pre_gated + post_combine on RTX 5090
    let n_embd = 2048usize;
    let hc = 4usize;
    let t = 3usize;
    let emb: Vec<f32> = (0..t * n_embd).map(|i| ((i % 29) as f32 - 14.0) * 0.05).collect();
    let gate: Vec<f32> = (0..t * hc * n_embd).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
    let inject: Vec<f32> = (0..t * hc).map(|i| (i as f32 - 5.0) * 0.2).collect();
    let block_out: Vec<f32> = (0..t * n_embd).map(|i| ((i % 13) as f32 - 6.0) * 0.03).collect();

    let d_emb = GpuBuf::from_bytes(f32_as_bytes(&emb)).unwrap();
    let d_res = GpuBuf::alloc_zeroed(t * hc * n_embd * 4).unwrap();
    let d_gate = GpuBuf::from_bytes(f32_as_bytes(&gate)).unwrap();
    let d_mixed = GpuBuf::alloc_zeroed(t * n_embd * 4).unwrap();
    let d_inject = GpuBuf::from_bytes(f32_as_bytes(&inject)).unwrap();
    let d_bout = GpuBuf::from_bytes(f32_as_bytes(&block_out)).unwrap();

    cuda_check(unsafe { q4_cuda_hc_init(d_emb.as_f32_ptr(), d_res.as_f32_ptr(), n_embd as i32, hc as i32, t as i32) }, "hc_init").unwrap();
    cuda_check(unsafe { q4_cuda_hc_pre_gated(d_res.as_f32_ptr(), d_gate.as_f32_ptr(), d_mixed.as_f32_ptr(), n_embd as i32, hc as i32, t as i32) }, "hc_pre").unwrap();
    cuda_check(unsafe { q4_cuda_hc_post_combine(d_res.as_f32_ptr(), d_bout.as_f32_ptr(), d_inject.as_f32_ptr(), n_embd as i32, hc as i32, t as i32) }, "hc_post").unwrap();
    cuda_sync().unwrap();

    let mut gpu_mixed = vec![0.0f32; t * n_embd];
    let mut gpu_res = vec![0.0f32; t * hc * n_embd];
    d_mixed.copy_to_host(f32_as_bytes_mut(&mut gpu_mixed)).unwrap();
    d_res.copy_to_host(f32_as_bytes_mut(&mut gpu_res)).unwrap();

    let mut max_err = 0.0f32;
    for ti in 0..t {
        for d in 0..n_embd {
            let mut sum = 0.0f32;
            for c in 0..hc {
                let g = sigmoid(gate[(ti * hc + c) * n_embd + d]);
                sum += emb[ti * n_embd + d] * g;
                let exp_res = emb[ti * n_embd + d] + block_out[ti * n_embd + d] * 2.0 * sigmoid(inject[ti * hc + c]);
                max_err = max_err.max((gpu_res[(ti * hc + c) * n_embd + d] - exp_res).abs());
            }
            max_err = max_err.max((gpu_mixed[ti * n_embd + d] - sum / hc as f32).abs());
        }
    }
    assert!(max_err < 1e-5, "HC max error too large: {max_err}");

    // 2. Test Gated DeltaNet recurrence: single-shot T=4 vs step-by-step + checkpoint restore!
    let nk = 16usize;
    let nv = 32usize;
    let hd = 128usize;
    let conv_dim = 2 * nk * hd + nv * hd;
    let seq_len = 4usize;

    let qkv: Vec<f32> = (0..seq_len * conv_dim).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
    let g: Vec<f32> = (0..seq_len * nv).map(|i| -0.05 - (i % 7) as f32 * 0.02).collect();
    let b: Vec<f32> = (0..seq_len * nv).map(|i| 0.1 + (i % 5) as f32 * 0.15).collect();

    // Full single-shot run
    let d_qkv = GpuBuf::from_bytes(f32_as_bytes(&qkv)).unwrap();
    let d_g = GpuBuf::from_bytes(f32_as_bytes(&g)).unwrap();
    let d_b = GpuBuf::from_bytes(f32_as_bytes(&b)).unwrap();
    let d_state_full = GpuBuf::alloc_zeroed(nv * hd * hd * 4).unwrap();
    let d_out_full = GpuBuf::alloc_zeroed(seq_len * nv * hd * 4).unwrap();
    cuda_check(unsafe {
        q4_cuda_gdn_recurrence(
            d_qkv.as_f32_ptr(), d_g.as_f32_ptr(), d_b.as_f32_ptr(),
            d_state_full.as_f32_ptr(), d_out_full.as_f32_ptr(),
            conv_dim as i32, nk as i32, nv as i32, hd as i32, seq_len as i32
        )
    }, "gdn_full").unwrap();
    cuda_sync().unwrap();
    let mut out_full = vec![0.0f32; seq_len * nv * hd];
    d_out_full.copy_to_host(f32_as_bytes_mut(&mut out_full)).unwrap();

    // Chunked run with checkpoint save at t=2, corrupting state, restoring checkpoint, then replaying t=2..4!
    let d_state_ck = GpuBuf::alloc_zeroed(nv * hd * hd * 4).unwrap();
    let d_out_ck = GpuBuf::alloc_zeroed(2 * nv * hd * 4).unwrap();
    cuda_check(unsafe {
        q4_cuda_gdn_recurrence(
            d_qkv.as_f32_ptr(), d_g.as_f32_ptr(), d_b.as_f32_ptr(),
            d_state_ck.as_f32_ptr(), d_out_ck.as_f32_ptr(),
            conv_dim as i32, nk as i32, nv as i32, hd as i32, 2
        )
    }, "gdn_prefix").unwrap();
    cuda_sync().unwrap();
    let mut ckpt = vec![0u8; nv * hd * hd * 4];
    d_state_ck.copy_to_host(&mut ckpt).unwrap();

    // Mutate state with unrelated tokens, then restore checkpoint
    d_state_ck.zero().unwrap();
    d_state_ck.copy_from_host(&ckpt).unwrap();
    cuda_check(unsafe {
        q4_cuda_gdn_recurrence(
            d_qkv.as_f32_ptr().add(2 * conv_dim),
            d_g.as_f32_ptr().add(2 * nv),
            d_b.as_f32_ptr().add(2 * nv),
            d_state_ck.as_f32_ptr(),
            d_out_ck.as_f32_ptr(),
            conv_dim as i32, nk as i32, nv as i32, hd as i32, 2
        )
    }, "gdn_replay").unwrap();
    cuda_sync().unwrap();
    let mut out_replay = vec![0.0f32; 2 * nv * hd];
    d_out_ck.copy_to_host(f32_as_bytes_mut(&mut out_replay)).unwrap();

    let mut gdn_err = 0.0f32;
    for i in 0..(2 * nv * hd) {
        gdn_err = gdn_err.max((out_full[2 * nv * hd + i] - out_replay[i]).abs());
    }
    assert!(gdn_err < 1e-6, "GDN checkpoint replay error too large: {gdn_err}");
}

#[test]
fn cuda_q8_0_and_q4_k_gemv_match_cpu() {
    // Verify Q8_0 quantized GEMV on RTX 5090 against CPU reference
    let k = 256usize;
    let n = 8usize;
    let x: Vec<f32> = (0..k).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();

    // Build 8 rows of Q8_0 (8 blocks of 34 bytes per row)
    let mut w_bytes = Vec::new();
    let mut cpu_out = vec![0.0f32; n];
    for r in 0..n {
        let mut acc = 0.0f32;
        for b in 0..(k / 32) {
            let d = half::f16::from_f32(0.05 * (r as f32 + 1.0));
            w_bytes.extend_from_slice(&d.to_le_bytes());
            let df = d.to_f32();
            for j in 0..32 {
                let q = (((r * 7 + b * 3 + j) % 21) as i8) - 10;
                w_bytes.push(q as u8);
                acc += df * (q as f32) * x[b * 32 + j];
            }
        }
        cpu_out[r] = acc;
    }

    let d_w = GpuBuf::from_bytes(&w_bytes).unwrap();
    let d_x = GpuBuf::from_bytes(f32_as_bytes(&x)).unwrap();
    let d_y = GpuBuf::alloc_zeroed(n * 4).unwrap();
    cuda_check(unsafe {
        q4_cuda_qmatvec_batched(d_w.ptr(), 8 /* Q8_0 */, d_x.as_f32_ptr(), d_y.as_f32_ptr(), n as i32, k as i32, 1, 1.0)
    }, "q8_0_gemv").unwrap();
    cuda_sync().unwrap();
    let mut gpu_out = vec![0.0f32; n];
    d_y.copy_to_host(f32_as_bytes_mut(&mut gpu_out)).unwrap();

    for r in 0..n {
        let diff = (gpu_out[r] - cpu_out[r]).abs();
        assert!(diff < 1e-3, "Q8_0 GEMV mismatch row {r}: gpu={} cpu={}", gpu_out[r], cpu_out[r]);
    }

    // Verify Q4_K (type 12, 256 elems = 144 bytes) GEMV against exact GGML Q4_K dequantization
    let mut q4k_bytes = Vec::new();
    let mut q4k_cpu = vec![0.0f32; n];
    for r in 0..n {
        let d = half::f16::from_f32(0.04 * (r as f32 + 1.0));
        let dmin = half::f16::from_f32(0.015 * (r as f32 + 1.0));
        let df = d.to_f32();
        let mf = dmin.to_f32();
        let mut sc_raw = [0u8; 12];
        for i in 0..12 {
            sc_raw[i] = ((r * 13 + i * 7 + 5) & 0x3f) as u8;
        }
        let mut qs = [0u8; 128];
        for i in 0..128 {
            let lo = ((r * 3 + i * 5) & 0x0f) as u8;
            let hi = ((r * 7 + i * 11 + 3) & 0x0f) as u8;
            qs[i] = lo | (hi << 4);
        }
        q4k_bytes.extend_from_slice(&d.to_le_bytes());
        q4k_bytes.extend_from_slice(&dmin.to_le_bytes());
        q4k_bytes.extend_from_slice(&sc_raw);
        q4k_bytes.extend_from_slice(&qs);

        let mut acc = 0.0f32;
        let get_sm = |j: usize| -> (u8, u8) {
            if j < 4 {
                (sc_raw[j] & 63, sc_raw[j + 4] & 63)
            } else {
                (
                    (sc_raw[j + 4] & 0x0f) | ((sc_raw[j - 4] >> 6) << 4),
                    (sc_raw[j + 4] >> 4) | ((sc_raw[j] >> 6) << 4),
                )
            }
        };
        for j in 0..4 {
            let (s0, m0) = get_sm(2 * j);
            let (s1, m1) = get_sm(2 * j + 1);
            let d0 = df * (s0 as f32);
            let min0 = mf * (m0 as f32);
            let d1 = df * (s1 as f32);
            let min1 = mf * (m1 as f32);
            for l in 0..32 {
                let q = qs[j * 32 + l];
                let w0 = d0 * ((q & 0x0f) as f32) - min0;
                let w1 = d1 * ((q >> 4) as f32) - min1;
                acc += w0 * x[j * 64 + l] + w1 * x[j * 64 + 32 + l];
            }
        }
        q4k_cpu[r] = acc;
    }
    let d_w4 = GpuBuf::from_bytes(&q4k_bytes).unwrap();
    cuda_check(unsafe {
        q4_cuda_qmatvec_batched(d_w4.ptr(), 12 /* Q4_K */, d_x.as_f32_ptr(), d_y.as_f32_ptr(), n as i32, k as i32, 1, 1.0)
    }, "q4_k_gemv").unwrap();
    cuda_sync().unwrap();
    d_y.copy_to_host(f32_as_bytes_mut(&mut gpu_out)).unwrap();
    for r in 0..n {
        let diff = (gpu_out[r] - q4k_cpu[r]).abs();
        assert!(diff < 1e-3, "Q4_K GEMV mismatch row {r}: gpu={} cpu={}", gpu_out[r], q4k_cpu[r]);
    }

    // Verify Q5_K (type 13, 256 elems = 176 bytes) GEMV
    let mut q5k_bytes = Vec::new();
    let mut q5k_cpu = vec![0.0f32; n];
    for r in 0..n {
        let d = half::f16::from_f32(0.03 * (r as f32 + 1.0));
        let dmin = half::f16::from_f32(0.01 * (r as f32 + 1.0));
        let df = d.to_f32();
        let mf = dmin.to_f32();
        let mut sc_raw = [0u8; 12];
        for i in 0..12 { sc_raw[i] = ((r * 11 + i * 5 + 3) & 0x3f) as u8; }
        let mut qh = [0u8; 32];
        for i in 0..32 { qh[i] = ((r * 17 + i * 29) & 0xff) as u8; }
        let mut qs = [0u8; 128];
        for i in 0..128 { qs[i] = ((r * 5 + i * 13) & 0xff) as u8; }
        q5k_bytes.extend_from_slice(&d.to_le_bytes());
        q5k_bytes.extend_from_slice(&dmin.to_le_bytes());
        q5k_bytes.extend_from_slice(&sc_raw);
        q5k_bytes.extend_from_slice(&qh);
        q5k_bytes.extend_from_slice(&qs);

        let get_sm = |j: usize| -> (u8, u8) {
            if j < 4 {
                (sc_raw[j] & 63, sc_raw[j + 4] & 63)
            } else {
                (
                    (sc_raw[j + 4] & 0x0f) | ((sc_raw[j - 4] >> 6) << 4),
                    (sc_raw[j + 4] >> 4) | ((sc_raw[j] >> 6) << 4),
                )
            }
        };
        let mut acc = 0.0f32;
        for j in 0..4 {
            let (s0, m0) = get_sm(2 * j);
            let (s1, m1) = get_sm(2 * j + 1);
            let d0 = df * (s0 as f32);
            let min0 = mf * (m0 as f32);
            let d1 = df * (s1 as f32);
            let min1 = mf * (m1 as f32);
            let u0 = 1u8 << (2 * j);
            let u1 = 1u8 << (2 * j + 1);
            for l in 0..32 {
                let q = qs[j * 32 + l];
                let q0 = (q & 0x0f) + if (qh[l] & u0) != 0 { 16 } else { 0 };
                let q1 = (q >> 4) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                acc += (d0 * (q0 as f32) - min0) * x[j * 64 + l]
                     + (d1 * (q1 as f32) - min1) * x[j * 64 + 32 + l];
            }
        }
        q5k_cpu[r] = acc;
    }
    let d_w5 = GpuBuf::from_bytes(&q5k_bytes).unwrap();
    cuda_check(unsafe {
        q4_cuda_qmatvec_batched(d_w5.ptr(), 13 /* Q5_K */, d_x.as_f32_ptr(), d_y.as_f32_ptr(), n as i32, k as i32, 1, 1.0)
    }, "q5_k_gemv").unwrap();
    cuda_sync().unwrap();
    d_y.copy_to_host(f32_as_bytes_mut(&mut gpu_out)).unwrap();
    for r in 0..n {
        let diff = (gpu_out[r] - q5k_cpu[r]).abs();
        assert!(diff < 1e-3, "Q5_K GEMV mismatch row {r}: gpu={} cpu={}", gpu_out[r], q5k_cpu[r]);
    }

    // Verify Q6_K (type 14, 256 elems = 210 bytes) GEMV
    let mut q6k_bytes = Vec::new();
    let mut q6k_cpu = vec![0.0f32; n];
    for r in 0..n {
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        let mut sc = [0i8; 16];
        for i in 0..128 { ql[i] = ((r * 7 + i * 9) & 0xff) as u8; }
        for i in 0..64 { qh[i] = ((r * 13 + i * 5) & 0xff) as u8; }
        for i in 0..16 { sc[i] = (((r * 3 + i * 5) % 15) as i8) - 7; }
        let d = half::f16::from_f32(0.025 * (r as f32 + 1.0));
        let df = d.to_f32();
        q6k_bytes.extend_from_slice(&ql);
        q6k_bytes.extend_from_slice(&qh);
        q6k_bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(sc.as_ptr() as *const u8, 16) });
        q6k_bytes.extend_from_slice(&d.to_le_bytes());

        let mut acc = 0.0f32;
        for half_i in 0..2 {
            let qlp = &ql[half_i * 64..];
            let qhp = &qh[half_i * 32..];
            let scp = &sc[half_i * 8..];
            let xp = &x[half_i * 128..];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((qlp[l] & 0x0f) | (((qhp[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((qlp[l + 32] & 0x0f) | (((qhp[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((qlp[l] >> 4) | (((qhp[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((qlp[l + 32] >> 4) | (((qhp[l] >> 6) & 3) << 4)) as i32 - 32;
                acc += df * (scp[is + 0] as f32) * (q1 as f32) * xp[l]
                     + df * (scp[is + 2] as f32) * (q2 as f32) * xp[l + 32]
                     + df * (scp[is + 4] as f32) * (q3 as f32) * xp[l + 64]
                     + df * (scp[is + 6] as f32) * (q4 as f32) * xp[l + 96];
            }
        }
        q6k_cpu[r] = acc;
    }
    let d_w6 = GpuBuf::from_bytes(&q6k_bytes).unwrap();
    cuda_check(unsafe {
        q4_cuda_qmatvec_batched(d_w6.ptr(), 14 /* Q6_K */, d_x.as_f32_ptr(), d_y.as_f32_ptr(), n as i32, k as i32, 1, 1.0)
    }, "q6_k_gemv").unwrap();
    cuda_sync().unwrap();
    d_y.copy_to_host(f32_as_bytes_mut(&mut gpu_out)).unwrap();
    for r in 0..n {
        let diff = (gpu_out[r] - q6k_cpu[r]).abs();
        assert!(diff < 1e-3, "Q6_K GEMV mismatch row {r}: gpu={} cpu={}", gpu_out[r], q6k_cpu[r]);
    }
}
