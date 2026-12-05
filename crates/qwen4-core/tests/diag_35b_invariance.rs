use qwen4_core::engine::{CachePolicy, InferenceEngine};
use qwen4_core::gguf::GgufModel;
use qwen4_core::native::NativeCudaEngine;
use qwen4_core::sampler::compare_logits;

#[test]
#[ignore]
fn diag_35b_context_invariance() {
    let default_path = std::env::var_os("RT_TEST_QWEN4_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()))
                .join("models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
        });
    let path = default_path.as_path();
    let gguf = GgufModel::open(path).unwrap();
    for name in [
        "blk.0.ssm_conv1d.weight", "blk.0.ssm_dt.bias", "blk.0.ssm_a", "blk.0.ssm_norm.weight",
        "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight", "blk.0.ssm_beta_alpha.weight",
        "blk.1.ple_conv1d.weight", "blk.1.ple_key.weight", "blk.1.ple_value.weight",
        "blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.indexer.k_proj.weight",
    ] {
        if let Some(t) = gguf.tensors.get(name) {
            eprintln!("tensor {name:30} type={:?} dims={:?}", t.ggml_type, t.dims);
        }
    }
    drop(gguf);

    let mut eng = NativeCudaEngine::load(path, 2048, CachePolicy::CheckpointAware, 2048 * 1024 * 1024).unwrap();
    let toks: Vec<u32> = (0..57u32).map(|i| 100 + i * 7).collect();
    let extra: Vec<u32> = (0..200u32).map(|i| 500 + i * 3).collect();
    let mut long_toks = toks[..52].to_vec();
    long_toks.extend_from_slice(&extra);

    // 1. Fresh run A
    eng.reset_state().unwrap();
    eng.set_cache_policy(CachePolicy::FreshPrefill);
    let (l_a, _) = eng.eval_logits(&toks).unwrap();

    // 2. Fresh run B (repeatability)
    eng.reset_state().unwrap();
    eng.set_cache_policy(CachePolicy::FreshPrefill);
    let (l_b, _) = eng.eval_logits(&toks).unwrap();
    let f_ab = compare_logits(&l_a, &l_b);
    eprintln!("[1] Fresh A vs Fresh B: max_abs={:.3e} rmse={:.3e} kl={:.3e} top1={}", f_ab.max_abs_diff, f_ab.rmse, f_ab.kl_div_ref_to_cand, f_ab.top1_match);

    // 3. Incremental [0..52] then [52..57] (NO checkpoint)
    eng.reset_state().unwrap();
    eng.set_cache_policy(CachePolicy::OrdinaryPrefix);
    let _ = eng.reconcile_and_prefill(&toks[..52]).unwrap();
    let (l_inc, rec_inc) = eng.eval_logits(&toks).unwrap();
    let f_inc = compare_logits(&l_a, &l_inc);
    eprintln!("[2] Fresh vs Inc(52+5): max_abs={:.3e} rmse={:.3e} kl={:.3e} top1={} rec={:?}", f_inc.max_abs_diff, f_inc.rmse, f_inc.kl_div_ref_to_cand, f_inc.top1_match, rec_inc);

    // 4. Incremental [0..52], save ckpt, prefill to 252, restore ckpt(52), replay [52..57]
    eng.reset_state().unwrap();
    eng.set_cache_policy(CachePolicy::CheckpointAware);
    let _ = eng.reconcile_and_prefill(&toks[..52]).unwrap();
    let _ = eng.save_checkpoint("p52").unwrap();
    let _ = eng.reconcile_and_prefill(&long_toks).unwrap();
    let (l_ck, rec_ck) = eng.eval_logits(&toks).unwrap();
    let f_ck = compare_logits(&l_a, &l_ck);
    eprintln!("[3] Fresh vs Ckpt(52->252->52+5): max_abs={:.3e} rmse={:.3e} kl={:.3e} top1={} rec={:?}", f_ck.max_abs_diff, f_ck.rmse, f_ck.kl_div_ref_to_cand, f_ck.top1_match, rec_ck);

    // 5. Compare Inc(52+5) vs Ckpt(52->252->52+5)
    let f_ic = compare_logits(&l_inc, &l_ck);
    eprintln!("[4] Inc(52+5) vs Ckpt(52->252->52+5): max_abs={:.3e} rmse={:.3e} kl={:.3e} top1={}", f_ic.max_abs_diff, f_ic.rmse, f_ic.kl_div_ref_to_cand, f_ic.top1_match);

    assert_eq!(f_ab.max_abs_diff, 0.0, "non-deterministic fresh 40-layer run!");
    assert!(f_inc.max_abs_diff < 1e-4, "incremental prefill diverged from fresh!");
    assert!(f_ck.max_abs_diff < 1e-4, "checkpoint restore diverged from fresh!");
}
