#![cfg(feature = "cuda")]

use qwen4_core::engine::{CachePolicy, InferenceEngine, SamplingParams};
use qwen4_core::llama_ref::LlamaRefEngine;
use qwen4_core::native::NativeCudaEngine;
use qwen4_core::sampler::compare_logits;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

fn make_deterministic_tokens(len: usize, seed: u64) -> Vec<u32> {
    let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        // Stay in ordinary byte/token range (avoiding EOS/control tokens 256..263)
        let id = (x % 240) as u32 + 10;
        out.push(id);
    }
    out
}

fn run_differential_suite_for_model(
    model_path: &Path,
    label: &str,
    max_kl: f64,
    max_rmse: f64,
    require_exact_free_greedy: bool,
) {
    let worker = LlamaRefEngine::default_worker_path();
    assert!(
        worker.is_file(),
        "llama-ref-worker missing at {}",
        worker.display()
    );

    let ctx = 2048usize;
    let budget = 256 * 1024 * 1024;
    let lengths = [(64usize, 1000u64), (128, 1001), (256, 2002), (512, 1003), (1024, 1004)];

    // 1. Collect pinned llama.cpp reference logits across long sequences + 32-step decode trajectory
    let mut ref_eng =
        LlamaRefEngine::spawn(&worker, model_path, ctx, 999, CachePolicy::FreshPrefill, budget)
            .expect("spawn llama-ref");

    let mut ref_seq_logits = Vec::new();
    for &(len, seed) in &lengths {
        let toks = make_deterministic_tokens(len, seed);
        ref_eng.reset_state().unwrap();
        let (logits, _) = ref_eng.eval_logits(&toks).unwrap();
        ref_seq_logits.push((len, toks, logits));
    }

    // 32-step autoregressive greedy decode evolution (from 96-token prompt -> crosses sparse QSA + long DeltaNet)
    let decode_prompt = make_deterministic_tokens(96, 4242);
    let cancel = Arc::new(AtomicBool::new(false));
    ref_eng.reset_state().unwrap();
    let ref_gen = ref_eng
        .generate(&decode_prompt, &SamplingParams::greedy(32), &cancel, &mut |_, _| {})
        .unwrap();
    let mut ref_traj = decode_prompt.clone();
    ref_traj.extend_from_slice(&ref_gen.generated_token_ids);
    ref_eng.reset_state().unwrap();
    let (ref_post_decode_logits, _) = ref_eng.eval_logits(&ref_traj).unwrap();

    // 6-step repeated context edit sequence reference logits
    let edit_steps: Vec<(&str, Vec<u32>)> = vec![
        ("step0_initial_256", make_deterministic_tokens(256, 7777)),
        ("step1_append_320", {
            let mut v = make_deterministic_tokens(256, 7777);
            v.extend_from_slice(&make_deterministic_tokens(64, 8888));
            v
        }),
        ("step2_edit_middle_192", {
            let mut v = make_deterministic_tokens(140, 7777);
            v.extend_from_slice(&make_deterministic_tokens(52, 9999));
            v
        }),
        ("step3_summarize_150", {
            let mut v = make_deterministic_tokens(140, 7777);
            v.extend_from_slice(&make_deterministic_tokens(10, 1234));
            v
        }),
        ("step4_cross_4tok_boundary_275", {
            let mut v = make_deterministic_tokens(143, 7777); // 143 % 4 == 3!
            v.extend_from_slice(&make_deterministic_tokens(132, 5678));
            v
        }),
        ("step5_append_tail_311", {
            let mut v = make_deterministic_tokens(143, 7777);
            v.extend_from_slice(&make_deterministic_tokens(132, 5678));
            v.extend_from_slice(&make_deterministic_tokens(36, 4321));
            v
        }),
    ];
    let mut ref_edit_logits = Vec::new();
    for (name, toks) in &edit_steps {
        ref_eng.reset_state().unwrap();
        let (rl, _) = ref_eng.eval_logits(toks).unwrap();
        ref_edit_logits.push((*name, rl));
    }
    drop(ref_eng);

    // 2. Run NativeCudaEngine and assert tight numerical parity across EVERY check
    let mut nat =
        NativeCudaEngine::load(model_path, ctx, CachePolicy::FreshPrefill, budget)
            .expect("load native-cuda");

    eprintln!("=== [{label}] Long-sequence differential logits (64..1024 tok) ===");
    for (len, toks, rl) in &ref_seq_logits {
        nat.reset_state().unwrap();
        let (nl, _) = nat.eval_logits(toks).unwrap();
        let f = compare_logits(rl, &nl);
        eprintln!(
            "  [{label}] len={len:4}: kl={:.3e} rmse={:.3e} max_abs={:.3e} top1={} top5={}/5 top10={}/10",
            f.kl_div_ref_to_cand, f.rmse, f.max_abs_diff, f.top1_match, f.top5_overlap, f.top10_overlap
        );
        assert!(
            f.kl_div_ref_to_cand < max_kl,
            "[{label}] len={len} KL too high: {}",
            f.kl_div_ref_to_cand
        );
        assert!(
            (f.rmse as f64) < max_rmse,
            "[{label}] len={len} RMSE too high: {}",
            f.rmse
        );
        assert!(
            f.top1_match,
            "[{label}] len={len} top1 mismatch: ref={} nat={}",
            f.ref_top1, f.cand_top1
        );
        assert!(
            f.top10_overlap >= 9,
            "[{label}] len={len} top10 overlap too low: {}/10",
            f.top10_overlap
        );
    }

    // 3. 32-step greedy recurrent decode evolution parity
    nat.reset_state().unwrap();
    let nat_gen = nat
        .generate(&decode_prompt, &SamplingParams::greedy(32), &cancel, &mut |_, _| {})
        .unwrap();
    let matching_prefix = ref_gen
        .generated_token_ids
        .iter()
        .zip(nat_gen.generated_token_ids.iter())
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "=== [{label}] 32-step greedy decode trajectory: ref_len={} nat_len={} exact_matching_prefix={}/{} ===",
        ref_gen.generated_token_ids.len(),
        nat_gen.generated_token_ids.len(),
        matching_prefix,
        ref_gen.generated_token_ids.len()
    );
    if require_exact_free_greedy {
        assert_eq!(
            ref_gen.generated_token_ids, nat_gen.generated_token_ids,
            "[{label}] greedy 32-step decode trajectory diverged at step {matching_prefix}!"
        );
    }

    // Teacher-forced 32-step incremental 1-token decode (tests recurrent state evolution directly
    // against BOTH fresh prefill and llama.cpp on the exact same 32-token trajectory!)
    nat.reset_state().unwrap();
    nat.set_cache_policy(CachePolicy::OrdinaryPrefix);
    let _ = nat.reconcile_and_prefill(&decode_prompt).unwrap();
    let mut running = decode_prompt.clone();
    let mut nat_inc_logits = Vec::new();
    for &tok in &ref_gen.generated_token_ids {
        running.push(tok);
        let (l, rec) = nat.eval_logits(&running).unwrap();
        assert_eq!(rec.replayed_tokens, 1, "incremental step should replay exactly 1 token");
        nat_inc_logits = l;
    }

    nat.reset_state().unwrap();
    nat.set_cache_policy(CachePolicy::FreshPrefill);
    let (nat_fresh_decode_logits, _) = nat.eval_logits(&ref_traj).unwrap();
    let f_inc_vs_fresh = compare_logits(&nat_fresh_decode_logits, &nat_inc_logits);
    let f_dec = compare_logits(&ref_post_decode_logits, &nat_inc_logits);
    eprintln!(
        "  [{label}] post-32-step incremental decode: vs_fresh_max={:.2e} | vs_llama_kl={:.3e} rmse={:.3e} top1={} top10={}/10",
        f_inc_vs_fresh.max_abs_diff, f_dec.kl_div_ref_to_cand, f_dec.rmse, f_dec.top1_match, f_dec.top10_overlap
    );
    assert!(
        f_inc_vs_fresh.max_abs_diff < 1e-4,
        "[{label}] 32-step incremental decode diverged from fresh prefill: {}",
        f_inc_vs_fresh.max_abs_diff
    );
    assert!(f_dec.kl_div_ref_to_cand < max_kl && f_dec.top1_match);

    // 4. 6-step repeated context edits on a SINGLE live CheckpointAware NativeCudaEngine instance
    eprintln!("=== [{label}] 6-step repeated live context edits (invariance vs fresh & llama.cpp) ===");
    let mut oracle_nat =
        NativeCudaEngine::load(model_path, ctx, CachePolicy::FreshPrefill, budget).unwrap();

    nat.reset_state().unwrap();
    nat.set_cache_policy(CachePolicy::CheckpointAware);
    // Pre-seed checkpoint at 140 tokens (simulating an earlier turn boundary)
    let seed_prefix = make_deterministic_tokens(140, 7777);
    let _ = nat.reconcile_and_prefill(&seed_prefix).unwrap();
    let _ = nat.save_checkpoint("early_turn_140").unwrap();

    for ((name, toks), (_, rl)) in edit_steps.iter().zip(ref_edit_logits.iter()) {
        let (live_logits, rec) = nat.eval_logits(toks).unwrap();
        let _ = nat.save_checkpoint(name).unwrap();

        oracle_nat.reset_state().unwrap();
        let (fresh_logits, _) = oracle_nat.eval_logits(toks).unwrap();

        let f_inv = compare_logits(&fresh_logits, &live_logits);
        let f_ref = compare_logits(rl, &live_logits);
        eprintln!(
            "  [{label}] {name:30}: ckpt_hit={:5} restored={:3} replayed={:3} | vs_fresh_max={:.2e} | vs_llama_kl={:.2e} top1={}",
            rec.checkpoint_hit,
            rec.restored_checkpoint_tokens,
            rec.replayed_tokens,
            f_inv.max_abs_diff,
            f_ref.kl_div_ref_to_cand,
            f_ref.top1_match,
        );
        assert!(
            f_inv.max_abs_diff < 1e-5,
            "[{label}] {name} diverged from fresh prefill: max_abs={}",
            f_inv.max_abs_diff
        );
        assert!(
            f_ref.kl_div_ref_to_cand < max_kl && f_ref.top1_match,
            "[{label}] {name} diverged from llama.cpp: kl={} top1={}",
            f_ref.kl_div_ref_to_cand,
            f_ref.top1_match
        );
    }
}

#[test]
fn reduced_model_differential_f32_and_q4km_long_seq_decode_and_repeated_edits() {
    let home = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into()));
    let f32_home = home.join(".cache/qwen4-test/mini_qwen4exp.gguf");
    let q4km_home = home.join(".cache/qwen4-test/mini_qwen4exp_q4km.gguf");
    let f32_path = if f32_home.is_file() {
        f32_home.as_path()
    } else {
        Path::new("/tmp/mini_qwen4exp.gguf")
    };
    let q4km_path = if q4km_home.is_file() {
        q4km_home.as_path()
    } else {
        Path::new("/tmp/mini_qwen4exp_q4km.gguf")
    };
    if !f32_path.is_file() || !q4km_path.is_file() {
        eprintln!("skipping differential_reduced: mini_qwen4exp*.gguf not generated");
        return;
    }

    // F32 reduced model: expect ultra-tight KL (< 1e-5), RMSE (< 2e-3), and 32/32 exact greedy match
    run_differential_suite_for_model(f32_path, "reduced-F32", 1e-5, 2e-3, true);

    // Real llama-quantize Q4_K_M reduced model (Q4_K, Q6_K, Q5_0, F32, F16):
    // Exercises ALL quantized GEMV/GEMM/MoE/embedding kernels end-to-end against llama.cpp!
    // Note: llama.cpp quantizes activations X to Q8_1 for dp4a while NativeCudaEngine keeps X in FP32,
    // producing an expected ~1e-2 RMSE / ~1e-4..1e-3 KL delta while preserving top-k ordering.
    run_differential_suite_for_model(q4km_path, "reduced-Q4_K_M", 2e-3, 2.5e-2, false);
}
