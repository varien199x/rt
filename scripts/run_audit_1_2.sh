#!/usr/bin/env bash
set -euo pipefail
REPO="/mnt/c/Users/npitt/.gemini/antigravity/scratch/qwen4-freehand"
BIN="/home/b4ph/.cache/qwen4-rt-target/release/qwen4-rt"

bash "$REPO/scripts/build_llamacpp.sh" >/dev/null
bash "$REPO/scripts/build_rust.sh" --cuda >/dev/null
python3 "$REPO/scripts/make_mini_qwen4_gguf.py" /tmp/mini_qwen4exp.gguf

echo "=== AUDIT 1: UNBIASED CONTEXT RECONSTRUCTION (NATIVE-CUDA) ==="
"$BIN" -m /tmp/mini_qwen4exp.gguf --backend native-cuda --ctx 4096 eval --suite context > /tmp/audit_ctx_native.json
python3 - <<'PY'
import json
d = json.load(open("/tmp/audit_ctx_native.json"))
print(f"{'case':38s} | {'ord_tok':>7s} {'ord_ms':>7s} {'fresh':>5s} | {'ck_tok':>6s} {'rest_ms':>7s} {'rep_ms':>7s} | {'speedup':>7s} | {'max_diff':>8s}")
print("-" * 112)
for c in d["cases"]:
    o = c["ordinary_reconcile"]
    k = c["ckpt_reconcile"]
    ord_t = o["replay_ms"] + o["restore_ms"]
    ck_t = k["replay_ms"] + k["restore_ms"]
    sp = ord_t / ck_t if ck_t > 0 else 0.0
    print(f"{c['case']:38s} | {o['replayed_tokens']:7d} {ord_t:7.2f} {str(o['fresh_prefill']):>5s} | {k['replayed_tokens']:6d} {k['restore_ms']:7.2f} {k['replay_ms']:7.2f} | {sp:6.2f}x | {c['max_abs_logit_diff']:8.2e}")
PY

echo "=== AUDIT 2: GPU-SYNCED BENCH (NATIVE-CUDA) ==="
"$BIN" -m /tmp/mini_qwen4exp.gguf --backend native-cuda --ctx 2048 bench --json --prompt-lens 128,512,1024 --gen-tokens 32
echo "=== AUDIT 2: GPU-SYNCED BENCH (LLAMA-REF) ==="
"$BIN" -m /tmp/mini_qwen4exp.gguf --backend llama-ref --ctx 2048 bench --json --prompt-lens 128,512,1024 --gen-tokens 32
