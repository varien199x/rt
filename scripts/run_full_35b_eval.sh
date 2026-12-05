#!/usr/bin/env bash
# Turnkey Full-Model (Qwen4-35B-A3B Q4_K_M, 40 layers) Experimental Validation Runner.
# Run immediately once all 3 pinned GGUF shards are present in MODEL_DIR.
#
# Usage:
#   bash scripts/run_full_35b_eval.sh [MODEL_DIR] [OUT_DIR] [TRIALS]
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${1:-$HOME/models/Qwen4-35B-A3B-GGUF}"
OUT_DIR="${2:-$REPO/results/qwen4_35b_$(date +%Y%m%d_%H%M%S)}"
TRIALS="${3:-3}"
BIN="${RT_BIN:-${CARGO_TARGET_DIR:-$HOME/.cache/qwen4-rt-target}/release/rt-bin}"
SHARD1="$MODEL_DIR/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"

mkdir -p "$OUT_DIR"

echo "=== [0/5] Verifying pinned Qwen4-35B-A3B Q4_K_M shards (size + SHA-256) ==="
verify_shard() {
  local name="$1" expected_size="$2" expected_sha="$3"
  local path="$MODEL_DIR/$name"
  if [ ! -f "$path" ]; then
    echo "ERROR: missing shard: $path" >&2
    exit 1
  fi
  local actual_size
  actual_size="$(stat -c%s "$path")"
  if [ "$actual_size" != "$expected_size" ]; then
    echo "ERROR: $name size mismatch: got $actual_size expected $expected_size" >&2
    exit 1
  fi
  local actual_sha
  actual_sha="$(sha256sum "$path" | awk '{print $1}')"
  if [ "$actual_sha" != "$expected_sha" ]; then
    echo "ERROR: $name sha256 mismatch: got $actual_sha expected $expected_sha" >&2
    exit 1
  fi
  echo "  verified $name ($actual_size B, sha256=$actual_sha)"
}

verify_shard "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" 10948032 "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"
verify_shard "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf" 27989660224 "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634"
verify_shard "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf" 4897230240 "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"

if [ ! -x "$BIN" ]; then
  echo "Building release CUDA qwen4-rt..."
  bash "$REPO/scripts/build_rust.sh" --cuda
fi

"$BIN" doctor --json | tee "$OUT_DIR/00_doctor.json"
"$BIN" inspect "$SHARD1" --json | tee "$OUT_DIR/01_inspect_35b.json"

echo "=== [1/5] Full 40-layer numerical fidelity & 248K tokenizer parity vs pinned llama.cpp ==="
source "$HOME/.cargo/env"
(cd "$REPO" && CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/qwen4-rt-target}" \
  cargo test -p qwen4-core --features cuda --test tokenizer_and_context -- --nocapture) \
  | tee "$OUT_DIR/02_tokenizer_parity_35b.log"
"$BIN" -m "$SHARD1" --ctx 32768 eval --suite fidelity --out "$OUT_DIR/02_fidelity_35b.json"

echo "=== [2/5] Full 40-layer GPU-synced performance & memory benchmarks (TTFT, prefill, decode, RAM, VRAM) ==="
"$BIN" -m "$SHARD1" --backend native-cuda --ctx 32768 bench --json \
  --prompt-lens 128,512,2048,8192,32768 --gen-tokens 64 > "$OUT_DIR/03_bench_native_35b.json"
"$BIN" -m "$SHARD1" --backend llama-ref --ctx 32768 bench --json \
  --prompt-lens 128,512,2048,8192,32768 --gen-tokens 64 > "$OUT_DIR/03_bench_llamaref_35b.json"

echo "=== [3/5] Full 40-layer context reconstruction invariance (Fresh vs OrdinaryPrefix vs CheckpointAware) ==="
"$BIN" -m "$SHARD1" --backend native-cuda --ctx 32768 --ckpt-budget-mb 2048 eval --suite context --out "$OUT_DIR/04_context_native_35b.json"
"$BIN" -m "$SHARD1" --backend llama-ref --ctx 32768 --ckpt-budget-mb 2048 eval --suite context --out "$OUT_DIR/04_context_llamaref_35b.json"

echo "=== [4/5] Controlled Freehand & compute-aware meter ablations (bwrap isolated, ckpt_budget=2048 MiB, trials=$TRIALS) ==="
for COND in A B B_noedit C D E F; do
  echo "--- Running condition $COND ---"
  python3 "$REPO/evals/agent_suite.py" \
    --binary "$BIN" \
    --model "$SHARD1" \
    --condition "$COND" \
    --ctx 32768 \
    --ckpt-budget-mb 2048 \
    --trials "$TRIALS" \
    --out "$OUT_DIR/05_agent_${COND}.json"
done

echo "=== [5/5] Summary of Primary Metric (total inference compute time incl. saves & failed attempts / solved tasks) ==="
python3 - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
print(f"{'Cond':9s} | {'Backend':16s} | {'Harness':15s} | {'Policy':16s} | {'Meter':13s} | {'Solved':7s} | {'TO':2s} | {'Infer(s)':8s} | {'Save(s)':7s} | {'IPC(s)':6s} | {'Infer/Sol':9s}")
print("-" * 135)
for cond in ["A", "B", "B_noedit", "C", "D", "E", "F"]:
    p = out / f"05_agent_{cond}.json"
    if not p.is_file():
        continue
    d = json.loads(p.read_text())
    cfg = d["condition_cfg"]
    ips = f"{d['infer_s_per_success']:.2f}s" if d["infer_s_per_success"] is not None else "N/A"
    print(f"{cond:9s} | {cfg['backend']:16s} | {cfg['harness']:15s} | {cfg['cache_policy']:16s} | {cfg['meter']:13s} | {d['successes']:2d}/{d['attempts']:<4d} | {d.get('timed_out_attempts',0):2d} | {d['total_infer_s']:8.2f} | {d.get('total_ckpt_save_s',0.0):7.2f} | {d.get('total_ipc_overhead_s',0.0):6.2f} | {ips:>9s}")
PY
echo "All full-35B validation artifacts written to: $OUT_DIR"
