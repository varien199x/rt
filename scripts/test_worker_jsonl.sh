#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${RT_BIN:-${CARGO_TARGET_DIR:-$HOME/.cache/qwen4-rt-target}/release/rt-bin}"
python3 -m py_compile "$REPO/evals/agent_suite.py"
echo "[verify] agent_suite.py syntax OK"
cat <<'EOF' | "$BIN" -m /tmp/mini_qwen4exp.gguf --backend native-cuda --ctx 512 worker --jsonl
{"version":1,"type":"generate","request_id":"r1","prompt":"Hello","max_tokens":6,"temperature":0.0}
{"version":1,"type":"checkpoint","request_id":"r2","label":"cp1"}
{"version":1,"type":"reset","request_id":"r3"}
{"version":1,"type":"shutdown"}
EOF
