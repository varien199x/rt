#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/qwen4-rt-target}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"
if [ "${1:-}" = "--cuda" ]; then
  cargo build --release -p qwen4-cli --features cuda
  cargo test --workspace --features cuda
else
  cargo test --workspace
  cargo build --release -p qwen4-cli
fi
"$CARGO_TARGET_DIR/release/rt-bin" doctor --json
