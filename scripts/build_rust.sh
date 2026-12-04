#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export CARGO_TARGET_DIR="/home/b4ph/.cache/qwen4-rt-target"
cd /mnt/c/Users/npitt/.gemini/antigravity/scratch/qwen4-freehand
if [ "${1:-}" = "--cuda" ]; then
  cargo build --release -p qwen4-cli --features cuda
  cargo test --workspace --features cuda
else
  cargo test --workspace
  cargo build --release -p qwen4-cli
fi
"$CARGO_TARGET_DIR/release/qwen4-rt" doctor --json
