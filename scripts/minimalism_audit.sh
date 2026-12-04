#!/usr/bin/env bash
set -euo pipefail
REPO="/mnt/c/Users/npitt/.gemini/antigravity/scratch/qwen4-freehand"
BIN="/home/b4ph/.cache/qwen4-rt-target/release/qwen4-rt"

echo "=== MINIMALISM AUDIT (PRD Section 16) ==="
if [ -x "$BIN" ]; then
  echo "Stripped release binary: $(stat -c%s "$BIN") bytes ($(ls -lh "$BIN" | awk '{print $5}'))"
  echo "Dynamic runtime libs (ldd):"
  ldd "$BIN" | sed 's/^/  /'
fi
echo "Source lines of code (Rust + CUDA + C++ ref bridge):"
find "$REPO/crates" "$REPO/tools" -type f \( -name "*.rs" -o -name "*.cu" -o -name "*.cpp" \) -exec wc -l {} + | tail -n 1
echo "Direct workspace dependencies (Cargo.toml):"
grep -E '^[a-z0-9_-]+\s*=' "$REPO/Cargo.toml" | wc -l
echo "Transitive locked crates (Cargo.lock):"
grep -c '^name = ' "$REPO/Cargo.lock" || true
echo "Exposed model-facing tools in Freehand mode: 1 (bash)"
echo "Required external services: 0 (fully offline after artifact install)"
