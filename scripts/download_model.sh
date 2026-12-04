#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="${1:-$HOME/models/Qwen4-35B-A3B-GGUF}"
TOK_DIR="${2:-$HOME/models/Qwen4-35B-A3B-tokenizer}"
VENV_DIR="$HOME/.venvs/qwen4-dl"
mkdir -p "$MODEL_DIR" "$TOK_DIR"

if [ ! -x "$VENV_DIR/bin/hf" ]; then
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install -q --upgrade pip "huggingface_hub[hf_xet]"
fi

export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1

echo "[download] fetching pinned tokenizer artifacts (Qwen/Qwen4-35B-A3B @ 849378c8)..."
"$VENV_DIR/bin/hf" download Qwen/Qwen4-35B-A3B \
  --revision 849378c8db0d4537b7c6731738147378729d8920 \
  --include "config.json" "generation_config.json" "tokenizer_config.json" "tiktoken.model" "tokenizer-compat/*" \
  --local-dir "$TOK_DIR"

echo "[download] fetching Qwen4-35B-A3B Q4_K_M GGUF shards (32.9 GB total)..."
"$VENV_DIR/bin/hf" download ggml-org/Qwen4-35B-A3B-GGUF \
  --include "Qwen4-35B-A3B-Q4_K_M-*.gguf" \
  --local-dir "$MODEL_DIR"

verify_shard() {
  local name="$1"
  local expected_size="$2"
  local expected_sha="$3"
  local dest="$MODEL_DIR/$name"
  local actual_size
  actual_size="$(stat -c%s "$dest")"
  if [ "$actual_size" != "$expected_size" ]; then
    echo "[download] ERROR: $name size mismatch: got $actual_size expected $expected_size" >&2
    exit 1
  fi
  local actual_sha
  actual_sha="$(sha256sum "$dest" | awk '{print $1}')"
  if [ "$actual_sha" != "$expected_sha" ]; then
    echo "[download] ERROR: $name sha256 mismatch: got $actual_sha expected $expected_sha" >&2
    exit 1
  fi
  echo "[download] verified $name (sha256=$actual_sha)"
}

verify_shard "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf" 10948032 "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"
verify_shard "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf" 27989660224 "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634"
verify_shard "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf" 4897230240 "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"
echo "[download] ALL SHARDS DOWNLOADED AND VERIFIED."
