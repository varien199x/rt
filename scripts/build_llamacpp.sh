#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:$PATH"
LLAMA_DIR="/home/b4ph/src/llama.cpp"
BUILD_DIR="/home/b4ph/build/llama.cpp-cuda"
BIN_DIR="/home/b4ph/bin"
REPO_DIR="/mnt/c/Users/npitt/.gemini/antigravity/scratch/qwen4-freehand"

mkdir -p "$BUILD_DIR" "$BIN_DIR"

HOST_CXX="/usr/bin/g++-14"
if [ ! -x "$HOST_CXX" ]; then
  HOST_CXX="$(command -v g++)"
fi

if [ ! -f "$BUILD_DIR/build.ninja" ]; then
  echo "[llama.cpp] configuring pinned build (sm_120 Blackwell CUDA)..."
  cmake -S "$LLAMA_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="120" \
    -DCMAKE_CUDA_HOST_COMPILER="$HOST_CXX" \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_SERVER=OFF \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_CURL=OFF
fi

echo "[llama.cpp] building libllama, ggml-cuda, llama-completion, llama-bench..."
cmake --build "$BUILD_DIR" --target llama llama-completion llama-bench -j"$(nproc)"

echo "[llama-ref-worker] compiling persistent stdio reference bridge..."
"$HOST_CXX" -O3 -std=c++17 \
  -I"$LLAMA_DIR/include" \
  -I"$LLAMA_DIR/ggml/include" \
  -I"$LLAMA_DIR/vendor" \
  "$REPO_DIR/tools/llama_ref_worker.cpp" \
  -L"$BUILD_DIR/bin" \
  -Wl,-rpath,"$BUILD_DIR/bin:/usr/local/cuda/lib64" \
  -lllama -lggml -lggml-base -lggml-cpu -lggml-cuda \
  -L/usr/local/cuda/lib64 -lcudart -lcublas -lpthread -ldl \
  -o "$BIN_DIR/llama-ref-worker"

ls -lh "$BIN_DIR/llama-ref-worker" "$BUILD_DIR/bin/llama-completion" "$BUILD_DIR/bin/llama-bench"
echo "[llama.cpp] DONE."
