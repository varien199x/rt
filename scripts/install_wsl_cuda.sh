#!/usr/bin/env bash
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

if [ ! -x /usr/local/cuda/bin/nvcc ]; then
  cd /tmp
  curl -fsSLO https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
  dpkg -i cuda-keyring_1.1-1_all.deb
  apt-get update -qq
  apt-get install -y -qq cuda-minimal-build-13-3 libcublas-dev-13-3 cuda-nvrtc-dev-13-3 cuda-nvtx-13-3 g++-14
fi

/usr/local/cuda/bin/nvcc --version
ls -la /usr/local/cuda/lib64/libcublas.so* /usr/local/cuda/lib64/libcudart.so*
