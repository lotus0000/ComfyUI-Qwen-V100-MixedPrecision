#!/bin/sh
# Builds libh3v100.so (needs CUDA 11/12 nvcc; CUDA 13 dropped sm_70). NVCC=/path/to/nvcc to override.
set -e
cd "$(dirname "$0")"
NVCC=${NVCC:-$(command -v nvcc || ls -d /usr/local/cuda-12*/bin/nvcc 2>/dev/null | tail -1)}
"$NVCC" -arch=sm_70 -O3 -std=c++17 -shared -Xcompiler -fPIC attn.cu dequant.cu elem.cu -o libh3v100.so.tmp
mv libh3v100.so.tmp libh3v100.so
