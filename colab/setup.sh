
#!/usr/bin/env bash
set -euo pipefail

echo "=== CUDA Environment ==="

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found. Enable a GPU runtime in Google Colab."
    exit 1
fi

nvcc --version

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. Check the Colab GPU runtime."
    exit 1
fi

nvidia-smi

echo "=== CMake ==="
cmake --version

echo "=== C++ Compiler ==="
g++ --version

echo "CUDA environment verification complete."
