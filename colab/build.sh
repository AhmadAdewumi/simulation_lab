
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build-cuda"

cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSIMULATION_LAB_ENABLE_CUDA=ON \
    -DBUILD_TESTING=ON

cmake --build "${BUILD_DIR}" --parallel

echo "CUDA build completed."
