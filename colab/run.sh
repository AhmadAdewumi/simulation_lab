
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build-cuda"

if [[ ! -d "${BUILD_DIR}" ]]; then
    echo "ERROR: CUDA build directory not found. Run colab/build.sh first."
    exit 1
fi

ctest --test-dir "${BUILD_DIR}" --output-on-failure

if [[ -x "${BUILD_DIR}/projects/nbody/nbody_sim" ]]; then
    "${BUILD_DIR}/projects/nbody/nbody_sim" "$@"
else
    echo "ERROR: nbody_sim executable not found."
    exit 1
fi
