#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Build the ROCm/DTK backend from any working directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

usage() {
    cat <<'EOF'
Usage: ./build.sh [--cpp-only | --wheel] [--gpu-targets LIST] [-j JOBS]

Default: build libaf, the C++ tests and fserver_lib in this checkout.
  --cpp-only          Skip the Python extension
  --wheel             Package the extension in dist/ instead of building in place
  --gpu-targets LIST  Quoted semicolon-separated list, e.g. 'gfx926;gfx938'
  -j, --jobs JOBS     Parallel build jobs (default 4)
  -h, --help          Show this message

Environment: ROCM_HOME or ROCM_PATH, PYTHON, GPU_TARGETS or PYTORCH_ROCM_ARCH,
             CMAKE_BUILD_PARALLEL_LEVEL, MAX_JOBS.
EOF
}

fail() { printf 'build.sh: %s\n' "$*" >&2; exit 2; }
mode=inplace
jobs=${CMAKE_BUILD_PARALLEL_LEVEL:-${MAX_JOBS:-4}}
targets=${GPU_TARGETS:-}
while (( $# )); do
    case $1 in
        --cpp-only|--wheel)
            [[ $mode == inplace ]] || fail 'choose only one output mode'
            mode=${1#--}
            ;;
        -j|--jobs)
            [[ $# -ge 2 ]] || fail "$1 needs a positive integer"
            jobs=$2
            shift
            ;;
        --gpu-targets)
            [[ -n ${2:-} ]] || fail 'provide a quoted GPU target list'
            targets=$2
            shift
            ;;
        -h|--help) usage; exit 0 ;;
        *) fail "unknown argument $1 (see --help)" ;;
    esac
    shift
done
[[ $jobs =~ ^[1-9][0-9]*$ ]] || fail 'jobs must be a positive integer'
python=$(command -v "${PYTHON:-python3}") || fail 'set PYTHON to a HIP PyTorch interpreter'
command -v cmake >/dev/null || fail 'CMake 3.22 or newer is required'

export USE_ROCM=1 MAX_JOBS="$jobs"
if [[ -z ${ROCM_HOME:-} ]]; then
    if [[ -n ${ROCM_PATH:-} ]]; then
        ROCM_HOME=$ROCM_PATH
    elif [[ -d /opt/dtk ]]; then
        ROCM_HOME=/opt/dtk
    else
        ROCM_HOME=/opt/rocm
    fi
fi
[[ -d $ROCM_HOME ]] || fail "toolkit not found at $ROCM_HOME, set ROCM_HOME"
export ROCM_HOME ROCM_PATH="$ROCM_HOME"
"$python" - <<'PY'
import torch
if not torch.version.hip:
    raise SystemExit("build.sh requires the ROCm/DTK build of PyTorch")
print(f"PyTorch {torch.__version__}, HIP {torch.version.hip}")
PY

# Keep the architecture defaults in CMake. Drop a previous invocation's
# explicit override so that a subsequent plain build uses the defaults.
args=(-DSTEPMESH_ROCM=ON "-DPython_EXECUTABLE=$python" -UGPU_TARGETS -UCMAKE_HIP_ARCHITECTURES)
if [[ -n $targets ]]; then
    args+=("-DGPU_TARGETS=$targets")
fi
log_runner=("$python" tools/hcu_build_log.py)
"${log_runner[@]}" cmake -S . -B cmake_build "${args[@]}"
"${log_runner[@]}" cmake --build cmake_build --parallel "$jobs"

case $mode in
    cpp-only) ;;
    wheel)
        "${log_runner[@]}" "$python" -m pip wheel --no-deps --no-build-isolation --no-index --no-cache-dir -w dist .
        ;;
    inplace)
        "$python" setup.py build_ext --inplace --force
        "$python" -c 'import torch, fserver_lib; print("Built", fserver_lib.__file__)'
        ;;
esac
