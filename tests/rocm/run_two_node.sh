#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

# Run from both nodes. See tests/README.md. Uses only the processes started here.
set -euo pipefail
cd "$(dirname "$0")/../.."
ulimit -c 0
role=${1:?expected server or worker}
export DMLC_PS_ROOT_URI=${2:?provide the server RDMA IPv4 address}
export DMLC_PS_ROOT_PORT=${DMLC_PS_ROOT_PORT:-18273}
export DMLC_INTERFACE=${DMLC_INTERFACE:-auto}
export DMLC_NUM_WORKER=1 DMLC_NUM_SERVER=1 DMLC_GROUP_SIZE=1 DMLC_NODE_RANK=0
export DMLC_ENABLE_RDMA=ibverbs DMLC_ENABLE_UCX=0
export STEPMESH_GPU=0 STEPMESH_BIND_CPU_CORE=0
export GPU_STREAMOPS_CP_WAIT=${GPU_STREAMOPS_CP_WAIT:-1}
export STEPMESH_SPLIT_QP_LAG=${STEPMESH_SPLIT_QP_LAG:-0}
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
export PYTHONPATH="${STEPMESH_PYTHONPATH:-$PWD}${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export UTEST_WORKER_BATCH_MAX=${UTEST_WORKER_BATCH_MAX:-5}
export UTEST_WORKER_TENSOR_NUM=${UTEST_WORKER_TENSOR_NUM:-3}
export BENCHMARK_SIZE=${BENCHMARK_SIZE:-8192} BENCHMARK_ITER=${BENCHMARK_ITER:-8}
export BENCHMARK_WARMUP=${BENCHMARK_WARMUP:-2}
case "$role" in
    server|worker) ;;
    *) echo "expected server or worker" >&2; exit 2 ;;
esac
bin="${STEPMESH_BIN_DIR:-cmake_build/tests/utests}"
test_case=${3:-unit}
run_role() {
    local task=$1
    local -a cmd
    case "$test_case" in
        unit)
            case "$task" in
                worker) cmd=("$bin/ut_tensor_worker") ;;
                *) cmd=("$bin/ut_$task") ;;
            esac ;;
        echo|push|pull|register) cmd=("$bin/stepmesh_${test_case}_test") ;;
        fserver) cmd=(python3 -u tests/fserver/test_fserver.py) ;;
        tensors) cmd=(python3 -u tests/rocm/check_tensors.py) ;;
        *) echo "Unsupported test: $test_case" >&2; exit 2 ;;
    esac
    export DMLC_ROLE="$task"
    if [[ $task == scheduler ]]; then
        export DMLC_NODE_HOST="$DMLC_PS_ROOT_URI"
    fi
    exec timeout -k 5 "${STEPMESH_TIMEOUT:-90}" "${cmd[@]}"
}

if [[ $role == worker ]]; then
    run_role worker
fi

# Keep scheduler fragments out of the server's per-payload HDP trace.
# Append its complete output on both success and failure.
scheduler_log=$(mktemp "${TMPDIR:-/tmp}/stepmesh-scheduler.XXXXXXXX")
run_role scheduler >"$scheduler_log" 2>&1 &
scheduler=$!
cleanup() {
    if [[ -n $scheduler ]] && kill -0 "$scheduler" 2>/dev/null; then
        kill -TERM "$scheduler" 2>/dev/null || true
        wait "$scheduler" 2>/dev/null || true
    fi
    cat "$scheduler_log" >&2
    rm -f -- "$scheduler_log"
}
trap cleanup EXIT
sleep 1
(run_role server)
wait "$scheduler"
scheduler=
