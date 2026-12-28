# Modified by Hygon Information Technology Co., Ltd., 2026.

export SCHEDULER_BIN=${SCHEDULER_BIN:-./cmake_build/tests/utests/ut_scheduler}
export SERVER_BIN=${SERVER_BIN:-./cmake_build/tests/utests/ut_server}
export WORKER_BIN=${WORKER_BIN:-./cmake_build/tests/utests/ut_tensor_worker}


cmd=$1
echo $cmd
set -x

# Only stop jobs launched by this shell.
cleanup() {
    local pid
    while read -r pid; do
        kill -TERM "$pid" 2>/dev/null || true
    done < <(jobs -pr)
}
trap cleanup EXIT

export DMLC_NUM_WORKER=${DMLC_NUM_WORKER:-1}
export DMLC_NUM_SERVER=1
export DMLC_INTERFACE=${RNIC:-brainpf_bond0}
export DMLC_PS_ROOT_URI=$(ip -o -4 addr | grep ${DMLC_INTERFACE} | awk '{print $4}' | cut -d'/' -f1)
export DMLC_PS_ROOT_PORT=${DMLC_PS_ROOT_PORT:-12278} # scheduler's port (can random choose)
export STEPMESH_SPLIT_QP_LAG=${STEPMESH_SPLIT_QP_LAG:-0}
export DMLC_NODE_RANK=0
export DMLC_ENABLE_RDMA=ibverbs

echo "SCHEDULER_IP is ${DMLC_PS_ROOT_URI}"

# # launch scheduler
export DMLC_NODE_HOST=${DMLC_PS_ROOT_URI}

DMLC_ROLE=scheduler $SCHEDULER_BIN &

export STEPMESH_GPU=0
DMLC_ROLE=server $SERVER_BIN &

sleep 1

export STEPMESH_GPU=0
export DMLC_INTERFACE=auto

DMLC_ROLE=worker $WORKER_BIN
