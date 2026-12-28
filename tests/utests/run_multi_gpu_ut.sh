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
export STEPMESH_SPLIT_QP_LAG=0
export DMLC_ENABLE_RDMA=ibverbs
export DMLC_GROUP_SIZE=8
export DMLC_NODE_RANK=0

echo "SCHEDULER_IP is ${DMLC_PS_ROOT_URI}"

# # launch scheduler
export DMLC_NODE_HOST=${DMLC_PS_ROOT_URI}


DMLC_ROLE=scheduler $SCHEDULER_BIN &

export DMLC_INTERFACE=auto
for P in {0..7}; do
  DMLC_ROLE=server STEPMESH_GPU=${P} $SERVER_BIN &
done

sleep 1

for P in {0..7}; do
  DMLC_ROLE=worker STEPMESH_GPU=${P} $WORKER_BIN &
done

wait
