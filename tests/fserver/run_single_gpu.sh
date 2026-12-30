# Modified by Hygon Information Technology Co., Ltd., 2026.

THIS_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
# Only stop jobs launched by this shell.
cleanup() {
    local pid
    while read -r pid; do
        kill -TERM "$pid" 2>/dev/null || true
    done < <(jobs -pr)
}
trap cleanup EXIT

# common setup
export BIN=${BIN:-test_fserver}
export PYTHONPATH="${STEPMESH_PYTHONPATH:-$THIS_DIR/../..}${PYTHONPATH:+:$PYTHONPATH}"
export DMLC_INTERFACE=${RNIC:-brainpf_bond0}
export SCHEDULER_IP=$(ip -o -4 addr | grep ${DMLC_INTERFACE} | awk '{print $4}' | cut -d'/' -f1)
export DMLC_NUM_WORKER=1
export DMLC_NUM_SERVER=1
export DMLC_PS_ROOT_URI=$SCHEDULER_IP  # scheduler's RDMA interface IP
export DMLC_PS_ROOT_PORT=8123     # scheduler's port (can random choose)
export DMLC_ENABLE_RDMA=ibverbs
export DMLC_INTERFACE=auto

export DMLC_NODE_HOST=${SCHEDULER_IP}
export DMLC_INTERFACE=auto
export GPU_STREAMOPS_CP_WAIT=${GPU_STREAMOPS_CP_WAIT:-1}
export STEPMESH_SPLIT_QP_LAG=${STEPMESH_SPLIT_QP_LAG:-0}
export STEPMESH_GPU=0
# export PS_VERBOSE=2

DMLC_ROLE=scheduler python3 $THIS_DIR/$BIN.py &
DMLC_ROLE=server python3 $THIS_DIR/$BIN.py $@ &
DMLC_ROLE=worker python3 $THIS_DIR/$BIN.py $@

wait
