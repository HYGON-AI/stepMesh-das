# Modified by Hygon Information Technology Co., Ltd., 2026.

export BINARY=${BINARY:-./cmake_build/tests/utests/stepmesh_echo_test}
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Only stop jobs launched by this shell.
cleanup() {
    local pid
    while read -r pid; do
        kill -TERM "$pid" 2>/dev/null || true
    done < <(jobs -pr)
}
trap cleanup EXIT

export DMLC_NUM_WORKER=1
export DMLC_NUM_SERVER=1
export STEPMESH_SPLIT_QP_LAG=1
export DMLC_INTERFACE=${RNIC:-brainpf_bond0}
export SCHEDULER_IP=`ip addr show $DMLC_INTERFACE  | awk '/inet / {print $2}' | cut -d/ -f1`
export DMLC_PS_ROOT_URI=${SCHEDULER_IP}
export DMLC_PS_ROOT_PORT=${DMLC_PS_ROOT_PORT:-12278}
export DMLC_ENABLE_RDMA=ibverbs
#export PS_VERBOSE=3
ROLE=${ROLE:-server}
if [ $ROLE == "server" ]; then
  echo "Run server and scheduler, scheduler ip $SCHEDULER_IP "
  export DMLC_NODE_HOST=${SCHEDULER_IP}
  DMLC_ROLE=scheduler $BINARY &
  export DMLC_INTERFACE=auto
  DMLC_ROLE=server STEPMESH_GPU=0 $BINARY
elif [ $ROLE == "worker" ]; then
  echo "Run worker with scheduler ip: $1"
  export DMLC_PS_ROOT_URI=$1
  export DMLC_INTERFACE=auto
  DMLC_ROLE=worker STEPMESH_GPU=0 $BINARY
elif [ $ROLE == "joint" ]; then
  echo "Run scheduler, server, and worker jointly"
  export DMLC_NODE_HOST=${SCHEDULER_IP}
  export DMLC_PS_ROOT_URI=$SCHEDULER_IP
  DMLC_ROLE=scheduler $BINARY &
  export DMLC_INTERFACE=auto
  DMLC_ROLE=server STEPMESH_GPU=0 $BINARY &
  sleep 10
  export DMLC_INTERFACE=auto
  DMLC_ROLE=worker STEPMESH_GPU=0  $BINARY
fi
