# StepMesh Tests

## ROCm and two-node RDMA tests

Follow the [ROCm build instructions](../README.md#构建) on both
hosts. Use a HIP PyTorch environment and enable access to the GPU, RDMA
devices, PCI sysfs and the RDMA subnet. The NIC driver must support
registering GPU memory. Each process uses logical GPU 0 after applying
`HIP_VISIBLE_DEVICES`.

Check the local backend first. With two visible GPUs this also tests device
selection after a device switch. A single GPU is sufficient for the stream
and event checks.

```bash
for mode in 0 1; do
    STEPMESH_MEM_SYNC=$mode cmake_build/tests/utests/stepmesh_rocm_backend_test
done
```

For the network test, choose the server's IPv4 address on the RDMA subnet
closest to the selected GPU. Set the same `SERVER_IP` and a free
`DMLC_PS_ROOT_PORT` on both hosts. The example address is a placeholder.
Run the server command first and start the worker on the second host within
the default 90-second timeout.

```bash
# On both hosts
export SERVER_IP=192.0.2.10 DMLC_PS_ROOT_PORT=18273
export HIP_VISIBLE_DEVICES=0 STEPMESH_MEM_SYNC=1

# Host A starts the scheduler and server
bash tests/rocm/run_two_node.sh server "$SERVER_IP" tensors

# Host B starts the worker
bash tests/rocm/run_two_node.sh worker "$SERVER_IP" tensors
```

The runner uses ibverbs and sets `DMLC_INTERFACE=auto` by default. To override
discovery, set `DMLC_INTERFACE` to each host's local network interface and
`DMLC_NODE_HOST` to its matching IPv4 address. Set `STEPMESH_TIMEOUT` to
change the timeout. Only the processes started by the runner are managed.
The single-port default is `STEPMESH_SPLIT_QP_LAG=0`.

Use the same case on both hosts. Run a fresh pair of processes per case.

- `tensors` checks both directions with FP32, FP16 and BF16 on a non-default
  HIP stream, including repeated keys with changed buffer addresses,
  `SimpleNotify` and single pulls. Expect `SERVER_CHECK PASS` and
  `TENSOR_CHECK PASS`. The notification test requires HIP stream value waits.
- `unit` runs the C++ BF16 sum checks. Expect four `ALL PASS` lines by default.
- `fserver` runs the original Python example. Expect `worker test done`.
- `echo`, `push`, `pull` and `register` run the corresponding C++ smoke tests.
  These exercise communication and do not perform numerical comparisons.

`STEPMESH_MEM_SYNC=1` waits for a copy to pinned host memory and
`STEPMESH_MEM_SYNC=0` uses HIP events. Set `STEPMESH_PYTHONPATH` to the target
directory of an isolated wheel installation, or use an in-tree build.
Set `STEPMESH_BIN_DIR` to run C++ executables built outside the checkout.
Use `PS_VERBOSE=1` to check for `Creating Van: ibverbs` and `Transport=RDMA`.
On mlx5 RoCE hosts, compare the selected port's `hw_counters/rx_write_requests`
before and after each case. Counters are shared with other jobs.

### HDP ordering for ROCm GPU RDMA

For each GPU payload the sender flushes the local HDP after producer stream
synchronization and before posting the first RDMA write. This applies to both
push requests and pull responses, including the first rendezvous and cached
transfers. One flush covers all QP fragments of the same payload. The receiver
flushes its own HDP after all fragments arrive and before handing the data to
the GPU consumer. Metadata-only requests and acknowledgements skip the flush.
The backend selects the configured HIP device on the calling thread and uses
DTK's `duDeviceFlushHDP` when available. Otherwise it uses the HIP device's
mapped `hdpMemFlushCntl` register. A failed flush or missing mapping stops
the transfer. Applications using `respond(..., need_event=False)` must finish
producing the buffer themselves before calling `respond`. Sending is
asynchronous. Do not modify the response tensor or an overlapping view
until the worker has consumed the reply. In the serial `tensors` test the
next request from that worker provides this acknowledgement.

For a trace check, set `PS_VERBOSE=3` on both hosts for the `tensors` case
and save combined stdout and stderr to separate files. Run the following
command with the worker log first. It checks the order, byte counts and QP count
of all 26 pushes and 16 pull responses on both ends.

```bash
python3 tests/rocm/check_hdp.py worker.log server.log
```

To exercise two QPs on one unbonded port, set `STEPMESH_SPLIT_QP=1`,
`STEPAF_QP_NUM=2` and `STEPMESH_SPLIT_QP_LAG=0` on both hosts. Add
`--qps 2` to the checker command. This splits GPU writes without changing
the NIC's LAG port selection.

> All test cases have been rigorously evaluated within our internal environments. While it may be challenging for certain cases to perform consistently across every platform, we are committed to providing the best possible support to ensure broad compatibility.

## 1. Fserver Tests

The tests cases shown in root directory README.

### A. Single-Node Example

- Single GPU Example: Suppose you want to run with 1 worker and 1 server on same server.

```bash
# ROLE: joinly run scheduler, worker and server; RNIC: your first rdma nic;
ROLE=joint RNIC=brainpf_bond0 bash tests/fserver/run_single_gpu.sh
```
- Multiple GPU Exmaple: Suppose you want to run with 8 workers and 8 servers on different GPUs of the same server.
```bash
# ROLE: joinly run scheduler, worker and server; RNIC: your first rdma nic;
ROLE=joint RNIC=brainpf_bond0 bash tests/fserver/run_multi_gpu.sh
```

### B. Two-Node Example

Use Bash 5.1 or newer and make all eight GPUs visible to each host.
The server starts the scheduler on port 8123 and prints its address. Set
`SCHEDULER_IP` to override discovery or set `DMLC_PS_ROOT_PORT` on both hosts
to change the port. If the default `brainpf_bond0` is absent, the scheduler
uses the first active RDMA port with an IPv4 GID. Each host then binds all
eight ranks to the local RDMA interface on the scheduler route. This avoids
crossing local HCAs on hosts with isolated RoCE subnets. The launcher prints
the selected interface and address. It does not create a bond.

Set `DMLC_INTERFACE=auto` explicitly for per-GPU NIC selection on a fabric
where each interface can reach the scheduler and all peers. This remains
the default with the original bond. To pin a different port, set both
`DMLC_INTERFACE` and `DMLC_NODE_HOST` on each host. Leave LAG disabled on
unbonded ports. Use `STEPMESH_SPLIT_QP_LAG=1` only with compatible hardware.

The runner waits for all ranks and returns a failure if any rank fails.
Only its own children are terminated on failure or interruption.
`STEPMESH_TIMEOUT` defaults to 180 seconds per rank. Set `STEPMESH_LOG_DIR`
to a separate directory on each host to save one log per process.

- Run scheduler and servers
```bash
# Server
ROLE=server bash tests/fserver/run_multi_gpu.sh
# the first line prints scheduler ip
```

- Run workers
```bash
# worker
# Replace the example IPv4 address with the one printed by the server.
scheduler_ip=192.0.2.10
ROLE=worker RNIC=brainpf_bond0 bash tests/fserver/run_multi_gpu.sh "$scheduler_ip"
```


## 2. Unit tests

These scripts should run in the root directory of the project. Uint tests are designed to be run on a single machine.

### A. Single GPU Example

``` bash
export STEPMESH_BIND_CPU_CORE=0
bash tests/utests/run_single_gpu_ut.sh
```

And the output looks like:

```bash
-> # bash tests/utests/run_single_gpu_ut.sh

+ trap cleanup EXIT
+ export DMLC_NUM_WORKER=1
+ DMLC_NUM_WORKER=1
+ export DMLC_NUM_SERVER=1
+ DMLC_NUM_SERVER=1
+ export DMLC_INTERFACE=brainpf_bond0
+ DMLC_INTERFACE=brainpf_bond0
++ ip -o -4 addr
++ grep brainpf_bond0
++ awk '{print $4}'
++ cut -d/ -f1
+ export DMLC_PS_ROOT_URI=10.XX.XX.XX
+ DMLC_PS_ROOT_URI=10.XX.XX.XX
+ export DMLC_PS_ROOT_PORT=12278
+ DMLC_PS_ROOT_PORT=12278
+ export STEPMESH_SPLIT_QP_LAG=1
+ STEPMESH_SPLIT_QP_LAG=1
+ export DMLC_ENABLE_RDMA=ibverbs
+ DMLC_ENABLE_RDMA=ibverbs
+ echo 'SCHEDULER_IP is 10.XX.XX.XX'
SCHEDULER_IP is 10.XX.XX.XX
+ export DMLC_NODE_HOST=10.XX.XX.XX
+ DMLC_NODE_HOST=10.XX.XX.XX
+ export STEPMESH_GPU=0
+ STEPMESH_GPU=0
+ DMLC_ROLE=scheduler
+ ./cmake_build/tests/utests/ut_scheduler
+ sleep 1
+ DMLC_ROLE=server
+ ./cmake_build/tests/utests/ut_server
+ export STEPMESH_GPU=0
+ STEPMESH_GPU=0
+ export DMLC_INTERFACE=auto
+ DMLC_INTERFACE=auto
+ DMLC_ROLE=worker
+ ./cmake_build/tests/utests/ut_tensor_worker
GPU 0 Batch 1: ALL PASS duration=124160254ns
GPU 0 Batch 2: ALL PASS duration=31193456ns
GPU 0 Batch 3: ALL PASS duration=28984183ns
GPU 0 Batch 4: ALL PASS duration=30030704ns
```

### B. Multi-GPU Example

```bash
export STEPMESH_BIND_CPU_CORE=0
bash tests/utests/run_multi_gpu_ut.sh
```

And the output looks like:

```bash
GPU 5 Batch 2: ALL PASS duration=169728103ns
GPU 4 Batch 2: ALL PASS duration=180842319ns
GPU 6 Batch 2: ALL PASS duration=169240452ns
GPU 0 Batch 2: ALL PASS duration=161503372ns
GPU 2 Batch 2: ALL PASS duration=178849940ns
GPU 1 Batch 2: ALL PASS duration=175771874ns
GPU 7 Batch 3: ALL PASS duration=163752633ns
GPU 3 Batch 3: ALL PASS duration=181710437ns
GPU 5 Batch 3: ALL PASS duration=176533632ns
GPU 0 Batch 3: ALL PASS duration=171963753ns
```


### C. Function Examples


| Function  | ENV |
| --- | --- |
| `echo` | BIN=./cmake_build/tests/utests/stepmesh_echo_test |
| `pull` | BIN=./cmake_build/tests/utests/stepmesh_pull_test |
| `push` | BIN=./cmake_build/tests/utests/stepmesh_push_test |
| `register` | BIN=./cmake_build/tests/utests/stepmesh_register_test |

This examples can be run with the unit tests scripts with only additional environment variables set. For example the following commqnd can run the single GPU test or 8 GPUs test for stepmesh_echo. Note that don't run this test with STEPMESH_BIND_CPU_CORE=1.

```bash
export STEPMESH_BIND_CPU_CORE=0
BIN=./cmake_build/tests/utests/stepmesh_echo_test SCHEDULER_BIN=$BIN SERVER_BIN=$BIN WORKER_BIN=$BIN bash tests/utests/run_single_gpu_ut.sh
```


## 3. Benchmark test


### 1 Server , 1 Worker

```bash
ROLE=server BIN=../benchmark/bmk_comm_latency_multiserver bash tests/fserver/run_multi_gpu.sh
# the first line prints scheduler ip
```

```bash
ROLE=worker BIN=../benchmark/bmk_comm_latency_multiserver bash tests/fserver/run_multi_gpu.sh ${scheduler_ip}
```

Note that the output is all zero. It is required to build the library with the following edits and rebuild to show the real latency.

```diff
diff --git a/CMakeLists.txt b/CMakeLists.txt
index 48bc802..9fe8411 100644
--- a/CMakeLists.txt
+++ b/CMakeLists.txt
@@ -23,7 +23,7 @@ set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
 list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
 list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake/Modules)

-set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DDMLC_USE_ZMQ -DDMLC_USE_CUDA -DSTEPMESH_USE_GDR -DDMLC_USE_RDMA")
+set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DDMLC_USE_ZMQ -DDMLC_USE_CUDA -DSTEPMESH_USE_GDR -DDMLC_USE_RDMA -DSTEPMESH_ENABLE_TRACE")

diff --git a/setup.py b/setup.py
index 0c4011a..0eee2f6 100644
--- a/setup.py
+++ b/setup.py
@@ -60,6 +60,7 @@ if __name__ == "__main__":
                         '-DSTEPMESH_USE_GDR',
                         '-DDMLC_USE_RDMA',
                         '-DSTEPMESH_USE_TORCH',
+                        '-DSTEPMESH_ENABLE_TRACE'
                     ],
                     'nvcc': ['-O3', '-gencode', 'arch=compute_70,code=sm_70',
                                 '--use_fast_math'] + cc_flag,

```

```bash
comm bmk gpu=6: mean=0.000ms, p50=0.000ms, p99=0.000ms, max=0.000ms
         gpu=6 push 1:
                python_req      0.000   0.000   0.000   0.000 0.000 0.000
                req_send        0.000   0.000   0.000   0.000 0.000 0.000
                req_recv        0.000   0.000   0.000   0.000 0.000 0.000
                process         0.000   0.000   0.000   0.000 0.000 0.000
                rsp_send        0.000   0.000   0.000   0.000 0.000 0.000
                rsp_recv        0.000   0.000   0.000   0.000 0.000 0.000
                python_rsp      0.000   0.000   0.000   0.000 0.000 0.000
                net_cost        0.000   0.000   0.000   0.000 0.000 0.000
         gpu=6 push 2:
                python_req      0.000   0.000   0.000   0.000 0.000 0.000
                req_send        0.000   0.000   0.000   0.000 0.000 0.000
                req_recv        0.000   0.000   0.000   0.000 0.000 0.000
                process         0.000   0.000   0.000   0.000 0.000 0.000
                rsp_send        0.000   0.000   0.000   0.000 0.000 0.000
                rsp_recv        0.000   0.000   0.000   0.000 0.000 0.000
                python_rsp      0.000   0.000   0.000   0.000 0.000 0.000
                net_cost        0.000   0.000   0.000   0.000 0.000 0.000
         gpu=6 pull 1:
                python_req      0.000   0.000   0.000   0.000 0.000 0.000
                req_send        0.000   0.000   0.000   0.000 0.000 0.000
                req_recv        0.000   0.000   0.000   0.000 0.000 0.000
                process         0.000   0.000   0.000   0.000 0.000 0.000
                rsp_send        0.000   0.000   0.000   0.000 0.000 0.000
                rsp_recv        0.000   0.000   0.000   0.000 0.000 0.000
                python_rsp      0.000   0.000   0.000   0.000 0.000 0.000
                net_cost        0.000   0.000   0.000   0.000 0.000 0.000
```

The following ouput is

```
comm bmk gpu=7: mean=0.082ms, p50=0.081ms, p99=0.090ms, max=0.396ms
         gpu=7 push 1:
                python_req      0.009   0.009   0.013   0.021 0.021 0.020
                req_send        0.000   0.000   0.001   0.002 0.001 0.001
                req_recv        0.001   0.001   0.001   0.007 0.002 0.002
                process         0.000   0.000   0.001   0.002 0.001 0.001
                rsp_send        0.000   0.000   0.000   0.001 0.001 0.001
                rsp_recv        0.001   0.001   0.001   0.005 0.005 0.002
                python_rsp      0.040   0.040   0.049   0.355 0.343 0.069
                net_cost        0.028   0.028   0.029   0.033 0.031 0.030
```

### M Server , N Worker

 Core bind is recommonded for stable performance, the environment variable for a two numa server with 48 cores each numa can be set as follows:

```bash
export STEPMESH_BIND_CPU_CORE=1
export STEPMESH_CPU_CORES_PER_SOCKET=48
export STEPMESH_CPU_CORES_PER_GPU=5
export STEPMESH_CPU_START_OFFSET=10
```

The following commands is an example for 2 server and 2 worker test.

```bash
ROLE=server NUM_SERVER=2 NUM_WORKER=2 NODE_RANK=0 BIN=../benchmark/bmk_comm_latency_multiserver bash tests/fserver/run_multi_gpu.sh
# the first line prints scheduler ip
```

```bash
ROLE=server-slave NUM_SERVER=2 NUM_WORKER=2 NODE_RANK=1 BIN=../benchmark/bmk_comm_latency_multiserver bash tests/fserver/run_multi_gpu.sh ${scheduler_ip}
```


```bash
ROLE=worker NUM_SERVER=2 NUM_WORKER=2 NODE_RANK=0 BIN=../benchmark/bmk_comm_latency_multiserver bash tests/fserver/run_multi_gpu.sh ${scheduler_ip}
```

```bash
ROLE=worker NUM_SERVER=2 NUM_WORKER=2 NODE_RANK=1 BIN=../benchmark/bmk_comm_latency_multiserver bash tests/fserver/run_multi_gpu.sh ${scheduler_ip}
```
