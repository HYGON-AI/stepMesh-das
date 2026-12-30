#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

# One process per GPU. See tests/README.md for the two-node example.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="${STEPMESH_PYTHONPATH:-$here/../..}${PYTHONPATH:+:$PYTHONPATH}"
export DMLC_NUM_WORKER=${NUM_WORKER:-1} DMLC_NUM_SERVER=${NUM_SERVER:-1}
export DMLC_GROUP_SIZE=8 DMLC_NODE_RANK=${NODE_RANK:-0}
export DMLC_PS_ROOT_PORT=${DMLC_PS_ROOT_PORT:-8123}
export DMLC_ENABLE_RDMA=ibverbs DMLC_ENABLE_UCX=0
export GPU_STREAMOPS_CP_WAIT=${GPU_STREAMOPS_CP_WAIT:-1}
export STEPMESH_SPLIT_QP_LAG=${STEPMESH_SPLIT_QP_LAG:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
role=${ROLE:-server}
rnic=${RNIC:-brainpf_bond0}
if (( BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1) )); then
    echo "run_multi_gpu.sh requires Bash 5.1 or later for wait -n -p" >&2
    exit 2
fi
test_file="$here/${BIN:-test_fserver}.py"
[[ -f $test_file ]] || { echo "Missing test $test_file" >&2; exit 2; }
if [[ -n ${STEPMESH_LOG_DIR:-} ]]; then mkdir -p "$STEPMESH_LOG_DIR"; fi

case "$role" in
    server|joint) scheduler=${SCHEDULER_IP:-} ;;
    worker|server-slave)
        scheduler=${1:?provide the scheduler RDMA IPv4 address}
        shift
        ;;
    *) echo "Expected server, worker, server-slave or joint" >&2; exit 2 ;;
esac

# The scheduler and data connections share one verbs context per rank.
# Without the default bond, crossing local HCAs to reach the scheduler can
# fail. Pick the RDMA interface on the scheduler route unless overridden.
select_network() {
    python3 - "$rnic" "$scheduler" "${DMLC_INTERFACE:-}" "${DMLC_NODE_HOST:-}" <<'PY'
import fcntl
import ipaddress
from pathlib import Path
import socket
import struct
import sys


def local_ipv4(nic):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        request = struct.pack("256s", nic.encode()[:15])
        return socket.inet_ntoa(fcntl.ioctl(sock, 0x8915, request)[20:24])


def rdma_addresses():
    for port in sorted(Path("/sys/class/infiniband").glob("*/ports/*")):
        if "ACTIVE" not in (port / "state").read_text():
            continue
        for gid in sorted((port / "gids").iterdir()):
            address = ipaddress.IPv6Address(gid.read_text().strip()).ipv4_mapped
            if address:
                netdev = (port / "gid_attrs/ndevs" / gid.name).read_text().strip()
                if netdev:
                    yield str(address), netdev


nic, root, interface, host = sys.argv[1:]
devices = {name for _, name in socket.if_nameindex()}
no_bond = nic == "brainpf_bond0" and nic not in devices
if not root:
    if nic in devices:
        root = local_ipv4(nic)
    elif no_bond or nic == "auto":
        root = next((ip for ip, _ in rdma_addresses()), None)
    else:
        sys.exit(f"Unknown scheduler interface {nic}")
if not root:
    sys.exit("Set SCHEDULER_IP to a reachable RDMA IPv4 address")
root = str(ipaddress.IPv4Address(root))
if no_bond and not interface:
    if not host:
        # Route lookup only. A UDP connect sends no packets.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((root, 1))
            host = sock.getsockname()[0]
    interface = dict(rdma_addresses()).get(host)
    if not interface:
        sys.exit(f"No active RDMA GID for {host}. Set DMLC_INTERFACE and DMLC_NODE_HOST")
    print(f"{nic} unavailable, using {interface} ({host}) for all local GPUs",
          file=sys.stderr)
elif not interface:
    interface = "auto"
if interface.lower() != "auto" and not host:
    host = local_ipv4(interface)
print(root, interface, host)
PY
}

read -r DMLC_PS_ROOT_URI DMLC_INTERFACE DMLC_NODE_HOST < <(select_network)
export DMLC_PS_ROOT_URI DMLC_INTERFACE DMLC_NODE_HOST
export SCHEDULER_IP="$DMLC_PS_ROOT_URI"
echo "role=$role scheduler=$SCHEDULER_IP:$DMLC_PS_ROOT_PORT interface=$DMLC_INTERFACE"

# Never signal processes outside this launch. timeout forwards TERM to the
# individual Python job, including when its sibling exits unsuccessfully.
declare -A children=()
cleanup() {
    if (( ${#children[@]} )); then
        kill -TERM "${!children[@]}" 2>/dev/null || true
        wait "${!children[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

launch() {
    local task=$1 gpu=$2 name="$1-$2"
    shift 2
    (
        if [[ -n ${STEPMESH_LOG_DIR:-} ]]; then
            exec >"$STEPMESH_LOG_DIR/$name.log" 2>&1
        fi
        if [[ $task == scheduler ]]; then
            export DMLC_NODE_HOST="$SCHEDULER_IP"
        fi
        export DMLC_ROLE="$task" STEPMESH_GPU="$gpu"
        exec timeout -k 5 "${STEPMESH_TIMEOUT:-180}" python3 -u "$test_file" "$@"
    ) &
    children[$!]=$name
}

if [[ $role == server || $role == joint ]]; then
    launch scheduler 0
    sleep 1
fi
if [[ $role != worker ]]; then
    for gpu in {0..7}; do launch server "$gpu" "$@"; done
fi
if [[ $role == worker || $role == joint ]]; then
    for gpu in {0..7}; do launch worker "$gpu" "$@"; done
fi

while (( ${#children[@]} )); do
    rc=0
    wait -n -p finished || rc=$?
    [[ -n ${finished:-} ]] || { echo "Lost child status" >&2; exit 1; }
    echo "${children[$finished]} exit=$rc"
    unset 'children[$finished]'
    if (( rc )); then exit "$rc"; fi
done
