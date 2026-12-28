# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Check per-payload HDP traces from one pair of 'tensors' runs at PS_VERBOSE=3."""
import argparse
from pathlib import Path
import re


def events(log, role):
    text = log.read_text(errors="replace")
    if f"{role}_CHECK PASS" not in text or "Transport=RDMA" not in text:
        raise ValueError(f"{log}: missing successful RDMA tensor test")
    if "ROCm HDP method:" not in text:
        raise ValueError(f"{log}: GPU HDP backend was not selected")
    return [(stage, int(size), int(qps)) for stage, size, qps in re.findall(
        r"HDP flush (\w+) bytes=(\d+) qps=(\d+)", text)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker_log", type=Path)
    parser.add_argument("server_log", type=Path)
    parser.add_argument("--qps", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()

    # Each regular batch pushes two tensors and pulls one. Also include
    # two single pulls and two growing views of the same allocation.
    for log, role, push_stage, pull_stage in [
        (args.worker_log, "TENSOR", "before_push_write", "after_pull_response_write"),
        (args.server_log, "SERVER", "after_push_write", "before_pull_response_write"),
    ]:
        got = events(log, role)
        want = []
        for size in [12288, 71680, 65536] * 4:
            want.extend([(push_stage, size, args.qps)] * 2)
            want.append((pull_stage, size, args.qps))
        want.extend([(pull_stage, 7168, args.qps)] * 2)
        for size in (2048, 32768):
            want.extend([(push_stage, size, args.qps), (pull_stage, size, args.qps)])
        if got != want:
            index = next((i for i, pair in enumerate(zip(got, want))
                          if pair[0] != pair[1]), min(len(got), len(want)))
            raise ValueError(f"{log}: event {index}, expected {want[index:index+1]}, "
                             f"got {got[index:index+1]} ({len(got)} total)")
    print(f"HDP_CHECK PASS push=26 pull=16 qps={args.qps} both endpoints")


if __name__ == "__main__":
    main()
