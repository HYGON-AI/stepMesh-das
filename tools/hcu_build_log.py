# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Format DTK build output without modifying compiler arguments or artifacts."""

import atexit
import os
from pathlib import Path
import subprocess
import sys
import threading


def is_hcu():
    if os.environ.get("USE_ROCM") != "1":
        return False
    if "STEPMESH_HCU" in os.environ:
        return os.environ["STEPMESH_HCU"] == "1"
    root = Path(os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH") or "/opt/rocm")
    return any(p.name == "dtk" or p.name.startswith("dtk-") or (p / "bin/dcc").is_file()
               for p in (root, root.resolve()))


def relay(reader, output):
    # Only translate known display tokens. Preserve diagnostic text and bytes.
    with reader:
        for line in reader:
            line = line.replace(b"__HIP_PLATFORM_AMD__", b"[HIP platform macro]")
            line = line.replace(b"-lamdhip64", b"[HIP runtime]")
            line = line.replace(b"libamdhip64", b"[HIP runtime]")
            line = line.replace(b"amdhip64", b"[HIP runtime]")
            line = line.replace(b"amd_comgr", b"[HIP code object manager]")
            output.write(line)
            output.flush()


def enable():
    if not is_hcu() or os.environ.get("_STEPMESH_LOG_ACTIVE"):
        return
    # Ninja and the linker inherit file descriptors, bypassing sys.stdout.
    # Keep both streams separate through exception reporting at shutdown.
    for stream in (sys.stdout, sys.stderr):
        stream.flush()
        fd = stream.fileno()
        output = os.fdopen(os.dup(fd), "wb")
        read_fd, write_fd = os.pipe()
        thread = threading.Thread(target=relay, args=(os.fdopen(read_fd, "rb"), output),
                                  daemon=True)
        thread.start()
        os.dup2(write_fd, fd)
        os.close(write_fd)
        atexit.register(finish, stream, output, thread)
    os.environ["_STEPMESH_LOG_ACTIVE"] = "1"


def finish(stream, output, thread):
    stream.flush()
    os.dup2(output.fileno(), stream.fileno())
    thread.join()
    output.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: hcu_build_log.py COMMAND [ARG ...]")
    if not is_hcu():
        os.execvp(sys.argv[1], sys.argv[1:])
    enable()
    result = subprocess.call(sys.argv[1:])
    sys.exit(result if result >= 0 else 128 - result)
