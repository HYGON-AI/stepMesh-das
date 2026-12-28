# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

import os
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Cover direct setup.py builds as well as the wheel build in build.sh.
if __name__ == "__main__" and os.environ.get("USE_ROCM") == "1":
    runpy.run_path(str(ROOT / "tools/hcu_build_log.py"))["enable"]()

import torch
from setuptools import setup
from torch.utils import cpp_extension as cpp


def make_extension():
    use_rocm = os.environ.get("USE_ROCM") == "1"
    use_cuda = not use_rocm and os.environ.get("USE_CUDA", "1") == "1"
    extension = cpp.CppExtension
    includes = [str(ROOT / "include"), str(ROOT / "deps/include")]
    library_dirs = [str(ROOT / "deps/lib")]
    libraries = ["rdmacm", "ibverbs", "zmq"]
    flags = [
        "-O3", "-fPIC", "-fvisibility=hidden",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        "-DDMLC_USE_ZMQ", "-DSTEPMESH_USE_GDR", "-DDMLC_USE_RDMA",
        "-DSTEPMESH_USE_TORCH",
    ]

    if use_rocm:
        if not torch.version.hip or not cpp.ROCM_HOME:
            raise RuntimeError("USE_ROCM=1 requires a HIP build of PyTorch and ROCM_HOME")
        # ops.cc uses the HIP host API directly. CUDAExtension would hipify
        # the sources again and can rewrite files in a developer checkout.
        includes.append(str(Path(cpp.ROCM_HOME) / "include"))
        library_dirs.extend(cpp.library_paths("cuda"))
        libraries.extend(["c10_hip", "torch_hip", "amdhip64", "dl"])
        flags.extend(["-DDMLC_USE_ROCM", "-DUSE_ROCM=1", "-D__HIP_PLATFORM_AMD__=1"])
    elif use_cuda:
        extension = cpp.CUDAExtension
        flags.append("-DDMLC_USE_CUDA")
        libraries.append("cuda")

    return extension(
        "fserver_lib",
        ["fserver/csrc/ops.cc"],
        include_dirs=includes,
        library_dirs=library_dirs,
        libraries=libraries,
        extra_compile_args={"cxx": flags},
        depends=[str(ROOT / "cmake_build/libaf.a")],
        extra_objects=[str(ROOT / "cmake_build/libaf.a")],
    )


if __name__ == "__main__":
    setup(
        name="FServer",
        description="A Remote FFN Server Implementation for AF Disaggregation",
        author="StepFun",
        version="0.0.1.dev",
        packages=["fserver"],
        ext_modules=[make_extension()],
        cmdclass={"build_ext": cpp.BuildExtension},
    )
