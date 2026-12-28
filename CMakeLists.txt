# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

cmake_minimum_required(VERSION 3.22 FATAL_ERROR)

project(af LANGUAGES C CXX)

option(STEPMESH_ROCM "Build the HIP backend" "$ENV{USE_ROCM}")
if(STEPMESH_ROCM)
    # Match HYGON-AI/rccl-dtk's DEFAULT_GPUS. StepMesh calls HIP from C++
    # and does not compile device kernels, so keep offload flags off CXX.
    set(_stepmesh_default_gpus gfx906 gfx926 gfx928 gfx936 gfx938)
    if(CMAKE_HIP_ARCHITECTURES)
        set(_stepmesh_default_gpus "${CMAKE_HIP_ARCHITECTURES}")
    elseif(NOT "$ENV{PYTORCH_ROCM_ARCH}" STREQUAL "")
        set(_stepmesh_default_gpus "$ENV{PYTORCH_ROCM_ARCH}")
    endif()
    set(GPU_TARGETS "${_stepmesh_default_gpus}" CACHE STRING "ROCm GPU targets (semicolon-separated)")
    string(REPLACE " " ";" GPU_TARGETS "${GPU_TARGETS}")
    list(FILTER GPU_TARGETS EXCLUDE REGEX "^$")
    list(REMOVE_DUPLICATES GPU_TARGETS)
    if(NOT GPU_TARGETS)
        message(FATAL_ERROR "GPU_TARGETS must contain at least one ROCm target")
    endif()
    foreach(gpu IN LISTS GPU_TARGETS)
        if(NOT gpu MATCHES "^gfx[0-9a-f]+(-generic)?(:[A-Za-z0-9_]+[+-])*$")
            message(FATAL_ERROR "Invalid ROCm target '${gpu}'. Use a semicolon-separated list of gfx targets.")
        endif()
    endforeach()
    # PyTorch reads the environment while resolving find_package(Torch).
    set(ENV{PYTORCH_ROCM_ARCH} "${GPU_TARGETS}")
    set(CMAKE_HIP_ARCHITECTURES "${GPU_TARGETS}")
    message(STATUS "StepMesh ROCm targets: ${GPU_TARGETS}")
endif()

if(STEPMESH_ROCM AND NOT "$ENV{ROCM_HOME}" STREQUAL "")
    # Some PyTorch packages locate HIP via ROCM_PATH rather than ROCM_HOME.
    set(ENV{ROCM_PATH} "$ENV{ROCM_HOME}")
    list(PREPEND CMAKE_PREFIX_PATH "$ENV{ROCM_HOME}")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17 -fPIC -O3 -Wall -finline-functions  -msse2 ")

# import pytorch library
find_package (Python COMPONENTS Interpreter Development)
execute_process(COMMAND ${Python_EXECUTABLE}
        -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE PYTORCH_CMAKE_PREFIX_PATH OUTPUT_STRIP_TRAILING_WHITESPACE)
message("MY PYTHON_EXECUTABLE ${Python_EXECUTABLE}")
message("MY PYTORCH_CMAKE_PREFIX_PATH ${PYTORCH_CMAKE_PREFIX_PATH}")

list(APPEND CMAKE_PREFIX_PATH "${PYTORCH_CMAKE_PREFIX_PATH}/Torch")
find_package(Torch REQUIRED CONFIG)
message("MY TORCH_INCLUDE_DIRS ${TORCH_INCLUDE_DIRS}")
message("MY CUDA_INCLUDE_DIRS ${CUDA_INCLUDE_DIRS}")
include_directories(${TORCH_INCLUDE_DIRS})
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake/Modules)


if(STEPMESH_ROCM)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DDMLC_USE_ZMQ -DDMLC_USE_ROCM -DSTEPMESH_USE_GDR -DDMLC_USE_RDMA")
    # Some DTK MIOpen packages export an absolute librt.so from the build
    # host. On glibc >= 2.34 the linker can use the installed librt.a stub.
    if(TARGET MIOpen)
        get_target_property(miopen_libs MIOpen INTERFACE_LINK_LIBRARIES)
        foreach(lib IN LISTS miopen_libs)
            if(IS_ABSOLUTE "${lib}" AND "${lib}" MATCHES "/librt[.]so$" AND NOT EXISTS "${lib}")
                list(REMOVE_ITEM miopen_libs "${lib}")
                list(APPEND miopen_libs rt)
                set_property(TARGET MIOpen PROPERTY INTERFACE_LINK_LIBRARIES "${miopen_libs}")
            endif()
        endforeach()
    endif()
elseif("$ENV{USE_CUDA}" STREQUAL "0")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DDMLC_USE_ZMQ -DDMLC_USE_RDMA -DSTEPMESH_USE_GDR")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DDMLC_USE_ZMQ -DDMLC_USE_CUDA -DSTEPMESH_USE_GDR -DDMLC_USE_RDMA")
endif()

link_directories("${PROJECT_SOURCE_DIR}/deps/lib")

list(APPEND STEPAF_LIBS pthread dl zmq ibverbs rdmacm rt)

include_directories("${PROJECT_SOURCE_DIR}/include/")
include_directories("${PROJECT_SOURCE_DIR}/deps/include/")
include_directories("${PROJECT_BINARY_DIR}/include/")
include_directories("${PROJECT_BINARY_DIR}/src/")

if(NOT STEPMESH_ROCM AND CUDA_INCLUDE_DIRS)
    include_directories("${CUDA_INCLUDE_DIRS}")
endif()

FILE(GLOB SOURCE "src/*.cc")
FILE(GLOB BACKEND_SOURCE "src/backend/*.cc")
message("MY SOURCES ${SOURCE}")
message("MY BACKEND_SOURCE ${BACKEND_SOURCE}")

add_library(af ${SOURCE} ${BACKEND_SOURCE})

target_link_libraries(af
        ${STEPAF_LIBS}
        ${TORCH_LIBRARIES}
        ${TORCH_PYTHON_LIBRARY})

add_subdirectory(tests)
