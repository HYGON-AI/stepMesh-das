# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

ifdef config
include $(config)
endif

include make/ps.mk

ifndef CXX
CXX = g++
endif

ifndef DEPS_PATH
DEPS_PATH = $(shell pwd)/deps
endif

ifndef FABRIC_PATH
FABRIC_PATH = /opt/amazon/efa
endif

ifndef PROTOC
PROTOC = ${DEPS_PATH}/bin/protoc
endif

CMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda
ifdef CUDA_HOME
CMAKE_CUDA_COMPILER=$(CUDA_HOME)/bin/nvcc
CUDA_TOOLKIT_ROOT_DIR=$(CUDA_HOME)
endif

HCU_LOG :=
ifeq ($(USE_ROCM), 1)
ROCM_HOME ?= $(or $(ROCM_PATH),/opt/rocm)
export ROCM_HOME
DTK_DIR := $(filter dtk dtk-%,$(notdir $(patsubst %/,%,$(ROCM_HOME)) $(realpath $(ROCM_HOME))))
STEPMESH_HCU ?= $(if $(or $(DTK_DIR),$(wildcard $(ROCM_HOME)/bin/dcc)),1,0)
ifeq ($(STEPMESH_HCU),1)
export STEPMESH_HCU USE_ROCM
HCU_LOG := python3 tools/hcu_build_log.py
endif
AF_CMAKE_ARGS = -DSTEPMESH_ROCM=ON
ifneq ($(strip $(GPU_TARGETS)),)
AF_CMAKE_ARGS += -DGPU_TARGETS="$(GPU_TARGETS)"
endif
else
AF_CMAKE_ARGS = -DSTEPMESH_ROCM=OFF -DCMAKE_CUDA_COMPILER=$(CMAKE_CUDA_COMPILER) -DCUDA_TOOLKIT_ROOT_DIR=$(CUDA_TOOLKIT_ROOT_DIR) -DCUDA_INCLUDE_DIRS=$(CUDA_INCLUDE_DIRS)
endif

INCPATH = -I./src -I./include -I$(DEPS_PATH)/include
CFLAGS = -std=c++14 -msse2 -fPIC -O3 -ggdb -Wall -finline-functions $(INCPATH) $(ADD_CFLAGS)
LIBS = -pthread -lrt

ifeq ($(USE_CUDA), 1)
LIBS += -lcudart -L$(CUDA_HOME)/lib64
CFLAGS += -DDMLC_USE_CUDA
INCPATH += -I$(CUDA_HOME)/include
endif

ifeq ($(USE_ROCM), 1)
STEPMESH_HIP_LIB := -lamdhip64
ifdef HCU_LOG
# The shell expands the runtime flag. Make only prints the variable name.
export STEPMESH_HIP_LIB
LIBS += $${STEPMESH_HIP_LIB}
else
LIBS += $(STEPMESH_HIP_LIB)
endif
LIBS += -lhsa-runtime64 -L$(ROCM_HOME)/lib
CFLAGS += -DDMLC_USE_ROCM
INCPATH += -I$(ROCM_HOME)/include
endif

ifeq ($(USE_RDMA), 1)
LIBS += -lrdmacm -libverbs
CFLAGS += -DDMLC_USE_RDMA
endif

ifeq ($(USE_GDR), 1)
CFLAGS += -DSTEPMESH_USE_GDR
endif

ifeq ($(ENABLE_TRACE), 1)
CFLAGS += -DSTEPMESH_ENABLE_TRACE
endif

ifeq ($(USE_FABRIC), 1)
LIBS += -lfabric -L$(FABRIC_PATH)/lib64 -L$(FABRIC_PATH)/lib
CFLAGS += -DDMLC_USE_FABRIC
INCPATH += -I$(FABRIC_PATH)/include
endif

ifeq ($(USE_UCX), 1)
LIBS += -lucp -luct -lucs -lucm
CFLAGS += -DDMLC_USE_UCX
	ifdef UCX_PATH
	LIBS += -L$(UCX_PATH)/lib
	INCPATH += -I$(UCX_PATH)/include
	endif
endif

ifeq ($(USE_TP), 1)
# Make sure the build of TP is compliant with ps-lite (e.g., -fPIC, C++ ABI)
INCPATH += -I$(TP_INSTALL_PATH)/include
CFLAGS += -DDMLC_USE_TP
endif

ifdef ASAN
CFLAGS += -fsanitize=address -fno-omit-frame-pointer -fno-optimize-sibling-calls
endif


all: ps test

include make/deps.mk

clean:
	rm -rf build $(TEST) tests/*.d tests/*.dSYM

lint:
	python tests/lint.py ps all include/ps src

ps: build/libps.a

OBJS = $(addprefix build/, customer.o postoffice.o van.o network_utils.o)
build/libps.a: $(OBJS)
	ar crv $@ $(filter %.o, $?)

build/%.o: src/%.cc ${ZMQ}
	@mkdir -p $(@D)
	$(CXX) $(CFLAGS) $(INCPATH) -MM -MT build/$*.o $< >build/$*.d
ifdef HCU_LOG
	@echo "  CXX $@"
	@$(HCU_LOG) $(CXX) $(CFLAGS) $(LIBS) -c $< -o $@
else
	$(CXX) $(CFLAGS) $(LIBS) -c $< -o $@
endif

-include build/*.d
-include build/*/*.d

test: $(TEST)

CMAKE_BUILD_PARALLEL_LEVEL ?= 4
.PHONY: af
af:
	$(HCU_LOG) cmake -S . -B cmake_build -DPython_EXECUTABLE=$(shell command -v python3) $(AF_CMAKE_ARGS)
	$(HCU_LOG) cmake --build cmake_build --parallel $(CMAKE_BUILD_PARALLEL_LEVEL)
	@mkdir -p build
