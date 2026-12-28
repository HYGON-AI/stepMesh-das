/* Copyright (c) 2025, StepFun Authors. All rights reserved. */

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

#ifndef PRIVATE_OPS_
#define PRIVATE_OPS_

#include "./util.h"
#include "./public.hpp"

#include <future>
#include <thread>

#if defined(DMLC_USE_ROCM)
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#elif defined(DMLC_USE_CUDA)
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#endif

using namespace ps;
#if defined(DMLC_USE_CUDA) || defined(DMLC_USE_ROCM)
class SimpleNotify {
 private:
  uint32_t notify_cnt = 1;
#ifdef DMLC_USE_ROCM
  // HIP signal memory is an eight-byte host-visible allocation.
  uint64_t* hflag = nullptr;
#else
  CUdeviceptr dflag = 0;
  uint32_t* hflag = nullptr;
#endif
  std::thread th_;
  std::future<std::vector<ServerDataBatch>> fut;

  void enqueue_wait(uint32_t value) {
    TORCH_CHECK(hflag, "call SimpleNotify.init() before waiting");
#ifdef DMLC_USE_ROCM
    auto stream = c10::hip::getCurrentHIPStream().stream();
    C10_HIP_CHECK(hipStreamWaitValue32(stream, hflag, value, hipStreamWaitValueGte));
#else
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(cuStreamWaitValue32((CUstream)stream, dflag, value,
                                    CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS,
                "cuStreamWaitValue32 failed");
#endif
  }

  void signal(uint32_t value) {
    __atomic_store_n(hflag, value, __ATOMIC_RELEASE);
  }

 public:
  void init() {
    if (hflag) return;
#ifdef DMLC_USE_ROCM
    C10_HIP_CHECK(hipExtMallocWithFlags(reinterpret_cast<void**>(&hflag),
                                        sizeof(*hflag), hipMallocSignalMemory));
#else
    AT_CUDA_CHECK(cudaHostAlloc(&hflag, sizeof(*hflag), cudaHostAllocMapped));
    AT_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dflag), hflag, 0));
#endif
    signal(0);
  }

  ~SimpleNotify() {
    wait_event_done();
    if (fut.valid()) fut.wait();
    if (!hflag) return;
    // Complete a standalone block_now_stream() before releasing its memory.
    signal(notify_cnt);
#ifdef DMLC_USE_ROCM
    (void)hipFree(hflag);
#else
    (void)cudaFreeHost(hflag);
#endif
  }

  void wait_event_done() {
    if (th_.joinable()) th_.join();
  }

  void stream_wait_event(int handler) {
    wait_event_done();
    const auto value = notify_cnt++;
    enqueue_wait(value);
    th_ = std::thread([handler, value, this] {
      fworker_->Wait(handler);
      signal(value);
    });
  }

  void block_now_stream() { enqueue_wait(notify_cnt); }

  void block_now_stream_and_get_batch() {
    const auto value = notify_cnt++;
    enqueue_wait(value);
    fut = std::async(std::launch::async, [this, value] {
      auto ret = get_batch();
      signal(value);
      return ret;
    });
  }

  std::vector<ServerDataBatch> get_future_batch_data() {
    return fut.get();
  }
};

void pybind_private(py::module &m) {
  py::class_<SimpleNotify>(m, "SimpleNotify")
      .def(py::init<>())
      .def("init", &SimpleNotify::init)
      .def("block_now_stream_and_get_batch", &SimpleNotify::block_now_stream_and_get_batch,
           py::call_guard<py::gil_scoped_release>())
      .def("get_future_batch_data", &SimpleNotify::get_future_batch_data,
           py::call_guard<py::gil_scoped_release>())
      .def("block_now_stream", &SimpleNotify::block_now_stream)
      .def("wait_event_done", &SimpleNotify::wait_event_done,
           py::call_guard<py::gil_scoped_release>())
      .def("stream_wait_event", &SimpleNotify::stream_wait_event,
           py::call_guard<py::gil_scoped_release>());
}
#else
void pybind_private(py::module &m) {}
#endif

#endif  // PRIVATE_OPS_
