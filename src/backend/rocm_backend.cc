/**
 *  Copyright (C) by StepAI Contributors. 2025.
 */

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

#include "ps/internal/gpu_backend.h"

#ifdef DMLC_USE_ROCM
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <immintrin.h>

#include "ps/internal/utils.h"

namespace ps {
namespace {

hipStream_t CurrentStream(void* stream) {
  return stream ? static_cast<hipStream_t>(stream)
                : c10::hip::getCurrentHIPStream().stream();
}

// Copying a zero on the producer stream provides a host-visible completion
// flag without a device-wide synchronization. Only the flag needs pinning.
struct MemEvent {
  int* gpu_flag = nullptr;
  int* cpu_flag = nullptr;

  ~MemEvent() {
    if (gpu_flag) (void)hipFree(gpu_flag);
    if (cpu_flag) (void)hipHostFree(cpu_flag);
  }
};

}  // namespace

GpuBackend::GpuBackend() {
  Environment::Get()->find("STEPMESH_MEM_SYNC", &mem_sync_, mem_sync_);
}

int GpuBackend::SetDevice(int dev) {
  C10_HIP_CHECK(hipSetDevice(dev));
  gpu_idx_.store(dev, std::memory_order_relaxed);
  return BACKEND_OK;
}

int GpuBackend::GetDeviceId() {
  int dev;
  C10_HIP_CHECK(hipGetDevice(&dev));
  return dev;
}

int GpuBackend::DoInitGpu() {
  // The device is per thread, and PyTorch can switch it between calls.
  const int dev = gpu_idx_.load(std::memory_order_relaxed);
  PS_CHECK_GE(dev, 0) << "GPU backend device is not initialized";
  if (GetDeviceId() != dev) C10_HIP_CHECK(hipSetDevice(dev));
  return dev;
}

void GpuBackend::FlushHdp() {
  // Rendezvous completions run on the CQ polling thread, which may still
  // have the default HIP device selected.
  const int dev = DoInitGpu();
  using FlushFn = hipError_t (*)();
  static const auto flush = [] {
    auto fn = reinterpret_cast<FlushFn>(dlsym(RTLD_DEFAULT, "duDeviceFlushHDP"));
    PS_VLOG(1) << (fn ? "ROCm HDP method: duDeviceFlushHDP"
                      : "ROCm HDP method: hdpMemFlushCntl");
    return fn;
  }();
  if (flush) {
    C10_HIP_CHECK(flush());
    return;
  }

  // Stock HIP exposes the memory coherency register in device properties.
  // Cache it per thread and logical device, never across a device switch.
  static thread_local int mapped_device = -1;
  static thread_local volatile unsigned int* reg = nullptr;
  if (mapped_device != dev) {
    hipDeviceProp_t props{};
    C10_HIP_CHECK(hipGetDeviceProperties(&props, dev));
    PS_CHECK(props.hdpMemFlushCntl)
        << "ROCm GPU " << dev << " has no HDP memory flush register";
    reg = props.hdpMemFlushCntl;
    mapped_device = dev;
  }
  *reg = 1;
  (void)*reg;  // Drain the posted MMIO store before proceeding.
}

at::Device GpuBackend::GetDevice() {
  // PyTorch exposes HIP devices through its CUDA device type.
  return {at::kCUDA, static_cast<at::DeviceIndex>(DoInitGpu())};
}

void* GpuBackend::Alloc(uint64_t size) {
  DoInitGpu();
  void* ptr = nullptr;
  C10_HIP_CHECK(hipMalloc(&ptr, size));
  return ptr;
}

void GpuBackend::Free(void* m) {
  DoInitGpu();
  PS_CHECK_NE(m, nullptr) << "backend cannot free null memory";
  C10_HIP_CHECK(hipFree(m));
}

void* GpuBackend::CreateEvent() {
  DoInitGpu();
  if (mem_sync_) {
    auto ev = std::make_unique<MemEvent>();
    C10_HIP_CHECK(hipHostMalloc(&ev->cpu_flag, sizeof(int)));
    C10_HIP_CHECK(hipMalloc(&ev->gpu_flag, sizeof(int)));
    *ev->cpu_flag = 0;
    C10_HIP_CHECK(hipMemcpy(ev->gpu_flag, ev->cpu_flag, sizeof(int),
                            hipMemcpyHostToDevice));
    return ev.release();
  }
  hipEvent_t ev;
  C10_HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
  return ev;
}

int GpuBackend::FreeEvent(void* event) {
  DoInitGpu();
  PS_CHECK_NE(event, nullptr) << "backend cannot free null event";
  if (mem_sync_) {
    delete static_cast<MemEvent*>(event);
  } else {
    C10_HIP_CHECK(hipEventDestroy(static_cast<hipEvent_t>(event)));
  }
  return BACKEND_OK;
}

int GpuBackend::RecordEvent(void* event, void* stream) {
  DoInitGpu();
  PS_CHECK_NE(event, nullptr) << "backend cannot record null event";
  if (mem_sync_) {
    auto* ev = static_cast<MemEvent*>(event);
    __atomic_store_n(ev->cpu_flag, 1, __ATOMIC_RELEASE);
    C10_HIP_CHECK(hipMemcpyAsync(ev->cpu_flag, ev->gpu_flag, sizeof(int),
                                 hipMemcpyDeviceToHost, CurrentStream(stream)));
  } else {
    C10_HIP_CHECK(hipEventRecord(static_cast<hipEvent_t>(event),
                                CurrentStream(stream)));
  }
  return BACKEND_OK;
}

int GpuBackend::SyncEvent(void* event) {
  DoInitGpu();
  PS_CHECK_NE(event, nullptr) << "backend cannot sync null event";
  if (mem_sync_) {
    auto* ev = static_cast<MemEvent*>(event);
    while (__atomic_load_n(ev->cpu_flag, __ATOMIC_ACQUIRE)) _mm_pause();
  } else {
    C10_HIP_CHECK(hipEventSynchronize(static_cast<hipEvent_t>(event)));
  }
  return BACKEND_OK;
}

}  // namespace ps
#endif  // DMLC_USE_ROCM
