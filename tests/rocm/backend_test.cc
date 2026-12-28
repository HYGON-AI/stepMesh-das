// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

// Standalone HIP backend check. Run in separate processes for each event mode.
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <iostream>
#include <thread>

#include "ps/internal/gpu_backend.h"

int main() {
  int count;
  C10_HIP_CHECK(hipGetDeviceCount(&count));
  PS_CHECK_GT(count, 0);

  ps::GpuBackend backend;
  const int device = count > 1 ? 1 : 0;
  backend.SetDevice(device);
  PS_CHECK_EQ(backend.GetDeviceId(), device);
  PS_CHECK_EQ(backend.GetDevice().index(), device);

  // Mimic an external device switch after the backend has already been used.
  C10_HIP_CHECK(hipSetDevice(0));
  PS_CHECK_EQ(backend.GetDeviceId(), 0);
  constexpr size_t bytes = 4096;
  auto* gpu = backend.Alloc(bytes);
  PS_CHECK_EQ(backend.GetDeviceId(), device);
  unsigned char* host = nullptr;
  C10_HIP_CHECK(hipHostMalloc(&host, bytes));
  hipStream_t stream;
  C10_HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  auto* event = backend.CreateEvent();
  for (int value = 1; value <= 16; ++value) {
    hipStream_t producer = value % 2 ? stream : nullptr;
    C10_HIP_CHECK(hipMemsetAsync(gpu, value, bytes, producer));
    C10_HIP_CHECK(hipMemcpyAsync(host, gpu, bytes, hipMemcpyDeviceToHost, producer));
    PS_CHECK_EQ(backend.RecordEvent(event, producer), ps::BACKEND_OK);
    std::thread consumer([&] {
      PS_CHECK_EQ(backend.SyncEvent(event), ps::BACKEND_OK);
      // The first send may be posted by a different HIP thread.
      C10_HIP_CHECK(hipSetDevice(0));
      backend.FlushHdp();
      PS_CHECK_EQ(backend.GetDeviceId(), device);
      PS_CHECK(std::all_of(host, host + bytes, [value](unsigned char x) {
        return x == value;
      }));
    });
    consumer.join();
  }
  backend.FreeEvent(event);
  C10_HIP_CHECK(hipStreamDestroy(stream));
  C10_HIP_CHECK(hipHostFree(host));
  backend.Free(gpu);
  std::cout << "HIP_BACKEND PASS device=" << device
            << " transfers=16 hdp_flushes=16\n";
}
