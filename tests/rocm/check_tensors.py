# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Two-node numerical checks on a non-default PyTorch HIP stream."""
import os

import torch

import fserver_lib as f


# Receive capacities are established per key at the first rendezvous.
CASES = [(torch.float32, (3, 1024)), (torch.float16, (5, 7168)),
         (torch.bfloat16, (8, 4096))]
ROUNDS = 4


def payload(dtype, shape, step):
    # Small integers keep every sum exact even for BF16. Change data on reuse.
    v = torch.arange(shape[0] * shape[1], device="cuda").view(shape)
    return [(v % 31 + step).to(dtype), (v % 13 + 2 * step).to(dtype)]


def check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0,
                               check_dtype=True, check_device=True)


def receive(notify, use_notify):
    if use_notify:
        notify.block_now_stream_and_get_batch()
        result = notify.get_future_batch_data()
    else:
        result = f.get_batch()
    (batch,) = result
    return batch


def exercise(role):
    assert torch.version.hip and torch.cuda.is_available()
    torch.cuda.set_device(0)
    notify = f.SimpleNotify()
    notify.init()
    stream = torch.cuda.Stream()
    checked = 0
    # Retain storage through completion and deliberately vary the addresses
    # for the same keys. The third round reuses the original buffers.
    buffers = []
    with torch.cuda.stream(stream):
        for iteration in range(ROUNDS):
            for i, (dtype, shape) in enumerate(CASES):
                step = iteration * len(CASES) + i
                inputs = payload(dtype, shape, step)
                keys = [4 * i, 4 * i + 1]
                use_notify = iteration % 2 == 1
                if role == "worker":
                    if iteration == 2:
                        prev, out = buffers[i]
                        out.fill_(-1)
                        for a, b in zip(prev, inputs):
                            a.copy_(b)
                        inputs = prev
                    else:
                        out = torch.full_like(inputs[0], -1)
                    buffers.append((inputs, out))
                    handle = f.push_pull(inputs, keys, [out], [4 * i + 2])
                    if use_notify:
                        notify.stream_wait_event(handle)
                    else:
                        f.wait(handle)
                    # Enqueue a dependent operation before joining the waiter.
                    observed = out.clone()
                    if use_notify:
                        notify.wait_event_done()
                    check(observed, inputs[0] + inputs[1])
                    checked += observed.numel()
                else:
                    handle, tensors, received_keys = receive(notify, use_notify)
                    assert len(tensors) == len(received_keys) == 2
                    by_key = dict(zip(received_keys, tensors))
                    for key, expected in zip(keys, inputs):
                        check(by_key[key], expected)
                        checked += expected.numel()
                    reply = by_key[keys[0]] + by_key[keys[1]]
                    f.respond([reply], handle)

        # Pull-only requests use the single-message path. Also exercise a
        # completely new key after all cached, batched transfers.
        for step in (1, 2):
            value = torch.full((7, 512), step, dtype=torch.float16, device="cuda")
            if role == "worker":
                out = torch.full_like(value, -1)
                buffers.append(([], out))
                f.wait(f.push_pull([], [], [out], [32]))
                check(out, value)
                checked += out.numel()
            else:
                handle, tensors, keys = receive(notify, False)
                assert not tensors and not keys
                f.respond([value], handle)

        # Increasing views have the same base pointer but need a larger MR.
        # A fresh key is required because the peer's receive capacity is fixed.
        storage = torch.empty((2, 8192), dtype=torch.float32, device="cuda")
        buffers.append(storage)
        for key, size in [(40, 512), (44, 8192)]:
            source = storage[0, :size].fill_(key)
            target = storage[1, :size]
            if role == "worker":
                target.fill_(-1)
                handle = f.push_pull([source], [key], [target], [key + 1])
                notify.stream_wait_event(handle)
                observed = target.clone()
                notify.wait_event_done()
                check(observed, source + 1)
                checked += size
            else:
                handle, tensors, keys = receive(notify, True)
                assert keys == [key]
                check(tensors[0], source)
                checked += size
                # respond() sends asynchronously. Only the next request from
                # this serial worker guarantees it consumed the last reply.
                # Do not overwrite the overlapping view before receive().
                target.fill_(-777)
                target.copy_(tensors[0]).add_(1)
                f.respond([target], handle)
    stream.synchronize()
    return buffers, checked


def main():
    role = os.environ["DMLC_ROLE"]
    print("role", role, "module", f.__file__, "HIP", torch.version.hip, flush=True)
    f.init()
    if role != "scheduler":
        buffers, checked = exercise(role)
    f.stop()
    if role != "scheduler":
        label = "TENSOR_CHECK" if role == "worker" else "SERVER_CHECK"
        print(label, "PASS", "batches", ROUNDS * len(CASES), "pulls", 2, "views", 2,
              "elements", checked, "FP32 FP16 BF16", flush=True)


if __name__ == "__main__":
    main()
