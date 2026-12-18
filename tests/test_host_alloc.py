# SPDX-License-Identifier: Apache-2.0

import gc

import pytest
import torch

from tests import register_ops as ops

MIB = 1 << 20


def _mapped_bytes(address: int) -> int:
    """Size of this process's mapping that holds address, or 0."""
    with open("/proc/self/maps", encoding="utf-8") as f:
        for line in f:
            start, end = (int(x, 16) for x in line.split()[0].split("-"))
            if start <= address < end:
                return end - start
    return 0


def _gather(host: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Read rows of host inside a kernel with hisparse_gather_compact."""
    top_k = rows.numel()
    hot = torch.zeros(1, top_k, host.shape[1], dtype=host.dtype, device="xpu")
    torch.ops._C_cache_ops.hisparse_gather_compact(
        host, hot, rows[None],
        torch.arange(top_k, dtype=torch.int32, device="xpu")[None],
        torch.full((1, ), top_k, dtype=torch.int32, device="xpu"))
    return hot[0]


def test_host_alloc_is_exact_and_pinned() -> None:
    n_bytes = 3 * MIB + 5
    buf = ops.xpu_host_alloc(n_bytes)
    assert buf.device.type == "cpu"
    assert buf.dtype == torch.uint8
    assert buf.shape == (n_bytes, )
    assert buf.untyped_storage().nbytes() == n_bytes
    assert buf.data_ptr() % 4096 == 0
    assert buf.is_pinned()


def test_host_alloc_is_kernel_readable() -> None:
    rows, width = 1024, 64
    host = ops.xpu_host_alloc(rows * width * 2).view(torch.int16)
    host = host.view(rows, width)
    # Explicit devices: other test modules leak torch.set_default_device().
    host.copy_(torch.arange(rows * width, device="cpu").view(rows, width))
    picked = torch.randperm(rows, device="cpu")[:128].to(torch.int32)
    out = _gather(host, picked.to("xpu"))
    assert torch.equal(out.cpu(), host[picked.long()])


def test_host_alloc_view_outlives_base() -> None:
    base = ops.xpu_host_alloc(4 * MIB)
    base.fill_(7)
    view = base[MIB:2 * MIB]
    del base
    gc.collect()
    assert view.eq(7).all()


def test_host_alloc_free_waits_for_kernels() -> None:
    """Dropping the buffer waits for queued kernels that may still read it."""
    rows, width = 1024, 64
    host = ops.xpu_host_alloc(rows * width * 2).view(torch.int16)
    host = host.view(rows, width)
    host.fill_(3)
    picked = torch.arange(rows, dtype=torch.int32, device="xpu")
    busy = a = torch.randn(4096, 4096, device="xpu")
    torch.xpu.synchronize()
    for _ in range(20):  # keep the queue busy ahead of the gather
        busy = busy @ a
    out = _gather(host, picked)
    # Not Stream.query(): it can report a finished queue as busy on PVC.
    gathered = torch.xpu.Event()
    gathered.record()
    assert not gathered.query()
    del host
    assert gathered.query()
    assert out.eq(3).all()


def test_host_alloc_returns_memory() -> None:
    """Neither rounded up to a power of two nor cached after release.

    The GPU driver keeps freed blocks of up to 256 MiB, so use a larger one."""
    n_bytes = 300 * MIB
    buf = ops.xpu_host_alloc(n_bytes)
    address = buf.data_ptr()
    assert n_bytes <= _mapped_bytes(address) < 512 * MIB
    del buf
    assert _mapped_bytes(address) == 0


@pytest.mark.parametrize("n_bytes", [0, -1])
def test_host_alloc_rejects_empty(n_bytes: int) -> None:
    with pytest.raises(RuntimeError, match="must be positive"):
        ops.xpu_host_alloc(n_bytes)


def test_host_alloc_reports_device_limit() -> None:
    with pytest.raises(RuntimeError, match="max_mem_alloc_size"):
        ops.xpu_host_alloc(1 << 50)
