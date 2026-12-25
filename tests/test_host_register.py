# SPDX-License-Identifier: Apache-2.0

import ctypes
import mmap
import os

import pytest
import torch

from tests import register_ops as ops

DEVICES = [
    f"xpu:{i}" for i in range(1 if torch.xpu.device_count() == 1 else 2)
]

# CI/mini scope parameter overrides
MINI_PYTEST_PARAMS = {
    "test_host_register_mmap_roundtrip": {
        "device": ["xpu:0"],
    },
    "test_host_register_mmap_kernel_read": {
        "device": ["xpu:0"],
    },
    "test_host_register_beyond_max_alloc_size": {
        "device": ["xpu:0"],
    },
    "test_host_register_opts_out_of_numa_balancing": {
        "device": ["xpu:0"],
    },
    "test_host_register_rejects_overlap": {
        "device": ["xpu:0"],
    },
    "test_host_register_rejects_unaligned": {
        "device": ["xpu:0"],
    },
    "test_host_register_rejects_empty": {
        "device": ["xpu:0"],
    },
}


@pytest.fixture(autouse=True, scope="module")
def _force_cpu_default_device():
    """Guard against default-device leakage from other test modules.

    Some tests (e.g. in test_cache.py) call `torch.set_default_device(...)`
    without restoring it, which is process-global state. If that leaks in
    here, plain `torch.tensor(...)`/`torch.arange(...)` calls below would
    silently land on XPU instead of CPU, breaking the CPU-only tensor
    contract that `swap_blocks_batch` requires for its address/size args.
    """
    original = torch.get_default_device()
    torch.set_default_device("cpu")
    yield
    torch.set_default_device(original)


def _private_mmap(n_bytes: int) -> mmap.mmap:
    """Private anonymous memory, like vLLM's CPU KV pools.

    NUMA balancing skips the shared mapping mmap.mmap(-1, n) creates.
    """
    return mmap.mmap(-1, n_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)


_MPOL_DEFAULT, _MPOL_LOCAL, _MPOL_F_ADDR = 0, 4, 2
_SYS_GET_MEMPOLICY, _SYS_MBIND = 239, 237  # x86_64


def _syscall(*args) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    return 0 if libc.syscall(*args) == 0 else ctypes.get_errno()


def _mem_policy(addr: int) -> int:
    mode = ctypes.c_int()
    assert _syscall(_SYS_GET_MEMPOLICY, ctypes.byref(mode), None,
                    ctypes.c_ulong(0), ctypes.c_void_p(addr),
                    ctypes.c_ulong(_MPOL_F_ADDR)) == 0
    return mode.value

@pytest.mark.parametrize("device", DEVICES)
def test_host_register_mmap_roundtrip(device: str) -> None:
    """Registered mmap memory must still transfer correct bytes.

    Registration flips swap_blocks_batch from the synchronous pageable path to
    async DMA, so this guards against the copy being observed before it lands.
    """
    num_blocks = 8
    block_size_in_bytes = 4096
    total = num_blocks * block_size_in_bytes

    torch.xpu.set_device(device)

    with _private_mmap(total) as region:
        host = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        try:
            host_ptr = host.data_ptr()

            assert ops.xpu_host_register(host_ptr, total)
            try:
                expected = torch.randint(0, 256, (total, ), dtype=torch.uint8)
                dev = expected.to(device)

                # D2H into the registered region.
                sizes = torch.full((num_blocks, ),
                                   block_size_in_bytes,
                                   dtype=torch.uint64)
                offsets = torch.arange(num_blocks) * block_size_in_bytes
                src = (offsets + dev.data_ptr()).to(torch.uint64)
                dst = (offsets + host_ptr).to(torch.uint64)
                ops.swap_blocks_batch(src, dst, sizes)
                torch.xpu.synchronize()
                torch.testing.assert_close(host, expected)

                # H2D back out of the registered region.
                out = torch.zeros(total, dtype=torch.uint8, device=device)
                src = (offsets + host_ptr).to(torch.uint64)
                dst = (offsets + out.data_ptr()).to(torch.uint64)
                ops.swap_blocks_batch(src, dst, sizes)
                torch.xpu.synchronize()
                torch.testing.assert_close(out.cpu(), expected)
            finally:
                assert ops.xpu_host_unregister(host_ptr)
        finally:
            del host


def _kernel_read_rows(host: torch.Tensor, rows: torch.Tensor,
                      device: str) -> torch.Tensor:
    """Read 16 rows of a 2D host tensor with a GPU kernel."""
    hot = torch.zeros((4, 4, host.shape[1]), dtype=host.dtype, device=device)
    rows = rows.to(device=device, dtype=torch.int32).view(1, 16)
    slots = torch.arange(16, dtype=torch.int32, device=device).view(1, 16)
    torch.ops._C_cache_ops.hisparse_gather_plan(host, hot, rows, slots,
                                                 torch.ones_like(slots))
    torch.xpu.synchronize()
    return hot.view(16, -1).cpu()


def _supports_usm_host_register(device: str) -> bool:
    """Return True if xpu_host_register produces USM host memory."""
    torch.xpu.set_device(device)
    page = os.sysconf("SC_PAGE_SIZE")
    with _private_mmap(page) as region:
        buf = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        try:
            if not ops.xpu_host_register(buf.data_ptr(), page):
                return False
            try:
                return buf.is_pinned()
            finally:
                ops.xpu_host_unregister(buf.data_ptr())
        finally:
            del buf


@pytest.mark.parametrize("device", DEVICES)
def test_host_register_mmap_kernel_read(device: str) -> None:
    """Page-aligned registration on a capable device yields USM host memory
    that GPU kernels on that device can read directly."""
    if not _supports_usm_host_register(device):
        pytest.skip("device does not support ext_oneapi_register_host_memory")
    host_rows = 16
    row_width = 1024
    total = host_rows * row_width  # 16 KiB, page-aligned

    torch.xpu.set_device(device)

    with _private_mmap(total) as region:
        host = torch.frombuffer(memoryview(region),
                                dtype=torch.uint8).view(host_rows, row_width)
        try:
            host.copy_(
                torch.randint(0,
                              256, (host_rows, row_width),
                              dtype=torch.uint8))
            host_ptr = host.data_ptr()

            assert ops.xpu_host_register(host_ptr, total)
            try:
                assert host.is_pinned()
                # Duplicate registration in the same context is ref-counted.
                assert ops.xpu_host_register(host_ptr, total)
                assert ops.xpu_host_unregister(host_ptr)

                got = _kernel_read_rows(host, torch.arange(host_rows), device)
                torch.testing.assert_close(got, host)
            finally:
                torch.xpu.synchronize()
                assert ops.xpu_host_unregister(host_ptr)
        finally:
            del host


@pytest.mark.parametrize("device", ["xpu:0"])
def test_host_register_beyond_max_alloc_size(device: str) -> None:
    """A range larger than one register_host_memory call allows is
    registered in chunks; kernels can read rows past the first chunk."""
    if not _supports_usm_host_register(device):
        pytest.skip("device does not support ext_oneapi_register_host_memory")
    torch.xpu.set_device(device)
    row_width = 4096
    # max_mem_alloc_size never exceeds the device memory.
    total = (torch.xpu.get_device_properties(device).total_memory //
             row_width + 1) * row_width
    page = os.sysconf("SC_PAGE_SIZE")
    if os.sysconf("SC_AVPHYS_PAGES") * page < 2 * total:
        pytest.skip("not enough free host memory to pin the range")

    with _private_mmap(total) as region:
        host = torch.frombuffer(memoryview(region),
                                dtype=torch.uint8).view(-1, row_width)
        try:
            rows = torch.arange(host.shape[0] - 16, host.shape[0])
            host[rows] = torch.randint(0,
                                       256, (16, row_width),
                                       dtype=torch.uint8)
            assert ops.xpu_host_register(host.data_ptr(), total)
            try:
                got = _kernel_read_rows(host, rows, device)
                torch.testing.assert_close(got, host[rows])
            finally:
                assert ops.xpu_host_unregister(host.data_ptr())
        finally:
            del host


@pytest.mark.skipif(os.uname().machine != "x86_64",
                    reason="uses x86_64 syscall numbers")
@pytest.mark.parametrize("device", ["xpu:0"])
def test_host_register_opts_out_of_numa_balancing(device: str) -> None:
    """The driver bans the device's VM when NUMA balancing keeps invalidating
    a registered range, so the range carries an explicit NUMA policy until its
    last unregister."""
    torch.xpu.set_device(device)
    with _private_mmap(8192) as region:
        buf = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        try:
            base = buf.data_ptr()
            if _syscall(_SYS_MBIND, ctypes.c_void_p(base),
                        ctypes.c_ulong(8192), _MPOL_DEFAULT, None,
                        ctypes.c_ulong(0), 0) != 0:
                pytest.skip("mbind is not permitted")
            assert _mem_policy(base) == _MPOL_DEFAULT
            assert ops.xpu_host_register(base, 8192)
            try:
                assert ops.xpu_host_register(base, 8192)
                assert ops.xpu_host_unregister(base)
                assert _mem_policy(base) == _MPOL_LOCAL
            finally:
                assert ops.xpu_host_unregister(base)
            assert _mem_policy(base) == _MPOL_DEFAULT
        finally:
            del buf


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="needs two XPUs")
def test_host_register_rejects_conflict() -> None:
    """A registered pointer cannot be registered again with another size or
    for another device; the original registration is kept."""
    with mmap.mmap(-1, 8192) as region:
        buf = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        try:
            base = buf.data_ptr()
            torch.xpu.set_device("xpu:0")
            assert ops.xpu_host_register(base, 8192)
            try:
                assert not ops.xpu_host_register(base, 4096)
                torch.xpu.set_device("xpu:1")
                assert not ops.xpu_host_register(base, 8192)
            finally:
                assert ops.xpu_host_unregister(base)
            assert not ops.xpu_host_unregister(base)
        finally:
            del buf


@pytest.mark.parametrize("device", ["xpu:0"])
def test_host_register_rejects_overlap(device: str) -> None:
    """Ranges overlapping an existing registration are rejected, while
    adjacent non-overlapping ranges succeed."""
    torch.xpu.set_device(device)
    page = os.sysconf("SC_PAGE_SIZE")
    with _private_mmap(4 * page) as region:
        buf = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        try:
            base = buf.data_ptr()
            # Register middle two pages: [page, 3*page)
            assert ops.xpu_host_register(base + page, 2 * page)
            try:
                assert not ops.xpu_host_register(base,
                                                 2 * page)  # overlaps start
                assert not ops.xpu_host_register(base + 2 * page,
                                                 2 * page)  # overlaps end
                assert not ops.xpu_host_register(base + 2 * page,
                                                 page)  # inside
                assert not ops.xpu_host_register(base, 4 * page)  # superset
                # Adjacent ranges do not overlap and must succeed.
                assert ops.xpu_host_register(base, page)
                assert ops.xpu_host_register(base + 3 * page, page)
                assert ops.xpu_host_unregister(base)
                assert ops.xpu_host_unregister(base + 3 * page)
            finally:
                assert ops.xpu_host_unregister(base + page)
        finally:
            del buf


@pytest.mark.parametrize("device", ["xpu:0"])
def test_host_register_rejects_unaligned(device: str) -> None:
    """Non-page-aligned pointers and sizes are rejected."""
    torch.xpu.set_device(device)

    with mmap.mmap(-1, 8192) as region:
        buf = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        base = buf.data_ptr()

        assert not ops.xpu_host_register(base + 16, 4096)
        assert not ops.xpu_host_register(base, 3000)
        assert not ops.xpu_host_unregister(base + 16)
        del buf


@pytest.mark.parametrize("device", ["xpu:0"])
def test_host_register_rejects_empty(device: str) -> None:
    """Degenerate ranges report failure instead of registering nothing."""
    torch.xpu.set_device(device)
    buf = torch.zeros(4096, dtype=torch.uint8)

    assert not ops.xpu_host_register(0, 4096)
    assert not ops.xpu_host_register(buf.data_ptr(), 0)
    assert not ops.xpu_host_unregister(0)
