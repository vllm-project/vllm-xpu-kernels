# SPDX-License-Identifier: Apache-2.0
import os
import time

import pytest
import torch

import vllm_xpu_kernels._C  # noqa: F401
import vllm_xpu_kernels._xpu_C  # noqa: F401

DEVICES = [i for i in range(torch.xpu.device_count())]
ops = torch.ops._xpu_C


@pytest.mark.parametrize("device", DEVICES)
def test_vmm_round_trip(device) -> None:
    """Back the second granule of a two-granule reservation, use it from a
    kernel through a tensor view, then tear everything down."""
    granularity = ops.vmm_granularity(device)
    assert granularity > 0
    base = ops.vmm_reserve(2 * granularity)
    assert base != 0
    ptr = base + granularity
    handle = ops.vmm_create(granularity, device)
    try:
        ops.vmm_map(ptr, granularity, handle)
        try:
            ops.vmm_set_access(ptr, granularity, device)
            view = ops.vmm_tensor_from_ptr(ptr, granularity, device)
            assert view.device == torch.device("xpu", device)
            assert view.dtype == torch.uint8
            assert view.data_ptr() == ptr
            assert view.untyped_storage().nbytes() == granularity
            view.fill_(3)
            view[:256].copy_(
                torch.arange(256, device=view.device).to(torch.uint8))
            torch.xpu.synchronize(device)
            assert view[:256].cpu().tolist() == list(range(256))
            assert int(view[256:].sum()) == 3 * (granularity - 256)
            del view
        finally:
            ops.vmm_unmap(ptr, granularity)
    finally:
        ops.vmm_release(handle)
        ops.vmm_free_reserved(base, 2 * granularity)


@pytest.mark.parametrize("device", DEVICES)
def test_vmm_commit_reduces_free_memory(device) -> None:
    """Callers size what they map from getMemoryInfo, so mapped physical memory
    must be reported as used."""
    granularity = ops.vmm_granularity(device)
    size = max(256 << 20, granularity)
    size -= size % granularity
    torch.xpu.synchronize(device)
    # Earlier tests may leave the caching allocator holding most of the device.
    torch.xpu.empty_cache()
    # Freed memory shows up in getMemoryInfo only after a delay.
    time.sleep(1)
    free_before, _ = torch.ops._C_cache_ops.getMemoryInfo(device)
    if free_before < 2 * size:
        pytest.skip(f"Only {free_before} bytes free on xpu:{device}.")
    base = ops.vmm_reserve(size)
    try:
        handle = ops.vmm_create(size, device)
        try:
            ops.vmm_map(base, size, handle)
            free_after, _ = torch.ops._C_cache_ops.getMemoryInfo(device)
            ops.vmm_unmap(base, size)
        finally:
            ops.vmm_release(handle)
    finally:
        ops.vmm_free_reserved(base, size)
    assert free_before - free_after >= size // 2


def test_vmm_reports_errors() -> None:
    with pytest.raises(RuntimeError, match="Unknown VMM handle"):
        ops.vmm_release(-1)
    with pytest.raises(RuntimeError, match="Unknown VMM handle"):
        ops.vmm_map(0, 1, -1)
    with pytest.raises(RuntimeError, match="must be positive"):
        ops.vmm_reserve(0)
    for device in (-1, len(DEVICES), 256, -256):
        with pytest.raises(RuntimeError, match="Invalid XPU device index"):
            ops.vmm_granularity(device)
        with pytest.raises(RuntimeError, match="Invalid XPU device index"):
            ops.vmm_tensor_from_ptr(0, 0, device)
    if not DEVICES:
        return
    granularity = ops.vmm_granularity(DEVICES[0])
    handle = ops.vmm_create(granularity, DEVICES[0])
    try:
        with pytest.raises(RuntimeError, match="exportable=True"):
            ops.vmm_export_fd(handle)
    finally:
        ops.vmm_release(handle)
    with pytest.raises(RuntimeError, match="Invalid file descriptor"):
        ops.vmm_import_fd(-1, granularity, DEVICES[0])


@pytest.mark.parametrize("device", DEVICES)
def test_vmm_export_import_fd_shares_memory(device) -> None:
    """Import the dma-buf of an exportable allocation at a second address;
    both mappings must see each other's writes."""
    granularity = ops.vmm_granularity(device, True)
    size = 2 * granularity
    src_handle = ops.vmm_create(size, device, True)
    try:
        fd = ops.vmm_export_fd(src_handle)
        assert fd >= 0
        dst_handle = ops.vmm_import_fd(fd, size, device)
        os.close(fd)
        try:
            src_base = ops.vmm_reserve(size)
            dst_base = ops.vmm_reserve(size)
            try:
                ops.vmm_map(src_base, size, src_handle)
                ops.vmm_map(dst_base, size, dst_handle)
                try:
                    ops.vmm_set_access(src_base, size, device)
                    ops.vmm_set_access(dst_base, size, device)
                    src = ops.vmm_tensor_from_ptr(src_base, size, device)
                    dst = ops.vmm_tensor_from_ptr(dst_base, size, device)
                    assert src.data_ptr() != dst.data_ptr()
                    src.view(torch.int32).copy_(
                        torch.arange(size // 4, dtype=torch.int32,
                                     device=src.device))
                    dst[:256].fill_(7)
                    torch.xpu.synchronize(device)
                    assert torch.equal(dst, src)
                    assert int(src[:256].sum()) == 7 * 256
                    del src, dst
                finally:
                    ops.vmm_unmap(src_base, size)
                    ops.vmm_unmap(dst_base, size)
            finally:
                ops.vmm_free_reserved(src_base, size)
                ops.vmm_free_reserved(dst_base, size)
        finally:
            ops.vmm_release(dst_handle)
    finally:
        ops.vmm_release(src_handle)


@pytest.mark.parametrize("device", DEVICES)
def test_vmm_owning_tensor_releases_on_last_view(device) -> None:
    """The owning tensor keeps the mapping alive for views and unmaps,
    releases and frees once the last view is gone."""
    size = ops.vmm_granularity(device)
    handle = ops.vmm_create(size, device)
    base = ops.vmm_reserve(size)
    ops.vmm_map(base, size, handle)
    ops.vmm_set_access(base, size, device)
    owner = ops.vmm_owning_tensor(base, size, device, handle)
    view = owner[: size // 2].view(torch.int32)
    del owner
    view.fill_(3)
    torch.xpu.synchronize(device)
    assert int(view.sum()) == 3 * (size // 8)
    del view
    with pytest.raises(RuntimeError, match="Unknown VMM handle"):
        ops.vmm_release(handle)


@pytest.mark.parametrize("device", DEVICES)
def test_vmm_exportable_granularity(device) -> None:
    """Sizes rounded to the exportable granularity are accepted by
    vmm_create(exportable=True); sizes that only meet the plain
    granularity are not."""
    plain = ops.vmm_granularity(device)
    exportable = ops.vmm_granularity(device, True)
    assert exportable % plain == 0
    if exportable == plain:
        pytest.skip("device has a single page size")
    # Qwen3-8B embedding, 64 KiB aligned but not 2 MiB aligned
    size = 1244659712
    assert size % plain == 0 and size % exportable != 0
    with pytest.raises(RuntimeError, match="zePhysicalMemCreate"):
        ops.vmm_create(size, device, True)
    handle = ops.vmm_create(
        (size + exportable - 1) // exportable * exportable, device, True)
    ops.vmm_release(handle)
