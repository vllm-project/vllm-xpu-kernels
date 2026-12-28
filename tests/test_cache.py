# SPDX-License-Identifier: Apache-2.0

import mmap
import random
from typing import Optional

import numpy as np
import pytest
import torch

from tests import register_ops as ops
from tests.register_ops import reshape_and_cache, reshape_and_cache_flash
from tests.utils import (KERNEL_DEVICE, _convert_from_fp8,
                         create_kv_caches_with_pinned,
                         create_kv_caches_with_random,
                         create_kv_caches_with_random_flash, opcheck,
                         seed_everything)

COPYING_DIRECTION = [("xpu", "cpu"), ("xpu", "xpu"), ("cpu", "xpu")]
DTYPES = [torch.half, torch.bfloat16, torch.float]
NUM_TOKENS = [42]  # Arbitrary values for testing
NUM_LAYERS = [1]  # Arbitrary values for testing
NUM_HEADS = [8]  # Arbitrary values for testing
HEAD_SIZES = [64, 80, 120, 256]
BLOCK_SIZES = [8, 16, 32]

# Parameters for MLA tests.
KV_LORA_RANKS = [512]
QK_ROPE_HEAD_DIMS = [64]
NUM_TOKENS_MLA = [42]
BLOCK_SIZES_MLA = [16]
NUM_BLOCKS_MLA = [8]

# Arbitrary values for testing
# don't make it too large. e.g. [1024, 36000] will OOM
NUM_BLOCKS = [1024]

NUM_MAPPINGS = [256]  # Arbitrary values for testing

SEEDS = [0]
DEVICES = [
    f"xpu:{i}" for i in range(1 if torch.xpu.device_count() == 1 else 2)
]

KV_CACHE_DTYPE = ["auto"]  # FIXME: will add "fp8" when accuracy is improved
KV_CACHE_DTYPE_ALL = ["auto", "fp8"]

# For now, disable "test_aot_dispatch_dynamic" since there are some
# bugs related to this test in PyTorch 2.4.
DEFAULT_OPCHECK_TEST_UTILS: tuple[str, ...] = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
)

@pytest.mark.parametrize("dtype", [torch.uint8, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("use_seq_starts", [False, True])
@pytest.mark.parametrize(
    "lengths,total_tokens",
    [
        pytest.param([0, 0, 0, 0], 0, id="empty"),
        pytest.param([0, 1, 69, 0], 70, id="full"),
        pytest.param([0, 1, 69, 0], 18, id="clipped"),
    ],
)
@pytest.mark.parametrize(
    "entry_size,padding,offset",
    [
        pytest.param(576, 0, 0, id="contiguous-vectorized"),
        pytest.param(36, 0, 1, id="contiguous-byte"),
        pytest.param(576, 16, 16, id="strided-vectorized"),
        pytest.param(36, 1, 1, id="strided-byte"),
    ],
)
@torch.inference_mode()
def test_cp_gather_cache(dtype, use_seq_starts, lengths, total_tokens,
                         entry_size, padding, offset):
    """All four page-copy paths preserve bytes and destination guards."""
    device = "xpu"
    block_size, num_blocks = 16, 8
    batch_size = len(lengths)
    seed_everything(0)
    row_size = entry_size + padding
    storage = torch.empty(num_blocks * block_size * row_size + offset,
                          dtype=dtype,
                          device=device)
    storage.view(torch.uint8).random_(0, 256)
    src = storage[offset:].view(num_blocks, block_size, row_size)
    src = src[..., :entry_size].view(num_blocks, block_size, 4,
                                     entry_size // 4)
    starts = torch.tensor([3, 5, 17, 1], dtype=torch.int32, device=device)
    seq_starts = starts if use_seq_starts else None
    offsets = [0, *np.cumsum(lengths).tolist()]
    cu_seq_lens = torch.tensor(offsets, dtype=torch.int32, device=device)
    table_storage = torch.stack(
        [torch.randperm(num_blocks, device=device) for _ in lengths])
    block_table = table_storage.to(torch.int32).repeat_interleave(2, 1)[:, ::2]
    dst_storage = torch.zeros((total_tokens + 1) * row_size + offset,
                              dtype=dtype,
                              device=device)
    dst = dst_storage[offset:].view(-1, row_size)[1:, :entry_size]
    expected = []
    for req, length in enumerate(lengths):
        length = max(min(length, total_tokens - offsets[req]), 0)
        start = [3, 5, 17, 1][req] if use_seq_starts else 0
        tokens = torch.arange(start, start + length, device=device)
        blocks = block_table[req, tokens // block_size].long()
        expected.append(src[blocks, tokens % block_size].reshape(
            length, entry_size).view(torch.uint8))
    expected_bytes = torch.cat(expected)
    expected_storage = dst_storage.clone()
    expected_dst = expected_storage[offset:].view(-1,
                                                  row_size)[1:, :entry_size]
    expected_dst.view(torch.uint8).copy_(expected_bytes)
    ops.cp_gather_cache(src, dst, block_table, cu_seq_lens, batch_size,
                        seq_starts)
    torch.testing.assert_close(dst_storage.view(torch.uint8),
                               expected_storage.view(torch.uint8),
                               rtol=0,
                               atol=0)
    opcheck(torch.ops._C_cache_ops.cp_gather_cache,
            (src, dst, block_table, cu_seq_lens, batch_size, seq_starts),
            test_utils=DEFAULT_OPCHECK_TEST_UTILS)


#override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "num_tokens": [1],
        "head_size": [8],
        "num_blocks": [4],
        "block_size": [8],
    },
    "test_reshape_and_cache_flash_strided_layouts": {
        "layout": ["lb2hnc", "2lbhnc", "lbhn2c"],
        "head_size": [128],
        "block_size": [16],
        "dtype": [torch.bfloat16],
        "device": ["xpu:0"],
        "kv_cache_dtype": ["auto", "fp8"],
    },
    "test_concat_and_cache_mla": {
        "num_tokens": [1],
        "num_blocks": [4],
        "block_size": [8],
    },
    "test_gather_cache_mla": {
        "num_blocks": [4],
        "block_size": [8],
        "max_seq_len": [4],
    },
    "test_swap_blocks": {
        "direction": [("xpu", "cpu")],
        "num_mappings": [8],
        "num_heads": [8],
        "head_size": [8],
        "block_size": [8],
        "num_blocks": [8],
        "dtype": [torch.bfloat16],
        "seed": [0],
        "device": ["xpu:0"],
        "kv_cache_dtype": KV_CACHE_DTYPE,
    },
    "test_swap_blocks_mla": {
        "kv_lora_rank": [8],
        "qk_rope_head_dim": [8],
        "block_size": [8],
        "num_blocks": [8],
        "dtype": [torch.bfloat16],
        "seed": [0],
        "device": ["xpu:0"],
        "kv_cache_dtype": KV_CACHE_DTYPE,
    },
    "test_swap_blocks_pinned": {
        "direction": [("cpu", "xpu")],
        "num_mappings": [8],
        "num_heads": [8],
        "head_size": [8],
        "block_size": [8],
        "num_blocks": [8],
        "dtype": [torch.bfloat16],
        "seed": [0],
        "device": ["xpu:0"],
        "kv_cache_dtype": KV_CACHE_DTYPE,
    },
    "test_swap_blocks_batch": {
        "direction": [("cpu", "xpu")],
        "device": ["xpu:0"],
    },
    "test_swap_blocks_batch_empty": {
        "device": ["xpu:0"],
    },
    "test_swap_blocks_batch_contiguous_runs": {
        "device": ["xpu:0"],
    },
    "test_swap_blocks_batch_d2h_mixed_registrations": {
        "device": ["xpu:0"],
    },
    "test_swap_blocks_batch_h2d_mutation_race": {
        "device": ["xpu:0"],
    },
    "test_swap_blocks_batch_h2d_pinned_no_snapshot": {
        "device": ["xpu:0"],
    },
    "test_swap_blocks_batch_h2d_registered_no_snapshot": {
        "device": ["xpu:0"],
    },
    "test_swap_blocks_batch_h2d_registered_partial": {
        "device": ["xpu:0"],
    },
    "test_gather_and_maybe_dequant_cache_mla": {
        "block_size": [8],
        "num_blocks": [8],
        "batch_size": [8],
        "max_seq_len": [4],
    },
}


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPE)
@torch.inference_mode()
def test_reshape_and_cache(
    num_tokens: int,
    num_heads: int,
    head_size: int,
    block_size: int,
    num_blocks: int,
    dtype: torch.dtype,
    device: str,
    seed: int,
    kv_cache_dtype: str,
) -> None:
    if kv_cache_dtype == "fp8" and head_size % 16:
        pytest.skip()

    # Note: torch.set_default_device("xpu:1") not works.
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)
    # Create a random slot mapping.
    num_slots = block_size * num_blocks
    slot_mapping_lst = random.sample(range(num_slots), num_tokens)
    slot_mapping = torch.tensor(slot_mapping_lst, dtype=torch.long)

    qkv = torch.randn(num_tokens, 3, num_heads, head_size, dtype=dtype)
    _, key, value = qkv.unbind(dim=1)

    # Create the KV caches.
    key_caches, value_caches = create_kv_caches_with_random(
        num_blocks,
        block_size,
        1,
        num_heads,
        head_size,
        kv_cache_dtype,
        dtype,
        seed=seed,
        device=device,
    )
    key_cache, value_cache = key_caches[0], value_caches[0]

    # Using default kv_scale
    k_scale = (key.amax() / 64.0).to(torch.float32)
    v_scale = (value.amax() / 64.0).to(torch.float32)

    def permute_and_compact(x):
        return x.contiguous()

    key_cache_compact = permute_and_compact(key_cache)
    value_cache_compact = permute_and_compact(value_cache)

    if kv_cache_dtype in ["fp8", "fp8_e4m3", "fp8_e5m2"]:
        cloned_key_cache = _convert_from_fp8(key_cache_compact, k_scale.item())
        cloned_value_cache = _convert_from_fp8(value_cache_compact,
                                               v_scale.item())
    else:
        cloned_key_cache = key_cache_compact.clone()
        cloned_value_cache = value_cache_compact.clone()

    # Call the reshape_and_cache kernel.
    opcheck(
        torch.ops._C_cache_ops.reshape_and_cache,
        (
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        ),
        cond=(head_size == HEAD_SIZES[0]),
    )
    reshape_and_cache(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )
    key_cache_compact = permute_and_compact(key_cache)
    value_cache_compact = permute_and_compact(value_cache)

    reshaped_key = key.reshape(num_tokens, *key_cache[0, :, :, 0, :].shape)
    block_indices = torch.div(slot_mapping, block_size, rounding_mode="floor")
    block_indices_lst = block_indices.cpu().tolist()
    block_offsets = slot_mapping % block_size
    block_offsets_lst = block_offsets.cpu().tolist()
    for i in range(num_tokens):
        block_idx = block_indices_lst[i]
        block_offset = block_offsets_lst[i]
        cloned_key_cache[block_idx, :, :, block_offset, :] = reshaped_key[i]
        cloned_value_cache[block_idx, :, :, block_offset] = value[i]

    if kv_cache_dtype in ["fp8", "fp8_e4m3", "fp8_e5m2"]:
        result_key_cache = _convert_from_fp8(key_cache_compact, k_scale.item())
        result_value_cache = _convert_from_fp8(value_cache_compact,
                                               v_scale.item())
        torch.testing.assert_close(result_key_cache,
                                   cloned_key_cache,
                                   atol=0.1,
                                   rtol=0.1)
        torch.testing.assert_close(result_value_cache,
                                   cloned_value_cache,
                                   atol=0.1,
                                   rtol=0.1)
    else:
        torch.testing.assert_close(key_cache_compact, cloned_key_cache)
        torch.testing.assert_close(value_cache_compact, cloned_value_cache)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("num_layers", NUM_LAYERS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPE_ALL)
@torch.inference_mode()
def test_reshape_and_cache_flash(
    num_tokens: int,
    num_heads: int,
    num_layers: int,
    head_size: int,
    block_size: int,
    num_blocks: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
    kv_cache_dtype: str,
) -> None:
    # Note: torch.set_default_device("xpu:1") not works.
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)

    # Create a random slot mapping.
    num_slots = block_size * num_blocks
    slot_mapping_lst = random.sample(range(num_slots), num_tokens)
    slot_mapping = torch.tensor(slot_mapping_lst,
                                dtype=torch.long,
                                device=device)
    qkv = torch.randn(num_tokens,
                      3,
                      num_heads,
                      head_size,
                      dtype=dtype,
                      device=device)
    _, key, value = qkv.unbind(dim=1)

    # Create the KV caches.
    key_caches, value_caches = create_kv_caches_with_random_flash(
        num_blocks,
        block_size,
        1,  # num_layers
        num_heads,
        head_size,
        kv_cache_dtype,
        dtype,
        seed=seed,
        device=device,
    )
    key_cache, value_cache = key_caches[0], value_caches[0]

    k_scale = (key.amax() / 64.0).to(torch.float32)
    v_scale = (value.amax() / 64.0).to(torch.float32)

    def permute_and_compact(x):
        return x.contiguous()

    key_cache_compact = permute_and_compact(key_cache)
    value_cache_compact = permute_and_compact(value_cache)

    # Clone the KV caches.
    if kv_cache_dtype in ["fp8", "fp8_e4m3", "fp8_e5m2"]:
        cloned_key_cache = _convert_from_fp8(key_cache_compact, k_scale.item())
        cloned_value_cache = _convert_from_fp8(value_cache_compact,
                                               v_scale.item())
    else:
        cloned_key_cache = key_cache_compact.clone()
        cloned_value_cache = value_cache_compact.clone()

    # Call the reshape_and_cache kernel.
    opcheck(
        torch.ops._C_cache_ops.reshape_and_cache_flash,
        (
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            v_scale,
        ),
    )
    reshape_and_cache_flash(
        key,
        value,
        key_cache,
        value_cache,
        slot_mapping,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )
    key_cache_compact = permute_and_compact(key_cache)
    value_cache_compact = permute_and_compact(value_cache)

    # Run the reference implementation.
    block_indicies = torch.div(slot_mapping, block_size, rounding_mode="floor")
    block_indicies_lst = block_indicies.cpu().tolist()
    block_offsets = slot_mapping % block_size
    block_offsets_lst = block_offsets.cpu().tolist()
    for i in range(num_tokens):
        block_idx = block_indicies_lst[i]
        block_offset = block_offsets_lst[i]
        cloned_key_cache[block_idx, block_offset, :, :] = key[i]
        cloned_value_cache[block_idx, block_offset, :, :] = value[i]
    if kv_cache_dtype in ["fp8", "fp8_e4m3", "fp8_e5m2"]:
        result_key_cache = _convert_from_fp8(key_cache_compact, k_scale.item())
        result_value_cache = _convert_from_fp8(value_cache_compact,
                                               v_scale.item())
        torch.testing.assert_close(result_key_cache,
                                   cloned_key_cache,
                                   atol=0.1,
                                   rtol=0.1)
        torch.testing.assert_close(result_value_cache,
                                   cloned_value_cache,
                                   atol=0.1,
                                   rtol=0.1)
    else:
        torch.testing.assert_close(key_cache_compact, cloned_key_cache)
        torch.testing.assert_close(value_cache_compact, cloned_value_cache)


@pytest.mark.parametrize("dtype,kv_cache_dtype", [
    (torch.half, "float16"),
    (torch.bfloat16, "bfloat16"),
])
@torch.inference_mode()
def test_reshape_and_cache_flash_unquantized_dtype_name(
        dtype: torch.dtype, kv_cache_dtype: str) -> None:
    """vLLM passes `--kv-cache-dtype bfloat16` (or float16) to the op as is;
    it is the same unquantized write as "auto", as on CUDA."""
    torch.set_default_device("xpu")
    num_tokens, num_heads, head_size, block_size, num_blocks = 42, 8, 128, 16, 8
    key, value = torch.randn(2, num_tokens, num_heads, head_size, dtype=dtype)
    slot_mapping = torch.randperm(block_size * num_blocks)[:num_tokens]
    scale = torch.ones((), dtype=torch.float32)
    key_cache = torch.zeros(num_blocks,
                            block_size,
                            num_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.zeros_like(key_cache)
    reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping,
                            kv_cache_dtype, scale, scale)
    assert torch.equal(key_cache.view(-1, num_heads, head_size)[slot_mapping],
                       key)
    assert torch.equal(
        value_cache.view(-1, num_heads, head_size)[slot_mapping], value)


@pytest.mark.parametrize("layout",
                         ["lb2hnc", "2lbhnc", "lbhnc", "lbhn2c", "nhd_packed"])
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPE_ALL)
@torch.inference_mode()
def test_reshape_and_cache_flash_strided_layouts(
    layout: str,
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
    device: str,
    kv_cache_dtype: str,
) -> None:
    """Strided head-major and packed K/V views get the same bytes as NHD."""
    torch.set_default_device("xpu")
    torch.xpu.set_device(device)
    seed_everything(0)

    num_tokens, num_heads, num_blocks = 37, 4, 16
    slot_mapping = torch.tensor(random.sample(range(block_size * num_blocks),
                                              num_tokens),
                                dtype=torch.long)
    _, key, value = torch.randn(num_tokens,
                                3,
                                num_heads,
                                head_size,
                                dtype=dtype).unbind(dim=1)
    k_scale = (key.abs().amax() / 64.0).to(torch.float32)
    v_scale = (value.abs().amax() / 64.0).to(torch.float32)

    def _alloc(shape):
        if kv_cache_dtype == "fp8":
            return torch.randint(0, 120, shape, dtype=torch.uint8)
        return torch.randn(shape, dtype=dtype)

    if layout == "lb2hnc":
        kv_storage = _alloc((num_blocks, 2, num_heads, block_size, head_size))
        key_cache = kv_storage[:, 0].permute(0, 2, 1, 3)
        value_cache = kv_storage[:, 1].permute(0, 2, 1, 3)
    elif layout == "2lbhnc":
        kv_storage = _alloc((2, num_blocks, num_heads, block_size, head_size))
        key_cache = kv_storage[0].permute(0, 2, 1, 3)
        value_cache = kv_storage[1].permute(0, 2, 1, 3)
    elif layout == "lbhnc":
        key_cache = _alloc(
            (num_blocks, num_heads, block_size, head_size)).permute(0, 2, 1, 3)
        value_cache = _alloc(
            (num_blocks, num_heads, block_size, head_size)).permute(0, 2, 1, 3)
    elif layout == "lbhn2c":
        kv_storage = _alloc((num_blocks, num_heads, block_size, 2, head_size))
        key_cache = kv_storage[:, :, :, 0, :].permute(0, 2, 1, 3)
        value_cache = kv_storage[:, :, :, 1, :].permute(0, 2, 1, 3)
    else:
        kv_storage = _alloc((num_blocks, block_size, 2, num_heads, head_size))
        key_cache = kv_storage[:, :, 0]
        value_cache = kv_storage[:, :, 1]

    # Reference: the same write into contiguous NHD copies of the caches.
    ref_key_cache = key_cache.contiguous()
    ref_value_cache = value_cache.contiguous()
    for kc, vc in ((ref_key_cache, ref_value_cache), (key_cache, value_cache)):
        reshape_and_cache_flash(key, value, kc, vc, slot_mapping,
                                kv_cache_dtype, k_scale, v_scale)

    assert torch.equal(key_cache.contiguous(), ref_key_cache)
    assert torch.equal(value_cache.contiguous(), ref_value_cache)


def _create_mla_cache(
    num_blocks: int,
    block_size: int,
    entry_size: int,
    dtype: torch.dtype,
    kv_cache_dtype: str,
    device: str,
) -> torch.Tensor:
    cache_dtype = torch.uint8 if kv_cache_dtype == "fp8" else dtype
    return torch.zeros(num_blocks,
                       block_size,
                       entry_size,
                       dtype=cache_dtype,
                       device=device)


def _fill_mla_cache(cache: torch.Tensor, kv_cache_dtype: str):
    rand_dtype = torch.float16 if kv_cache_dtype == "fp8" else cache.dtype

    vals = torch.randn(*cache.shape, device=cache.device, dtype=rand_dtype)
    if kv_cache_dtype == "fp8":
        temp = torch.zeros_like(cache)
        ops.convert_fp8(temp, vals, 1.0, kv_dtype=kv_cache_dtype)
        vals = temp
    cache.copy_(vals)


@pytest.mark.parametrize("kv_lora_rank", KV_LORA_RANKS)
@pytest.mark.parametrize("qk_rope_head_dim", QK_ROPE_HEAD_DIMS)
@pytest.mark.parametrize("num_tokens", NUM_TOKENS_MLA)
@pytest.mark.parametrize("block_size", BLOCK_SIZES_MLA)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS_MLA)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPE_ALL)
@pytest.mark.parametrize("skip_scale", [False, True])
@torch.inference_mode()
def test_concat_and_cache_mla(
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    num_tokens: int,
    block_size: int,
    num_blocks: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
    kv_cache_dtype: str,
    skip_scale: bool,
) -> None:
    seed_everything(seed)
    torch.set_default_device(device)

    total_slots = num_blocks * block_size
    slot_mapping_lst = random.sample(range(total_slots), num_tokens)
    slot_mapping = torch.tensor(slot_mapping_lst,
                                dtype=torch.long,
                                device=device)

    kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=dtype, device=device)
    k_pe = torch.randn(num_tokens,
                       qk_rope_head_dim,
                       dtype=dtype,
                       device=device)
    entry_size = kv_lora_rank + qk_rope_head_dim

    scale = torch.tensor(0.1, dtype=torch.float32, device=device)
    # skip_scale means a cast-only conversion, i.e. unit scale.
    ref_scale = 1.0 if skip_scale else scale.item()
    kv_cache = _create_mla_cache(num_blocks, block_size, entry_size, dtype,
                                 kv_cache_dtype, device)
    ref_temp = torch.zeros(*kv_cache.shape, dtype=dtype, device=device)

    for i in range(num_tokens):
        slot = slot_mapping[i].item()
        block_idx = slot // block_size
        block_offset = slot % block_size
        ref_temp[block_idx, block_offset, :kv_lora_rank] = kv_c[i]
        ref_temp[block_idx, block_offset, kv_lora_rank:] = k_pe[i]

    if kv_cache_dtype == "fp8":
        ref_kv_cache = torch.empty_like(ref_temp, dtype=kv_cache.dtype)
        ops.convert_fp8(ref_kv_cache,
                        ref_temp,
                        ref_scale,
                        kv_dtype=kv_cache_dtype)
    else:
        ref_kv_cache = ref_temp

    opcheck(
        torch.ops._C_cache_ops.concat_and_cache_mla,
        (kv_c, k_pe, kv_cache, slot_mapping, kv_cache_dtype, scale,
         skip_scale),
        # test_utils=DEFAULT_OPCHECK_TEST_UTILS,
    )

    ops.concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping,
                             kv_cache_dtype, scale, skip_scale)

    if kv_cache_dtype == "fp8":
        result_temp = torch.empty_like(kv_cache, dtype=torch.float16)
        ops.convert_fp8(result_temp,
                        kv_cache.contiguous(),
                        ref_scale,
                        kv_dtype=kv_cache_dtype)
        expected_temp = torch.empty_like(ref_kv_cache, dtype=torch.float16)
        ops.convert_fp8(expected_temp,
                        ref_kv_cache,
                        ref_scale,
                        kv_dtype=kv_cache_dtype)
        torch.testing.assert_close(result_temp,
                                   expected_temp,
                                   atol=0.001,
                                   rtol=0.1)
    else:
        torch.testing.assert_close(kv_cache, ref_kv_cache)

def _reference_dequantize_and_gather_k_cache(
    k_cache: torch.Tensor,
    seq_lens: torch.Tensor,
    gather_lens: Optional[torch.Tensor],
    block_table: torch.Tensor,
    out_tokens: int,
    offset: int,
    head_dim: int,
    fp8_dim: int,
    quant_block: int,
    scale_dim: int,
    fill: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    bf16_dim = head_dim - fp8_dim
    num_quant_blocks = fp8_dim // quant_block
    token_data_bytes = fp8_dim + bf16_dim * 2

    batch_size = seq_lens.numel()
    if fill is None:
        expected = torch.zeros((batch_size, out_tokens, head_dim),
                               dtype=torch.bfloat16)
    else:
        expected = fill.cpu().clone()
    k_cache_cpu = k_cache.cpu()
    seq_lens_list = seq_lens.cpu().tolist()
    gather_lens_list = (None if gather_lens is None else
                        gather_lens.cpu().tolist())
    block_table_cpu = block_table.cpu()

    block_size = k_cache.size(1) // (token_data_bytes + scale_dim)
    token_region_bytes = block_size * token_data_bytes

    for batch_idx, seq_len in enumerate(seq_lens_list):
        gather_len = seq_len if gather_lens_list is None else gather_lens_list[
            batch_idx]
        start_pos = seq_len - gather_len
        for out_idx in range(gather_len):
            pos = start_pos + out_idx
            block_in_seq = pos // block_size
            pos_in_block = pos % block_size
            physical_block_idx = int(block_table_cpu[batch_idx, block_in_seq])

            if bf16_dim == 0:
                token_record = k_cache_cpu[physical_block_idx].view(
                    block_size, -1)[pos_in_block]
                token_bytes = token_record[:token_data_bytes]
                scale_bytes = token_record[token_data_bytes:]
            else:
                row_base = physical_block_idx * k_cache.size(1)
                token_base = row_base + pos_in_block * token_data_bytes
                scale_base = (row_base + token_region_bytes +
                              pos_in_block * scale_dim)
                token_bytes = k_cache_cpu.view(-1)[token_base:token_base +
                                                   token_data_bytes]
                scale_bytes = k_cache_cpu.view(-1)[scale_base:scale_base +
                                                   scale_dim]
            fp8_vals = token_bytes[:fp8_dim].view(torch.float8_e4m3fn).to(
                torch.float32)
            tail_vals = token_bytes[fp8_dim:].view(torch.uint16).view(
                torch.bfloat16)

            scale_exponents = (
                scale_bytes[:num_quant_blocks].to(torch.int32) - 127)
            scales = torch.pow(2.0, scale_exponents.to(torch.float32))

            out_row = expected[batch_idx, offset + out_idx]
            for qblock_idx in range(num_quant_blocks):
                start = qblock_idx * quant_block
                end = start + quant_block
                out_row[start:end] = (
                    fp8_vals[start:end] * scales[qblock_idx]).to(torch.bfloat16)
            out_row[fp8_dim:] = tail_vals

    return expected


def _assert_bitexact(out: torch.Tensor, expected: torch.Tensor) -> None:
    """Compare bf16 tensors bit for bit, treating any NaN as equal to NaN."""
    out = out.cpu()
    expected = expected.cpu()
    out_nan, exp_nan = torch.isnan(out), torch.isnan(expected)
    assert torch.equal(out_nan, exp_nan), (
        f"NaN mismatch at {int((out_nan != exp_nan).sum())} elements")
    keep = ~out_nan
    out_bits = out.view(torch.int16)[keep]
    exp_bits = expected.view(torch.int16)[keep]
    bad = out_bits != exp_bits
    if bad.any():
        idx = int(bad.nonzero()[0])
        raise AssertionError(
            f"{int(bad.sum())} bf16 elements differ; first: got "
            f"{out[keep][idx].item()} expected {expected[keep][idx].item()}")


def _make_k_cache(num_blocks: int, block_size: int, fp8_bytes: torch.Tensor,
                  tail_bits: torch.Tensor, scale_bytes: torch.Tensor,
                  scale_dim: int, device: str) -> torch.Tensor:
    """Pack [blocks, tokens, *] fp8/tail/scale bytes into the paged record."""
    pad = scale_dim - scale_bytes.size(-1)
    scale_storage = torch.cat([
        scale_bytes,
        torch.zeros((num_blocks, block_size, pad),
                    dtype=torch.uint8,
                    device=device)
    ],
                              dim=-1)
    token_storage = torch.cat([fp8_bytes, tail_bits.view(torch.uint8)],
                              dim=-1)
    if tail_bits.size(-1) == 0:
        return torch.cat([token_storage, scale_storage], dim=-1).reshape(
            num_blocks, -1)
    token_data_bytes = token_storage.size(-1)
    k_cache = torch.empty(
        (num_blocks, block_size * (token_data_bytes + scale_dim)),
        dtype=torch.uint8,
        device=device)
    k_cache[:, :block_size * token_data_bytes] = token_storage.reshape(
        num_blocks, -1)
    k_cache[:, block_size * token_data_bytes:] = scale_storage.reshape(
        num_blocks, -1)
    return k_cache

# (fp8_dim, quant_block, scale_dim): V4 584B record and V4.1 528B MXFP8 record.
DEQUANT_GATHER_RECORDS = [(448, 64, 8), (512, 32, 16)]


@pytest.mark.parametrize("block_size", [16, 128])
@pytest.mark.parametrize("max_seq_len", [1, 192])
@pytest.mark.parametrize("batch_size", [4])
@pytest.mark.parametrize("offset", [0, 11])
@pytest.mark.parametrize("use_explicit_gather_lens", [False, True])
@pytest.mark.parametrize("head_dim", [512])
@pytest.mark.parametrize("record", DEQUANT_GATHER_RECORDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_dequantize_and_gather_k_cache(block_size, max_seq_len, batch_size,
                                       offset, use_explicit_gather_lens,
                                       head_dim, record, device):
    fp8_dim, quant_block, scale_dim = record
    bf16_dim = head_dim - fp8_dim
    num_quant_blocks = fp8_dim // quant_block
    token_data_bytes = fp8_dim + bf16_dim * 2
    bytes_per_token = token_data_bytes + scale_dim

    max_blocks_per_seq = (max_seq_len + block_size - 1) // block_size
    num_blocks = max(64, batch_size * max_blocks_per_seq * 2)

    fp8_vals = torch.randn((num_blocks, block_size, fp8_dim),
                           dtype=torch.float32,
                           device=device).to(torch.float8_e4m3fn)
    tail_vals = torch.randn((num_blocks, block_size, bf16_dim),
                            dtype=torch.bfloat16,
                            device=device)
    # A UE8M0 scale byte is a biased exponent: scale = 2^(byte - 127).
    # The producer computes exponent = ceil(log2(max(amax, 1e-4) / 448)), so
    # the amax floor pins the smallest realistic exponent at -22. Sample
    # 2^-22 .. 2^8, which spans the production range without overflowing the
    # bfloat16 output (448 * 2^8 is far below the bfloat16 maximum).
    scale_exponents = torch.randint(-22,
                                    9,
                                    (num_blocks, block_size, num_quant_blocks),
                                    dtype=torch.int32,
                                    device=device)
    scale_bytes = (scale_exponents + 127).to(torch.uint8)
    k_cache = _make_k_cache(num_blocks, block_size, fp8_vals.view(torch.uint8),
                            tail_vals, scale_bytes, scale_dim, device)

    seq_lens = torch.randint(1,
                             max_seq_len + 1, (batch_size, ),
                             dtype=torch.int32,
                             device=device)

    gather_lens = None
    if use_explicit_gather_lens:
        gather_lens_cpu = [random.randint(1, int(seq_len))
                           for seq_len in seq_lens.cpu().tolist()]
        gather_lens = torch.tensor(gather_lens_cpu,
                                   dtype=torch.int32,
                                   device=device)

    block_table = torch.empty((batch_size, max_blocks_per_seq),
                              dtype=torch.int32,
                              device=device)
    for batch_idx in range(batch_size):
        block_table[batch_idx] = torch.randperm(num_blocks,
                                                device=device,
                                                dtype=torch.int32)[
                                                    :max_blocks_per_seq]

    max_gather_len = int((gather_lens if gather_lens is not None else seq_lens)
                         .max()
                         .item())
    # Extra trailing rows, like vLLM's workspace; they must stay untouched.
    out = torch.full((batch_size, offset + max_gather_len + 5, head_dim),
                     -7.0,
                     dtype=torch.bfloat16,
                     device=device)

    expected = _reference_dequantize_and_gather_k_cache(
        k_cache,
        seq_lens,
        gather_lens,
        block_table,
        out.size(1),
        offset,
        head_dim,
        fp8_dim,
        quant_block,
        scale_dim,
        fill=out,
    )

    opcheck(
        torch.ops._C_cache_ops.dequantize_and_gather_k_cache,
        (out.clone(), k_cache, seq_lens, gather_lens, block_table, block_size,
         offset, bytes_per_token),
    )

    ops.dequantize_and_gather_k_cache(out, k_cache, seq_lens, gather_lens,
                                      block_table, block_size, offset,
                                      bytes_per_token)
    _assert_bitexact(out, expected)

    # Omitting bytes_per_token must auto-detect the record layout from
    # k_cache.size(1) / block_size for both V4 and V4.1.
    out_auto = torch.full_like(out, -7.0)
    ops.dequantize_and_gather_k_cache(out_auto, k_cache, seq_lens, gather_lens,
                                      block_table, block_size, offset)
    _assert_bitexact(out_auto, expected)


@pytest.mark.parametrize("block_size", [128])
@pytest.mark.parametrize("record", DEQUANT_GATHER_RECORDS)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_dequantize_and_gather_k_cache_edge_values(block_size, record,
                                                   device):
    """Every fp8 code (incl. NaN, +-0, subnormals), scales 2^-110..2^110 and
    2^-127 (byte 0), and arbitrary bf16 tail bits (incl. inf/NaN/subnormals)
    must match exactly."""
    head_dim = 512
    fp8_dim, quant_block, scale_dim = record
    bf16_dim = head_dim - fp8_dim
    num_quant_blocks = fp8_dim // quant_block
    bytes_per_token = fp8_dim + bf16_dim * 2 + scale_dim
    num_blocks = 32
    gen = torch.Generator().manual_seed(1234)

    # Each block cycles through all 256 fp8 codes in a shuffled order.
    codes = torch.arange(num_blocks * block_size * fp8_dim) % 256
    codes = codes[torch.randperm(codes.numel(), generator=gen)]
    fp8_bytes = codes.to(torch.uint8).view(num_blocks, block_size,
                                           fp8_dim).to(device)
    # fp8 subnormal (2^-9) * 2^-110 stays a normal fp32/bf16, and
    # 448 * 2^110 stays below the bf16 max, so the product is exact.
    scale_bytes = (torch.randint(-110, 111,
                                 (num_blocks, block_size, num_quant_blocks),
                                 generator=gen) + 127)
    # Byte 0 is 2^-127, not zero; the products are bf16 normals or subnormals.
    scale_bytes[..., 0] = 0
    scale_bytes = scale_bytes.to(torch.uint8).to(device)
    tail_bits = torch.randint(-32768, 32768, (num_blocks, block_size, bf16_dim),
                              generator=gen,
                              dtype=torch.int32).to(torch.int16).to(device)
    k_cache = _make_k_cache(num_blocks, block_size, fp8_bytes, tail_bits,
                            scale_bytes, scale_dim, device)

    batch_size = 3
    max_blocks_per_seq = num_blocks // batch_size
    seq_lens = torch.tensor(
        [max_blocks_per_seq * block_size, 1, block_size + 3],
        dtype=torch.int32,
        device=device)
    block_table = torch.randperm(num_blocks, generator=gen, dtype=torch.int32)[
        :batch_size * max_blocks_per_seq].view(batch_size, -1).to(device)
    out = torch.full((batch_size, int(seq_lens.max()), head_dim),
                     -7.0,
                     dtype=torch.bfloat16,
                     device=device)
    expected = _reference_dequantize_and_gather_k_cache(
        k_cache, seq_lens, None, block_table, out.size(1), 0, head_dim,
        fp8_dim, quant_block, scale_dim, fill=out)

    ops.dequantize_and_gather_k_cache(out, k_cache, seq_lens, None,
                                      block_table, block_size, 0,
                                      bytes_per_token)
    _assert_bitexact(out, expected)


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_dequantize_and_gather_k_cache_rejects_bad_record(device):
    block_size, num_blocks = 64, 4
    seq_lens = torch.tensor([block_size], dtype=torch.int32, device=device)
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    out = torch.empty((1, block_size, 512), dtype=torch.bfloat16, device=device)
    op = torch.ops._C_cache_ops.dequantize_and_gather_k_cache

    k_cache = torch.zeros((num_blocks, block_size * 584),
                          dtype=torch.uint8,
                          device=device)
    with pytest.raises(RuntimeError, match="bytes_per_token"):
        op(out, k_cache, seq_lens, None, block_table, block_size, 0, 600)

    # Omitting bytes_per_token now auto-detects the record from k_cache's
    # shape, so a V4.1-sized cache is accepted (as V4.1) instead of being
    # rejected for being "too small" for the old hardcoded V4 default.
    k_cache_v41 = torch.zeros((num_blocks, block_size * 528),
                              dtype=torch.uint8,
                              device=device)
    op(out, k_cache_v41, seq_lens, None, block_table, block_size, 0)

    # A record size matching neither V4 nor V4.1 must still be rejected.
    k_cache_bad = torch.zeros((num_blocks, block_size * 600),
                              dtype=torch.uint8,
                              device=device)
    with pytest.raises(RuntimeError, match="bytes_per_token"):
        op(out, k_cache_bad, seq_lens, None, block_table, block_size, 0)

    # block_bytes not evenly divisible by block_size cannot be auto-detected.
    k_cache_misaligned = torch.zeros((num_blocks, block_size * 584 + 1),
                                     dtype=torch.uint8,
                                     device=device)
    with pytest.raises(RuntimeError, match="auto-detect"):
        op(out, k_cache_misaligned, seq_lens, None, block_table, block_size, 0)


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_dequantize_and_gather_k_cache_out_capacity(device):
    # seq_len exceeds the output token capacity; the rounded-up launch must
    # not write past out.size(1).
    block_size = 16
    block_bytes = block_size * (576 + 8)
    k_cache = torch.zeros((4, block_bytes), dtype=torch.uint8, device=device)
    seq_lens = torch.tensor([2], dtype=torch.int32, device=device)
    block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    # The zero cache dequantizes to zeros; the rows after out keep a sentinel.
    buf = torch.full((1, 3, 512), 7.0, dtype=torch.bfloat16, device=device)
    out = buf[:, :1]

    ops.dequantize_and_gather_k_cache(out, k_cache, seq_lens, None,
                                      block_table, block_size, 0)
    assert torch.all(out == 0)
    assert torch.all(buf[:, 1:] == 7.0)

@torch.inference_mode()
def test_concat_and_cache_mla_large_cache() -> None:
    # A cache view past 2^31 elements (one 4+ GiB bf16 MLA layer); 32-bit
    # offsets wrapped there and the rows were written out of bounds.
    kv_lora_rank, pe_dim, block_size = 512, 64, 64
    entry_size = kv_lora_rank + pe_dim
    num_blocks = 2**31 // (block_size * entry_size) + 2
    cache_bytes = num_blocks * block_size * entry_size * 2
    if torch.xpu.mem_get_info()[0] < cache_bytes + 2**30:
        pytest.skip("needs a free device allocation above 4 GiB")
    seed_everything(0)
    kv_cache = torch.zeros(num_blocks, block_size, entry_size,
                           dtype=torch.bfloat16, device=KERNEL_DEVICE)
    total_slots = num_blocks * block_size
    # First block, the blocks around the 2^31-element boundary and the end.
    boundary_slot = 2**31 // entry_size
    slots = [0, 1, boundary_slot - 1, boundary_slot, boundary_slot + 1,
             total_slots - block_size, total_slots - 1]
    slot_mapping = torch.tensor(slots, dtype=torch.long, device=KERNEL_DEVICE)
    num_tokens = len(slots)
    kv_c = torch.randn(num_tokens, kv_lora_rank, dtype=torch.bfloat16,
                       device=KERNEL_DEVICE)
    k_pe = torch.randn(num_tokens, pe_dim, dtype=torch.bfloat16,
                       device=KERNEL_DEVICE)
    scale = torch.tensor(1.0, dtype=torch.float32, device=KERNEL_DEVICE)

    ops.concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping, "auto",
                             scale)

    rows = kv_cache.view(-1, entry_size)[slot_mapping]
    torch.testing.assert_close(rows, torch.cat([kv_c, k_pe], dim=-1),
                               atol=0, rtol=0)


@pytest.mark.parametrize("kv_lora_rank", [512])
@pytest.mark.parametrize("qk_rope_head_dim", [64])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("num_blocks", [1024])
@pytest.mark.parametrize("max_seq_len", [512])
@pytest.mark.parametrize("batch_size", [8])
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("kv_cache_dtype",
                         ["auto"])  # You can also test "fp8" if needed.
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_gather_cache_mla(kv_lora_rank, qk_rope_head_dim, block_size,
                          num_blocks, max_seq_len, batch_size, dtype,
                          kv_cache_dtype, device):
    entry_size = kv_lora_rank + qk_rope_head_dim
    src_cache = _create_mla_cache(num_blocks, block_size, entry_size, dtype,
                                  kv_cache_dtype, device)
    _fill_mla_cache(src_cache, kv_cache_dtype=kv_cache_dtype)

    seq_len_tensor = torch.randint(0,
                                   max_seq_len + 1, (batch_size, ),
                                   device=device)

    total_tokens = seq_len_tensor.sum()
    cu_seq_lens = torch.empty((batch_size + 1),
                              dtype=torch.int32,
                              device=device)
    cu_seq_lens[0] = 0
    cu_seq_lens[1:] = seq_len_tensor.cumsum(dim=0).to(dtype=torch.int32)

    tot_blocks_tensor = (seq_len_tensor + block_size - 1) // block_size
    block_table = torch.empty((batch_size, num_blocks),
                              dtype=torch.int32,
                              device=device)

    for b in range(batch_size):
        perm = torch.randperm(num_blocks, device=device)
        block_table[b, :] = perm

    dst = torch.zeros((total_tokens, entry_size),
                      dtype=src_cache.dtype,
                      device=device)

    expected_batches = []
    for b in range(batch_size):
        s = seq_len_tensor[b]
        if s == 0:
            continue
        tot = tot_blocks_tensor[b]
        blocks = block_table[b, :tot].tolist()

        gathered_rows = []
        for i in range(tot - 1):
            gathered_rows.append(src_cache[blocks[i]])
        remaining = s - (tot - 1) * block_size
        gathered_rows.append(src_cache[blocks[-1], :remaining, :])

        batch_expected = torch.cat(gathered_rows, dim=0)
        expected_batches.append(batch_expected)
    expected = torch.cat(expected_batches, dim=0)

    opcheck(
        torch.ops._C_cache_ops.gather_cache,
        (src_cache, dst, block_table, cu_seq_lens, batch_size, None),
        # test_utils=DEFAULT_OPCHECK_TEST_UTILS,
    )

    ops.gather_cache(src_cache, dst, block_table, cu_seq_lens, batch_size)
    torch.testing.assert_close(dst, expected)


@pytest.mark.parametrize("kv_lora_rank", [512])
@pytest.mark.parametrize("qk_rope_head_dim", [64])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("num_blocks", [1024])
@pytest.mark.parametrize("max_seq_len", [512])
@pytest.mark.parametrize("batch_size", [8])
@pytest.mark.parametrize("dtype", [torch.float32])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_gather_and_maybe_dequant_cache_mla(
    kv_lora_rank,
    qk_rope_head_dim,
    block_size,
    num_blocks,
    max_seq_len,
    batch_size,
    dtype,
    kv_cache_dtype,
    device,
):
    entry_size = kv_lora_rank + qk_rope_head_dim
    scale = torch.tensor(0.1, dtype=torch.float32, device=device)
    src_cache = _create_mla_cache(num_blocks, block_size, entry_size, dtype,
                                  kv_cache_dtype, device)
    _fill_mla_cache(src_cache, kv_cache_dtype=kv_cache_dtype)

    seq_len_tensor = torch.randint(max_seq_len,
                                   max_seq_len + 1, (batch_size, ),
                                   device=device)

    total_tokens = seq_len_tensor.sum()
    cu_seq_lens = torch.empty((batch_size + 1),
                              dtype=torch.int32,
                              device=device)
    cu_seq_lens[0] = 0
    cu_seq_lens[1:] = seq_len_tensor.cumsum(dim=0).to(dtype=torch.int32)
    token_to_seq = torch.arange(0,
                                batch_size,
                                dtype=torch.int32,
                                device=device)
    token_to_seq = torch.repeat_interleave(token_to_seq, seq_len_tensor)

    tot_blocks_tensor = (seq_len_tensor + block_size - 1) // block_size
    block_table = torch.empty((batch_size, num_blocks),
                              dtype=torch.int32,
                              device=device)

    for b in range(batch_size):
        perm = torch.randperm(num_blocks, device=device)
        block_table[b, :] = perm

    dst = torch.zeros((total_tokens, entry_size), dtype=dtype, device=device)

    expected_batches = []
    for b in range(batch_size):
        s = seq_len_tensor[b]
        if s == 0:
            continue
        tot = tot_blocks_tensor[b]
        blocks = block_table[b, :tot].tolist()

        gathered_rows = []
        for i in range(tot - 1):
            block_data = src_cache[blocks[i]]
            if kv_cache_dtype == "fp8":
                dequantized_block = torch.empty_like(block_data, dtype=dtype)
                ops.convert_fp8(dequantized_block, block_data, scale.item())
                gathered_rows.append(dequantized_block)
            else:
                gathered_rows.append(block_data)
        remaining = s - (tot - 1) * block_size
        last_block_data = src_cache[blocks[-1], :remaining, :]
        if kv_cache_dtype == "fp8":
            dequantized_last_block = torch.empty_like(last_block_data,
                                                      dtype=dtype)
            ops.convert_fp8(dequantized_last_block, last_block_data,
                            scale.item())
            gathered_rows.append(dequantized_last_block)
        else:
            gathered_rows.append(last_block_data)

        batch_expected = torch.cat(gathered_rows, dim=0)
        expected_batches.append(batch_expected)
    expected = torch.cat(expected_batches, dim=0)

    opcheck(
        torch.ops._C_cache_ops.gather_and_maybe_dequant_cache,
        (
            src_cache,
            dst,
            block_table,
            cu_seq_lens,
            token_to_seq,
            total_tokens,
            kv_cache_dtype,
            scale,
            None,
        ),
        test_utils=DEFAULT_OPCHECK_TEST_UTILS,
    )

    ops.gather_and_maybe_dequant_cache(
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        total_tokens,
        kv_cache_dtype,
        scale,
        None,
    )
    torch.testing.assert_close(dst, expected)


@pytest.mark.parametrize("direction", COPYING_DIRECTION)
@pytest.mark.parametrize("num_mappings", NUM_MAPPINGS)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPE)
@torch.inference_mode()
def test_swap_blocks(
    kv_cache_factory,
    direction: tuple[str, str],
    num_mappings: int,
    num_heads: int,
    head_size: int,
    block_size: int,
    num_blocks: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
    kv_cache_dtype: str,
) -> None:
    if kv_cache_dtype == "fp8" and "cpu" in direction:
        pytest.skip()
    if kv_cache_dtype == "fp8" and head_size % 16:
        pytest.skip()

    seed_everything(seed)

    src_device = device if direction[0] == "xpu" else "cpu"
    dst_device = device if direction[1] == "xpu" else "cpu"

    src_blocks = random.sample(range(num_blocks), num_mappings)
    # For the same device, mapping must not overlap
    if src_device == dst_device:
        remaining_blocks = list(set(range(num_blocks)) - set(src_blocks))
        dst_blocks = random.sample(remaining_blocks, num_mappings)
    else:
        dst_blocks = random.sample(range(num_blocks), num_mappings)

    block_mapping = list(zip(src_blocks, dst_blocks))
    block_mapping_tensor = torch.tensor(block_mapping,
                                        dtype=torch.int64,
                                        device="cpu").view(-1, 2)

    # Create the KV caches on the first device.
    src_key_caches, src_value_caches = kv_cache_factory(
        num_blocks,
        block_size,
        1,
        num_heads,
        head_size,
        kv_cache_dtype,
        dtype,
        seed,
        src_device,
    )

    # Create the KV caches on the second device.
    dst_key_caches, dst_value_caches = kv_cache_factory(
        num_blocks,
        block_size,
        1,
        num_heads,
        head_size,
        kv_cache_dtype,
        dtype,
        seed,
        dst_device,
    )

    src_key_caches_clone = src_key_caches[0].clone()
    src_value_caches_clone = src_value_caches[0].clone()

    # Call the swap_blocks kernel.
    do_opcheck = head_size == HEAD_SIZES[0]
    src_cache = src_key_caches[0]
    block_size_in_bytes = src_cache.element_size() * src_cache.stride(0)
    opcheck(
        torch.ops._C_cache_ops.swap_blocks,
        (
            src_key_caches[0],
            dst_key_caches[0],
            block_size_in_bytes,
            block_mapping_tensor,
        ),
        cond=do_opcheck,
    )
    opcheck(
        torch.ops._C_cache_ops.swap_blocks,
        (
            src_value_caches[0],
            dst_value_caches[0],
            block_size_in_bytes,
            block_mapping_tensor,
        ),
        cond=do_opcheck,
    )

    ops.swap_blocks(
        src_key_caches[0],
        dst_key_caches[0],
        block_size_in_bytes,
        block_mapping_tensor,
    )
    ops.swap_blocks(
        src_value_caches[0],
        dst_value_caches[0],
        block_size_in_bytes,
        block_mapping_tensor,
    )

    for src, dst in block_mapping:
        torch.testing.assert_close(src_key_caches_clone[src].cpu(),
                                   dst_key_caches[0][dst].cpu())
        torch.testing.assert_close(src_value_caches_clone[src].cpu(),
                                   dst_value_caches[0][dst].cpu())


# Test with pinned memory to verify async DMA path
@pytest.mark.parametrize("direction", [("cpu", "xpu"), ("xpu", "cpu")])
@pytest.mark.parametrize("num_mappings", NUM_MAPPINGS)
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPE)
@torch.inference_mode()
def test_swap_blocks_pinned(
    direction: tuple[str, str],
    num_mappings: int,
    num_heads: int,
    head_size: int,
    block_size: int,
    num_blocks: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
    kv_cache_dtype: str,
) -> None:
    """Test swap_blocks with pinned host memory to exercise async DMA path."""
    if kv_cache_dtype == "fp8":
        pytest.skip()

    seed_everything(seed)

    src_device = device if direction[0] == "xpu" else "cpu"
    dst_device = device if direction[1] == "xpu" else "cpu"

    src_blocks = random.sample(range(num_blocks), num_mappings)
    # For cross-device swaps, destination blocks can be any available block
    if src_device == dst_device:
        remaining_blocks = list(set(range(num_blocks)) - set(src_blocks))
        dst_blocks = random.sample(remaining_blocks, num_mappings)
    else:
        dst_blocks = random.sample(range(num_blocks), num_mappings)

    block_mapping = list(zip(src_blocks, dst_blocks))
    block_mapping_tensor = torch.tensor(block_mapping,
                                        dtype=torch.int64,
                                        device="cpu").view(-1, 2)

    # Create the KV caches with pinned memory when on CPU
    src_key_caches, src_value_caches = create_kv_caches_with_pinned(
        num_blocks,
        block_size,
        1,
        num_heads,
        head_size,
        kv_cache_dtype,
        dtype,
        seed,
        src_device,
    )
    if src_device == "cpu":
        assert src_key_caches[0].is_pinned()
        assert src_value_caches[0].is_pinned()

    # Create the KV caches on the second device.
    dst_key_caches, dst_value_caches = create_kv_caches_with_pinned(
        num_blocks,
        block_size,
        1,
        num_heads,
        head_size,
        kv_cache_dtype,
        dtype,
        seed,
        dst_device,
    )

    if dst_device == "cpu":
        assert dst_key_caches[0].is_pinned()
        assert dst_value_caches[0].is_pinned()

    src_key_caches_clone = src_key_caches[0].clone()
    src_value_caches_clone = src_value_caches[0].clone()

    # Call the swap_blocks kernel.
    src_cache = src_key_caches[0]
    block_size_in_bytes = src_cache.element_size() * src_cache.stride(0)

    ops.swap_blocks(
        src_key_caches[0],
        dst_key_caches[0],
        block_size_in_bytes,
        block_mapping_tensor,
    )
    ops.swap_blocks(
        src_value_caches[0],
        dst_value_caches[0],
        block_size_in_bytes,
        block_mapping_tensor,
    )

    # For the ("xpu", "cpu") direction, device→pinned-host copies are
    # asynchronous. Ensure all transfers have completed before reading the
    # destination CPU caches to avoid race conditions in the assertions.
    if src_device == "xpu" and dst_device == "cpu":
        torch.xpu.synchronize()

    for src, dst in block_mapping:
        torch.testing.assert_close(src_key_caches_clone[src].cpu(),
                                   dst_key_caches[0][dst].cpu())
        torch.testing.assert_close(src_value_caches_clone[src].cpu(),
                                   dst_value_caches[0][dst].cpu())


@pytest.mark.parametrize("kv_lora_rank", KV_LORA_RANKS)
@pytest.mark.parametrize("qk_rope_head_dim", QK_ROPE_HEAD_DIMS)
@pytest.mark.parametrize("block_size", BLOCK_SIZES_MLA)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS_MLA)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kv_cache_dtype", KV_CACHE_DTYPE)
@torch.inference_mode()
def test_swap_blocks_mla(
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    block_size: int,
    num_blocks: int,
    dtype: torch.dtype,
    seed: int,
    device: str,
    kv_cache_dtype: str,
) -> None:
    seed_everything(seed)
    torch.set_default_device(device)
    torch.xpu.set_device(device)

    entry_size = kv_lora_rank + qk_rope_head_dim

    src_cache = _create_mla_cache(num_blocks, block_size, entry_size, dtype,
                                  kv_cache_dtype, device)
    dst_cache = _create_mla_cache(num_blocks, block_size, entry_size, dtype,
                                  kv_cache_dtype, device)

    _fill_mla_cache(src_cache, kv_cache_dtype)
    _fill_mla_cache(dst_cache, kv_cache_dtype)

    src_cache_clone = src_cache.clone()

    num_mappings = min(2, num_blocks // 2)
    src_blocks = random.sample(range(num_blocks), num_mappings)
    remaining_blocks = list(set(range(num_blocks)) - set(src_blocks))
    dst_blocks = random.sample(remaining_blocks, num_mappings)
    block_mapping = list(zip(src_blocks, dst_blocks))
    block_mapping_tensor = torch.tensor(block_mapping,
                                        dtype=torch.int64,
                                        device="cpu").view(-1, 2)

    block_size_in_bytes = src_cache.element_size() * src_cache.stride(0)
    opcheck(
        torch.ops._C_cache_ops.swap_blocks,
        (src_cache, dst_cache, block_size_in_bytes, block_mapping_tensor),
        test_utils=DEFAULT_OPCHECK_TEST_UTILS,
    )

    ops.swap_blocks(src_cache, dst_cache, block_size_in_bytes,
                    block_mapping_tensor)

    for src, dst in block_mapping:
        torch.testing.assert_close(
            src_cache_clone[src].cpu(),
            dst_cache[dst].cpu(),
            msg=f"Block {src} from src should have been swapped to block "
            f"{dst} in dst_cache.",
        )


# ---------------------------------------------------------------------------
#  swap_blocks_batch tests
# ---------------------------------------------------------------------------


def _build_batch_args(
    src_cache: torch.Tensor,
    dst_cache: torch.Tensor,
    block_mapping: list[tuple[int, int]],
    block_size_in_bytes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (src_ptrs, dst_ptrs, sizes) tensors for swap_blocks_batch."""
    n = len(block_mapping)
    src_arr = np.empty(n, dtype=np.uint64)
    dst_arr = np.empty(n, dtype=np.uint64)
    sz_arr = np.full(n, block_size_in_bytes, dtype=np.uint64)

    src_base = src_cache.data_ptr()
    dst_base = dst_cache.data_ptr()
    stride = src_cache.stride(0) * src_cache.element_size()

    for i, (sb, db) in enumerate(block_mapping):
        src_arr[i] = src_base + sb * stride
        dst_arr[i] = dst_base + db * stride

    return (torch.from_numpy(src_arr), torch.from_numpy(dst_arr),
            torch.from_numpy(sz_arr))


@pytest.mark.parametrize("direction", COPYING_DIRECTION)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch(
    direction: tuple[str, str],
    device: str,
) -> None:
    """Test swap_blocks_batch for H2D, D2H and D2D directions."""
    num_mappings = 64
    num_heads = 8
    head_size = 64
    block_size = 8
    num_blocks = 256
    dtype = torch.bfloat16
    seed = 0

    seed_everything(seed)

    src_device = device if direction[0] == "xpu" else "cpu"
    dst_device = device if direction[1] == "xpu" else "cpu"
    if "xpu" in direction:
        torch.xpu.set_device(device)

    src_blocks = random.sample(range(num_blocks), num_mappings)
    if src_device == dst_device:
        remaining = list(set(range(num_blocks)) - set(src_blocks))
        dst_blocks = random.sample(remaining, num_mappings)
    else:
        dst_blocks = random.sample(range(num_blocks), num_mappings)
    block_mapping = list(zip(src_blocks, dst_blocks))

    src_key, src_val = create_kv_caches_with_random(num_blocks, block_size, 1,
                                                    num_heads, head_size,
                                                    "auto", dtype, seed,
                                                    src_device)
    dst_key, dst_val = create_kv_caches_with_random(num_blocks, block_size, 1,
                                                    num_heads, head_size,
                                                    "auto", dtype, seed,
                                                    dst_device)

    src_key_clone = src_key[0].clone()
    src_val_clone = src_val[0].clone()

    block_size_in_bytes = src_key[0].element_size() * src_key[0].stride(0)

    # Build batch args and call
    for src_cache, dst_cache in [(src_key[0], dst_key[0]),
                                 (src_val[0], dst_val[0])]:
        sp, dp, sz = _build_batch_args(src_cache, dst_cache, block_mapping,
                                       block_size_in_bytes)
        ops.swap_blocks_batch(sp, dp, sz)

    torch.xpu.synchronize()

    for sb, db in block_mapping:
        torch.testing.assert_close(src_key_clone[sb].cpu(),
                                   dst_key[0][db].cpu())
        torch.testing.assert_close(src_val_clone[sb].cpu(),
                                   dst_val[0][db].cpu())


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("direction", COPYING_DIRECTION)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_contiguous_runs(
    direction: tuple[str, str],
    device: str,
    pinned: bool,
) -> None:
    """Entries contiguous in src and dst are merged into one copy; the result
    must match per-block copies, and no unmapped dst block may be written.
    Pinned host memory covers the unstaged H2D (snapshot_src=False) and
    async D2H paths; pageable covers the staged H2D and sync D2H paths."""
    if pinned and "cpu" not in direction:
        pytest.skip("no host side to pin")
    num_blocks = 64
    block_elems = 8 * 8 * 64
    src_device = device if direction[0] == "xpu" else "cpu"
    dst_device = device if direction[1] == "xpu" else "cpu"
    if "xpu" in direction:
        torch.xpu.set_device(device)

    # Runs contiguous in both, only in dst, only in src, and single blocks,
    # with gaps between them.
    block_mapping = (
        [(0, 10), (1, 11), (2, 12), (3, 13)]  # both contiguous: one copy
        + [(20, 30), (22, 31), (24, 32)]  # dst contiguous only
        + [(40, 50), (41, 48), (42, 46)]  # src contiguous only
        + [(5, 0), (7, 2), (63, 63)]  # singletons
    )

    def make(dev):
        t = torch.randn(num_blocks, block_elems, dtype=torch.bfloat16)
        return t.pin_memory() if pinned and dev == "cpu" else t.to(dev)

    src, dst = make(src_device), make(dst_device)
    expected = dst.clone().cpu()
    for sb, db in block_mapping:
        expected[db] = src[sb].cpu()

    block_bytes = src.element_size() * src.stride(0)
    ops.swap_blocks_batch(
        *_build_batch_args(src, dst, block_mapping, block_bytes),
        snapshot_src=not pinned)
    torch.xpu.synchronize()

    torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_h2d_mutation_race(device: str) -> None:
    """Verify staging buffer protects against caller mutation for H2D batch."""
    num_mappings = 16
    num_heads = 8
    head_size = 8
    block_size = 16
    num_blocks = 32
    dtype = torch.bfloat16
    seed = 0

    seed_everything(seed)

    src_blocks = random.sample(range(num_blocks), num_mappings)
    dst_blocks = random.sample(range(num_blocks), num_mappings)
    block_mapping = list(zip(src_blocks, dst_blocks))

    # Source: pinned CPU memory
    src_key, src_val = create_kv_caches_with_pinned(num_blocks, block_size, 1,
                                                    num_heads, head_size,
                                                    "auto", dtype, seed, "cpu")
    assert src_key[0].is_pinned()

    # Destination: XPU
    dst_key, dst_val = create_kv_caches_with_random(num_blocks, block_size, 1,
                                                    num_heads, head_size,
                                                    "auto", dtype, seed)

    src_key_clone = src_key[0].clone()
    src_val_clone = src_val[0].clone()

    block_size_in_bytes = src_key[0].element_size() * src_key[0].stride(0)

    for src_cache, dst_cache in [(src_key[0], dst_key[0]),
                                 (src_val[0], dst_val[0])]:
        sp, dp, sz = _build_batch_args(src_cache, dst_cache, block_mapping,
                                       block_size_in_bytes)
        ops.swap_blocks_batch(sp, dp, sz)

    # Immediately mutate source — should not affect destination.
    src_key[0].fill_(0)
    src_val[0].fill_(0)

    torch.xpu.synchronize()

    for sb, db in block_mapping:
        torch.testing.assert_close(
            src_key_clone[sb].cpu(),
            dst_key[0][db].cpu(),
            msg=f"Key block {sb}→{db} corrupted by post-call mutation",
        )
        torch.testing.assert_close(
            src_val_clone[sb].cpu(),
            dst_val[0][db].cpu(),
            msg=f"Value block {sb}→{db} corrupted by post-call mutation",
        )


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_h2d_pinned_no_snapshot(device: str) -> None:
    """With snapshot_src=False, H2D from pinned memory reads the source in
    stream order: it must see a non-blocking D2H copy into the same pinned
    buffer that was queued just before it."""
    torch.xpu.set_device(device)

    n_blocks = 32
    block_elems = 1 << 12
    mm = 2048
    trials = 8
    poison, value = -7.0, 3.0

    src = torch.empty(n_blocks * block_elems,
                      device=device,
                      dtype=torch.float32)
    host = torch.full(src.shape, poison, dtype=src.dtype, pin_memory=True)
    assert host.is_pinned()
    dst = torch.empty_like(src)
    stride_bytes = block_elems * src.element_size()
    block_mapping = [(i, i) for i in range(n_blocks)]
    sp, dp, sz = _build_batch_args(host.view(n_blocks, block_elems),
                                   dst.view(n_blocks, block_elems),
                                   block_mapping, stride_bytes)

    a = torch.randn(mm, mm, device=device, dtype=torch.float32)
    b = torch.randn(mm, mm, device=device, dtype=torch.float32)

    for t in range(trials):
        host.fill_(poison)
        dst.fill_(poison)
        torch.xpu.synchronize(device)
        # Keep the stream busy so the D2H copy is still pending when
        # swap_blocks_batch is called.
        c = a
        for _ in range(6):
            c = torch.mm(c, b)
        src.fill_(value + t)
        host.copy_(src, non_blocking=True)
        ops.swap_blocks_batch(sp, dp, sz, snapshot_src=False)
        torch.xpu.synchronize(device)
        assert torch.all(dst == value + t), (
            f"trial {t}: H2D copy did not see the preceding D2H copy")


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_h2d_registered_no_snapshot(device: str) -> None:
    """Host memory registered with xpu_host_register is reported by SYCL as
    usm::alloc::unknown, not USM host. With snapshot_src=False it must still
    be copied directly, in stream order: the H2D copy must see a D2H copy
    into the same registered range that was queued just before it. The order
    comes from the in-order queue, not from timing.

    Negative control: with snapshot_src=True the source is snapshotted at
    call time, while the D2H copy still waits behind other work, so the
    poison arrives. That shows the test tells the two paths apart."""
    torch.xpu.set_device(device)

    n_blocks = 32
    block_elems = 1 << 12
    block_bytes = block_elems * 4
    total = n_blocks * block_bytes
    mm = 2048
    trials = 8
    poison, value = -7.0, 3.0

    src = torch.empty(n_blocks * block_elems,
                      device=device,
                      dtype=torch.float32)
    dst = torch.empty_like(src)
    a = torch.randn(mm, mm, device=device, dtype=torch.float32)
    b = torch.randn(mm, mm, device=device, dtype=torch.float32)
    mapping = [(i, i) for i in range(n_blocks)]

    seen = {False: [], True: []}
    with mmap.mmap(-1, total) as region:
        host = torch.frombuffer(memoryview(region), dtype=torch.float32)
        assert ops.xpu_host_register(host.data_ptr(), total)
        try:
            d2h = _build_batch_args(src.view(n_blocks, block_elems),
                                    host.view(n_blocks, block_elems),
                                    mapping, block_bytes)
            h2d = _build_batch_args(host.view(n_blocks, block_elems),
                                    dst.view(n_blocks, block_elems),
                                    mapping, block_bytes)
            for snapshot in (False, True):
                for t in range(trials):
                    host.fill_(poison)
                    dst.fill_(0.0)
                    torch.xpu.synchronize(device)
                    # Keep the stream busy so the D2H copy is still pending
                    # when swap_blocks_batch is called.
                    c = a
                    for _ in range(6):
                        c = torch.mm(c, b)
                    src.fill_(value + t)
                    ops.swap_blocks_batch(*d2h)
                    ops.swap_blocks_batch(*h2d, snapshot_src=snapshot)
                    torch.xpu.synchronize(device)
                    got = ("value" if torch.all(dst == value + t) else
                           "poison" if torch.all(dst == poison) else "mixed")
                    seen[snapshot].append(got)
        finally:
            assert ops.xpu_host_unregister(host.data_ptr())
            del host

    assert seen[False] == ["value"] * trials, (
        f"snapshot_src=False: {seen[False]}; the registered source was not "
        "read in stream order")
    assert "poison" in seen[True], (
        f"snapshot_src=True: {seen[True]}; the staged copy never ran ahead "
        "of the D2H copy, so this test cannot tell staged from direct")


# Source spans (offset, size) in bytes, given the range size R and a block
# size B, inside a 3R-byte mmap whose middle third [R, 2R) is registered.
# "direct": every span lies wholly inside the registered range. "staged": at
# least one span reaches outside it, so the whole batch must be staged.
_REG_PARTIAL_CASES = {
    # Whole range, and the first and last block: both edges inclusive.
    "whole": ("direct", lambda R, B: [(R, R)]),
    "edges": ("direct", lambda R, B: [(R, B), (2 * R - B, B)]),
    # Starts inside, ends one byte past the end of the range.
    "past_end": ("staged", lambda R, B: [(2 * R - B, B + 1)]),
    # Starts one byte before the range, ends inside.
    "before_start": ("staged", lambda R, B: [(R - 1, B)]),
    # Covers the range and one byte on each side.
    "superset": ("staged", lambda R, B: [(R - 1, R + 2)]),
    # One partly covered source stages the whole batch.
    "mixed_batch": ("staged",
                    lambda R, B: [(R, B), (R + B, B), (2 * R - B, B + 1)]),
    # Control: pageable, never registered.
    "unregistered": ("staged", lambda R, B: [(0, B)]),
}


@pytest.mark.parametrize("case", list(_REG_PARTIAL_CASES))
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_h2d_registered_partial(device: str,
                                                  case: str) -> None:
    """With snapshot_src=False, a source counts as registered only if all of
    it lies inside one xpu_host_register'd range. A source only partly
    covered must be staged (snapshot at call time), and so must the rest of
    its batch.

    Staged vs direct is read from the data, with the copy queued behind
    other work. "direct": a D2H copy into the same spans, queued just before
    the call, must be what arrives in every trial (stream order; a snapshot
    at call time would hold the old bytes). "staged": the CPU rewrites the
    source right after the call, which the staged path allows, and every
    trial must deliver the old bytes."""
    torch.xpu.set_device(device)

    block = 1 << 16
    n_blocks = 16
    reg = n_blocks * block  # R: page-aligned, multiple of the page size
    mm = 4096
    trials = 8
    old, new = 3, 7
    expect, spans_of = _REG_PARTIAL_CASES[case]

    a = torch.randn(mm, mm, device=device, dtype=torch.float32)
    b = torch.randn(mm, mm, device=device, dtype=torch.float32)

    with mmap.mmap(-1, 3 * reg) as region:
        host = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        base = host.data_ptr()
        assert ops.xpu_host_register(base + reg, reg)
        try:
            spans = spans_of(reg, block)
            total = sum(size for _, size in spans)
            dst = torch.empty(total, device=device, dtype=torch.uint8)
            src_ptrs, dst_ptrs, offset = [], [], 0
            for off, size in spans:
                src_ptrs.append(base + off)
                dst_ptrs.append(dst.data_ptr() + offset)
                offset += size
            sp = torch.tensor(np.array(src_ptrs, dtype=np.uint64))
            dp = torch.tensor(np.array(dst_ptrs, dtype=np.uint64))
            sz = torch.tensor(
                np.array([size for _, size in spans], dtype=np.uint64))
            # Producer for "direct": the device writes `new` into the spans.
            prod = torch.full((total, ), new, device=device, dtype=torch.uint8)
            prod_ptrs = [prod.data_ptr() + d - dst.data_ptr() for d in dst_ptrs]
            produce = (torch.tensor(np.array(prod_ptrs, dtype=np.uint64)), sp,
                       sz)

            seen_new = seen_old = 0
            for _ in range(trials):
                host.fill_(old)
                dst.fill_(0)
                torch.xpu.synchronize(device)
                c = a
                for _ in range(12):
                    c = torch.mm(c, b)
                if expect == "direct":
                    ops.swap_blocks_batch(*produce)
                    ops.swap_blocks_batch(sp, dp, sz, snapshot_src=False)
                else:
                    ops.swap_blocks_batch(sp, dp, sz, snapshot_src=False)
                    host.fill_(new)
                torch.xpu.synchronize(device)
                seen_new += bool(torch.all(dst == new))
                seen_old += bool(torch.all(dst == old))
        finally:
            assert ops.xpu_host_unregister(base + reg)
            del host

    if expect == "staged":
        assert seen_old == trials, (
            f"{case}: {trials - seen_old} of {trials} trials were not "
            "staged; a source outside the registered range was read in "
            "stream order")
    else:
        assert seen_new == trials, (
            f"{case}: {trials - seen_new} of {trials} trials missed the "
            "preceding D2H copy; a source wholly inside the registered range "
            "was not read in stream order")


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_adjacent_registrations(device: str) -> None:
    """Two adjacent, separately registered host ranges, with blocks
    contiguous on both the host and the device side across the boundary.
    Each block lies inside one registration, so the batch is copied
    directly, but entries must not be merged into one copy that crosses
    from one registration into the other.

    Covers registered D2H (the host must receive the device data) and
    direct H2D (the copy must see that D2H copy, queued just before it
    behind other work, in stream order)."""
    torch.xpu.set_device(device)

    block = 1 << 16
    n_blocks = 16
    reg = n_blocks * block  # R: page-aligned
    mm = 4096
    trials = 8
    old, new = 3, 7

    a = torch.randn(mm, mm, device=device, dtype=torch.float32)
    b = torch.randn(mm, mm, device=device, dtype=torch.float32)
    prod = torch.full((2 * reg, ), new, device=device, dtype=torch.uint8)
    dst = torch.empty(2 * reg, device=device, dtype=torch.uint8)
    mapping = [(i, i) for i in range(2 * n_blocks)]

    # Host layout: [0, R) pageable, [R, 2R) and [2R, 3R) registered
    # separately, [3R, 4R) pageable.
    with mmap.mmap(-1, 4 * reg) as region:
        host = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        base = host.data_ptr()
        assert ops.xpu_host_register(base + reg, reg)
        try:
            assert ops.xpu_host_register(base + 2 * reg, reg)
            try:
                span = host[reg:3 * reg].view(2 * n_blocks, block)
                d2h = _build_batch_args(prod.view(2 * n_blocks, block), span,
                                        mapping, block)
                h2d = _build_batch_args(span, dst.view(2 * n_blocks, block),
                                        mapping, block)
                del span  # a live view would keep the mmap from closing
                for t in range(trials):
                    host.fill_(old)
                    dst.fill_(0)
                    torch.xpu.synchronize(device)
                    c = a
                    for _ in range(12):
                        c = torch.mm(c, b)
                    ops.swap_blocks_batch(*d2h)
                    ops.swap_blocks_batch(*h2d, snapshot_src=False)
                    torch.xpu.synchronize(device)
                    assert torch.all(host[reg:3 * reg] == new), (
                        f"trial {t}: registered D2H across adjacent "
                        "registrations did not deliver the device data")
                    assert torch.all(host[:reg] == old) and torch.all(
                        host[3 * reg:] == old), (
                            f"trial {t}: D2H wrote outside its spans")
                    assert torch.all(dst == new), (
                        f"trial {t}: direct H2D across adjacent "
                        "registrations missed the preceding D2H copy")
            finally:
                assert ops.xpu_host_unregister(base + 2 * reg)
        finally:
            assert ops.xpu_host_unregister(base + reg)
            del host


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_d2h_mixed_registrations(device: str) -> None:
    """A D2H batch whose destinations span a pageable range and two adjacent,
    separately registered ranges, contiguous on both sides. Not every
    destination is registered, so the batch is copied synchronously, and the
    merged copies must still not cross a registration boundary."""
    torch.xpu.set_device(device)

    block = 1 << 16
    n_blocks = 16
    reg = n_blocks * block  # R: page-aligned
    old, new = 3, 7
    src = torch.full((3 * reg, ), new, device=device, dtype=torch.uint8)
    mapping = [(i, i) for i in range(3 * n_blocks)]

    # Host layout: [0, R) pageable, [R, 2R) and [2R, 3R) registered
    # separately, [3R, 4R) pageable and outside the batch.
    with mmap.mmap(-1, 4 * reg) as region:
        host = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        base = host.data_ptr()
        assert ops.xpu_host_register(base + reg, reg)
        try:
            assert ops.xpu_host_register(base + 2 * reg, reg)
            try:
                span = host[:3 * reg].view(3 * n_blocks, block)
                d2h = _build_batch_args(src.view(3 * n_blocks, block), span,
                                        mapping, block)
                del span  # a live view would keep the mmap from closing
                host.fill_(old)
                ops.swap_blocks_batch(*d2h)
                # Synchronous: the data is in place when the call returns.
                assert torch.all(host[:3 * reg] == new)
                assert torch.all(host[3 * reg:] == old)
            finally:
                assert ops.xpu_host_unregister(base + 2 * reg)
        finally:
            assert ops.xpu_host_unregister(base + reg)
            del host


@pytest.mark.skipif(torch.xpu.device_count() < 2,
                    reason="device-inference bug only manifests on a "
                    "non-zero XPU device (needs >= 2 devices)")
@torch.inference_mode()
def test_swap_blocks_batch_d2h_stream_ordering() -> None:
    """D2H swap_blocks_batch must run on the SOURCE device's stream, ordered
    behind a still-in-flight write to the source.

    Regression test for a device-inference bug: on Intel GPUs all XPU
    sub-devices share one Level-Zero/SYCL context, so probing the pointer
    *type* against each device's context reports ``usm::alloc::device`` for
    every device and a first-match loop always resolves device 0.  The
    resulting ``DeviceGuard(0)`` then submits the D2H copy on device 0's queue
    instead of the source device's, so the copy is unordered w.r.t. the
    compute stream that is still writing the source (the store-side
    ``stream.wait_stream(compute)`` fence in the offloading worker is silently
    defeated) and reads stale/partial data.

    This only reproduces on a non-zero device with an in-flight write: the
    plain ``test_swap_blocks_batch`` D2H case passes on the buggy kernel
    because it copies fully-settled data with no concurrent writer.
    """
    device = "xpu:1"
    torch.xpu.set_device(device)

    n_blocks = 32
    block_elems = 1 << 12  # 4096 floats/block
    mm = 2048  # matmul dim -> slow, long in-flight write window
    trials = 32
    poison, value = -7.0, 3.0

    src = torch.empty(n_blocks * block_elems, device=device,
                      dtype=torch.float32)
    dst = torch.empty(n_blocks * block_elems, device="cpu",
                      dtype=torch.float32, pin_memory=True)
    stride_bytes = block_elems * src.element_size()

    sp = np.empty(n_blocks, dtype=np.uint64)
    dp = np.empty(n_blocks, dtype=np.uint64)
    sz = np.full(n_blocks, stride_bytes, dtype=np.uint64)
    for i in range(n_blocks):
        sp[i] = src.data_ptr() + i * stride_bytes
        dp[i] = dst.data_ptr() + i * stride_bytes
    sp = torch.from_numpy(sp)
    dp = torch.from_numpy(dp)
    sz = torch.from_numpy(sz)

    a = torch.randn(mm, mm, device=device, dtype=torch.float32)
    b = torch.randn(mm, mm, device=device, dtype=torch.float32)

    stream = torch.xpu.current_stream(device)
    for t in range(trials):
        with torch.xpu.stream(stream):
            src.fill_(poison)
            # Slow producer keeps `src` in-flight while the copy is enqueued.
            c = a
            for _ in range(6):
                c = torch.mm(c, b)
            src.fill_(value)
            # Same-stream program order: an in-order queue must run the copy
            # AFTER the fill above.  If the copy is diverted to another
            # device's queue it races the fill and observes `poison`.
            ops.swap_blocks_batch(sp, dp, sz)
        torch.xpu.synchronize(device)
        assert torch.all(dst == value), (
            f"trial {t}: D2H copy read stale data -> copy ran on the wrong "
            f"device's queue (device inference resolved the wrong XPU)")


# ---------------------------------------------------------------------------
#  memcpy_batch_async tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", COPYING_DIRECTION)
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_memcpy_batch_async(
    direction: tuple[str, str],
    device: str,
) -> None:
    """memcpy_batch_async is a thin wrapper around the same kernel used by
    swap_blocks_batch; exercise H2D, D2H and D2D directions and check it
    reports success."""
    num_mappings = 64
    num_heads = 8
    head_size = 64
    block_size = 8
    num_blocks = 256
    dtype = torch.bfloat16
    seed = 0

    seed_everything(seed)

    src_device = device if direction[0] == "xpu" else "cpu"
    dst_device = device if direction[1] == "xpu" else "cpu"
    if "xpu" in direction:
        torch.xpu.set_device(device)

    src_blocks = random.sample(range(num_blocks), num_mappings)
    if src_device == dst_device:
        remaining = list(set(range(num_blocks)) - set(src_blocks))
        dst_blocks = random.sample(remaining, num_mappings)
    else:
        dst_blocks = random.sample(range(num_blocks), num_mappings)
    block_mapping = list(zip(src_blocks, dst_blocks))

    src_key, src_val = create_kv_caches_with_random(num_blocks, block_size, 1,
                                                    num_heads, head_size,
                                                    "auto", dtype, seed,
                                                    src_device)
    dst_key, dst_val = create_kv_caches_with_random(num_blocks, block_size, 1,
                                                    num_heads, head_size,
                                                    "auto", dtype, seed,
                                                    dst_device)

    src_key_clone = src_key[0].clone()
    src_val_clone = src_val[0].clone()

    block_size_in_bytes = src_key[0].element_size() * src_key[0].stride(0)

    for src_cache, dst_cache in [(src_key[0], dst_key[0]),
                                 (src_val[0], dst_val[0])]:
        sp, dp, sz = _build_batch_args(src_cache, dst_cache, block_mapping,
                                       block_size_in_bytes)
        assert ops.memcpy_batch_async(dp, sp, sz) == (0, 0)

    torch.xpu.synchronize()

    for sb, db in block_mapping:
        torch.testing.assert_close(src_key_clone[sb].cpu(),
                                   dst_key[0][db].cpu())
        torch.testing.assert_close(src_val_clone[sb].cpu(),
                                   dst_val[0][db].cpu())


@torch.inference_mode()
def test_memcpy_batch_async_empty() -> None:
    """n=0 is a no-op and reports success."""
    empty = torch.empty(0, dtype=torch.uint64)
    assert ops.memcpy_batch_async(empty, empty, empty) == (0, 0)


@torch.inference_mode()
def test_memcpy_batch_async_rejects_mismatched_lengths() -> None:
    dst_ptrs = torch.zeros(2, dtype=torch.uint64)
    src_ptrs = torch.zeros(3, dtype=torch.uint64)
    sizes = torch.zeros(2, dtype=torch.uint64)
    with pytest.raises(RuntimeError, match="src_ptrs length"):
        ops.memcpy_batch_async(dst_ptrs, src_ptrs, sizes)
