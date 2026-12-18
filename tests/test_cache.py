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
    "test_swap_blocks_batch_d2h_registered_partial": {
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
) -> torch.Tensor:
    bf16_dim = head_dim - fp8_dim
    num_quant_blocks = fp8_dim // quant_block
    token_data_bytes = fp8_dim + bf16_dim * 2

    batch_size = seq_lens.numel()
    expected = torch.zeros((batch_size, out_tokens, head_dim),
                           dtype=torch.bfloat16)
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

            row_base = physical_block_idx * k_cache.size(1)
            token_base = row_base + pos_in_block * token_data_bytes
            scale_base = (row_base + token_region_bytes +
                          pos_in_block * scale_dim)

            token_bytes = k_cache_cpu.view(-1)[token_base:token_base +
                                               token_data_bytes]
            fp8_vals = token_bytes[:fp8_dim].view(torch.float8_e4m3fn).to(
                torch.float32)
            tail_vals = token_bytes[fp8_dim:].view(torch.uint16).view(
                torch.bfloat16)

            scale_bytes = k_cache_cpu.view(-1)[scale_base:scale_base +
                                               scale_dim]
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

@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("max_seq_len", [192])
@pytest.mark.parametrize("batch_size", [4])
@pytest.mark.parametrize("offset", [0, 11])
@pytest.mark.parametrize("use_explicit_gather_lens", [False, True])
@pytest.mark.parametrize("head_dim", [512])
@pytest.mark.parametrize("fp8_dim", [448])
@pytest.mark.parametrize("quant_block", [64])
@pytest.mark.parametrize("scale_dim", [8])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_dequantize_and_gather_k_cache(block_size, max_seq_len, batch_size,
                                       offset, use_explicit_gather_lens,
                                       head_dim, fp8_dim, quant_block,
                                       scale_dim, device):
    bf16_dim = head_dim - fp8_dim
    num_quant_blocks = fp8_dim // quant_block
    token_data_bytes = fp8_dim + bf16_dim * 2
    block_bytes = block_size * (token_data_bytes + scale_dim)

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
    pad_scale = torch.zeros((num_blocks, block_size, scale_dim -
                             num_quant_blocks),
                            dtype=torch.uint8,
                            device=device)
    scale_storage = torch.cat([scale_bytes, pad_scale], dim=-1)

    token_storage = torch.cat([
        fp8_vals.view(torch.uint8),
        tail_vals.view(torch.uint16).view(torch.uint8),
    ],
                              dim=-1)

    k_cache = torch.empty((num_blocks, block_bytes),
                          dtype=torch.uint8,
                          device=device)
    k_cache[:, :block_size * token_data_bytes] = token_storage.reshape(
        num_blocks, block_size * token_data_bytes)
    k_cache[:, block_size * token_data_bytes:] = scale_storage.reshape(
        num_blocks, block_size * scale_dim)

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
    out = torch.zeros((batch_size, offset + max_gather_len, head_dim),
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
    ).to(device)

    opcheck(
        torch.ops._C_cache_ops.dequantize_and_gather_k_cache,
        (out, k_cache, seq_lens, gather_lens, block_table, block_size, offset),
    )

    ops.dequantize_and_gather_k_cache(out, k_cache, seq_lens, gather_lens,
                                      block_table, block_size, offset)
    torch.testing.assert_close(out, expected)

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


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_h2d_mutation_race(device: str) -> None:
    """Verify staging buffer protects against caller mutation for pageable
    H2D batches."""
    torch.xpu.set_device(device)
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

    # Source: pageable CPU memory (staged by swap_blocks_batch)
    src_key, src_val = create_kv_caches_with_random(num_blocks, block_size, 1,
                                                    num_heads, head_size,
                                                    "auto", dtype, seed, "cpu")
    assert not src_key[0].is_pinned()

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
    """H2D from pinned memory reads the source in stream order: it must see
    a non-blocking D2H copy into the same pinned buffer that was queued just
    before it."""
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
        ops.swap_blocks_batch(sp, dp, sz)
        torch.xpu.synchronize(device)
        assert torch.all(dst == value + t), (
            f"trial {t}: H2D copy did not see the preceding D2H copy")


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_h2d_registered_no_snapshot(device: str) -> None:
    """Host memory registered with xpu_host_register is reported by SYCL as
    usm::alloc::unknown, not USM host. swap_blocks_batch must still copy it
    directly, in stream order: the H2D copy must see a D2H copy into the
    same registered range that was queued just before it. The order comes
    from the in-order queue, not from timing."""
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
            for order_any in (False, True):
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
                    ops.swap_blocks_batch(*h2d,
                                          is_src_access_order_any=order_any)
                    torch.xpu.synchronize(device)
                    got = ("value" if torch.all(dst == value + t) else
                           "poison" if torch.all(dst == poison) else "mixed")
                    seen[order_any].append(got)
        finally:
            assert ops.xpu_host_unregister(host.data_ptr())
            del host

    for order_any in (False, True):
        assert seen[order_any] == ["value"] * trials, (
            f"is_src_access_order_any={order_any}: {seen[order_any]}; "
            "the registered source was not read in stream order")


# Host spans (offset, size) in bytes, given the range size R and a block
# size B, inside a 3R-byte mmap whose middle third [R, 2R) is registered.
# "direct": every span lies wholly inside the registered range. "staged": at
# least one span reaches outside it, so the whole batch must be staged (H2D)
# or copied synchronously (D2H).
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
    # One partly covered source: the partly covered span is staged while the
    # wholly covered spans can still copy directly.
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
    """A source counts as registered only if all of it lies inside one
    xpu_host_register'd range. Any source only partly covered must be staged
    (snapshot at call time).

    Staged vs direct is read from the data, with the copy queued behind
    other work. "direct": a D2H copy into the same spans, queued just before
    the call, must be what arrives in every trial (stream order; a snapshot
    at call time would hold the old bytes). "staged": the CPU rewrites the
    source right after the call, which the staged path allows, and every
    trial must deliver the old bytes for every span extending outside the
    registered range."""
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
            src_ptrs, dst_ptrs, outside_slices, offset = [], [], [], 0
            for off, size in spans:
                src_ptrs.append(base + off)
                dst_ptrs.append(dst.data_ptr() + offset)
                if off < reg or off + size > 2 * reg:
                    outside_slices.append((offset, offset + size))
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
                    ops.swap_blocks_batch(sp, dp, sz)
                else:
                    ops.swap_blocks_batch(sp, dp, sz)
                    host.fill_(new)
                torch.xpu.synchronize(device)
                seen_new += bool(torch.all(dst == new))
                seen_old += all(
                    bool(torch.all(dst[s:e] == old))
                    for s, e in outside_slices)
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


def _u64(values: list[int]) -> torch.Tensor:
    return torch.tensor(np.array(values, dtype=np.uint64))


def _busy(device: str) -> None:
    a = torch.randn(4096, 4096, device=device)
    for _ in range(12):
        a = torch.mm(a, a)


@pytest.mark.parametrize("case", list(_REG_PARTIAL_CASES))
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_swap_blocks_batch_d2h_registered_partial(device: str,
                                                  case: str) -> None:
    """A D2H batch is asynchronous only if every destination lies inside one
    xpu_host_register'd range; otherwise it is copied synchronously, so the
    data is in place when the call returns even with the queue busy.
    "direct" cases must be asynchronous in at least one trial, which shows
    the test tells the two paths apart."""
    torch.xpu.set_device(device)
    block, reg, trials = 1 << 16, 16 << 16, 8
    expect, spans_of = _REG_PARTIAL_CASES[case]
    spans = spans_of(reg, block)
    total = sum(size for _, size in spans)
    src = torch.full((total, ), 7, device=device, dtype=torch.uint8)
    offsets = np.cumsum([0] + [size for _, size in spans])[:-1].tolist()

    with mmap.mmap(-1, 3 * reg) as region:
        host = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        base = host.data_ptr()
        assert ops.xpu_host_register(base + reg, reg)
        try:
            args = (_u64([src.data_ptr() + o for o in offsets]),
                    _u64([base + off for off, _ in spans]),
                    _u64([size for _, size in spans]))
            dst = [host[off:off + size] for off, size in spans]
            ready_at_return = 0
            for _ in range(trials):
                host.fill_(3)
                _busy(device)
                ops.swap_blocks_batch(*args)
                ready_at_return += all(bool(torch.all(d == 7)) for d in dst)
                torch.xpu.synchronize(device)
                assert all(bool(torch.all(d == 7)) for d in dst)
        finally:
            assert ops.xpu_host_unregister(base + reg)
            del host, dst

    if expect == "staged":
        assert ready_at_return == trials, (
            f"{case}: a destination outside the registered range was "
            "copied asynchronously")
    else:
        assert ready_at_return < trials, (
            f"{case}: destinations inside the registered range were never "
            "copied asynchronously")


@pytest.mark.skipif(torch.xpu.device_count() < 2, reason="needs two XPUs")
@torch.inference_mode()
def test_swap_blocks_batch_registered_other_device() -> None:
    """A range registered for xpu:0 is not pinned for copies on xpu:1, where
    Level Zero rejects any DMA to/from it: both H2D and D2H must be staged."""
    size, trials = 1 << 20, 8
    with mmap.mmap(-1, size) as region:
        host = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        torch.xpu.set_device("xpu:0")
        assert ops.xpu_host_register(host.data_ptr(), size)
        try:
            torch.xpu.set_device("xpu:1")
            dev = torch.empty(size, device="xpu:1", dtype=torch.uint8)
            h2d = (_u64([host.data_ptr()]), _u64([dev.data_ptr()]),
                   _u64([size]))
            d2h = (_u64([dev.data_ptr()]), _u64([host.data_ptr()]),
                   _u64([size]))
            for _ in range(trials):
                host.fill_(7)
                _busy("xpu:1")
                ops.swap_blocks_batch(*h2d)
                host.fill_(5)
                torch.xpu.synchronize("xpu:1")
                assert torch.all(dev == 7), "H2D source was not staged"

                dev.fill_(9)
                host.fill_(0)
                _busy("xpu:1")
                ops.swap_blocks_batch(*d2h)
                assert torch.all(host == 9), "D2H destination was not staged"
        finally:
            torch.xpu.synchronize("xpu:1")
            assert ops.xpu_host_unregister(host.data_ptr())
            del host


_STREAM, _DURING_API_CALL, _ANY = 1, 2, 3


@pytest.mark.parametrize("order", [_STREAM, _DURING_API_CALL, _ANY])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_memcpy_batch_async_copies(device: str, order: int) -> None:
    """One batch mixing H2D from registered memory, D2H to pinned memory
    and D2D."""
    torch.xpu.set_device(device)
    size = 1 << 20
    expected = torch.randint(0, 256, (3, size), dtype=torch.uint8)
    with mmap.mmap(-1, size) as region:
        registered = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        assert ops.xpu_host_register(registered.data_ptr(), size)
        try:
            registered.copy_(expected[0])
            pinned = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
            dev = torch.zeros((3, size), dtype=torch.uint8, device=device)
            dev[1] = expected[1].to(device)
            dev[2] = expected[2].to(device)
            d2d_dst = torch.zeros(size, dtype=torch.uint8, device=device)
            result = ops.memcpy_batch_async(
                _u64([dev[0].data_ptr(), pinned.data_ptr(),
                      d2d_dst.data_ptr()]),
                _u64([registered.data_ptr(), dev[1].data_ptr(),
                      dev[2].data_ptr()]),
                _u64([size] * 3), order)
            torch.xpu.synchronize()
            assert result == (0, 0)
            assert torch.equal(dev[0].cpu(), expected[0])
            assert torch.equal(pinned, expected[1])
            assert torch.equal(d2d_dst.cpu(), expected[2])
        finally:
            torch.xpu.synchronize()
            assert ops.xpu_host_unregister(registered.data_ptr())
            del registered


@pytest.mark.parametrize("order", [_STREAM, _ANY])
@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_memcpy_batch_async_pageable(device: str, order: int) -> None:
    """Pageable sources, including ones only partly inside a registered
    range, are read during the call; a pageable destination is written
    before the call returns, after the work queued before it."""
    torch.xpu.set_device(device)
    size, trials = 1 << 20, 8
    stored, overwritten = 2, 3
    with mmap.mmap(-1, 2 * size) as region:
        host = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        assert ops.xpu_host_register(host.data_ptr(), size)
        try:
            partly_registered = host[size // 2:size // 2 + size]
            pageable = torch.empty(size, dtype=torch.uint8)
            src = torch.empty(size, dtype=torch.uint8, device=device)
            dst = torch.empty((2, size), dtype=torch.uint8, device=device)
            for _ in range(trials):
                host.fill_(stored)
                pageable.fill_(stored)
                _busy(device)
                assert ops.memcpy_batch_async(
                    _u64([dst[0].data_ptr(), dst[1].data_ptr()]),
                    _u64([pageable.data_ptr(),
                          partly_registered.data_ptr()]),
                    _u64([size] * 2), order) == (0, 0)
                host.fill_(overwritten)
                pageable.fill_(overwritten)
                _busy(device)
                src.fill_(stored + 2)
                assert ops.memcpy_batch_async(_u64([pageable.data_ptr()]),
                                              _u64([src.data_ptr()]),
                                              _u64([size]), order) == (0, 0)
                assert torch.all(pageable == stored + 2)
                torch.xpu.synchronize()
                assert torch.all(dst == stored)
        finally:
            torch.xpu.synchronize()
            assert ops.xpu_host_unregister(host.data_ptr())
            del host, partly_registered


@torch.inference_mode()
def test_memcpy_batch_async_rejects_invalid_order() -> None:
    torch.xpu.set_device("xpu:0")
    src = torch.ones(16, dtype=torch.uint8, device="xpu:0")
    dst = torch.zeros_like(src)
    args = (_u64([dst.data_ptr()]), _u64([src.data_ptr()]), _u64([16]))
    for order in (0, 4):
        assert ops.memcpy_batch_async(*args, order) == (1, 0)
    torch.xpu.synchronize()
    assert torch.all(dst == 0)


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_memcpy_batch_async_source_access_order(device: str) -> None:
    """STREAM reads a registered source after the D2H queued before it on the
    same stream; DURING_API_CALL reads it during the call, before that D2H.
    """
    torch.xpu.set_device(device)
    size, trials = 1 << 20, 8
    stale, stored = 1, 2
    src = torch.full((size, ), stored, dtype=torch.uint8, device=device)
    dst = torch.empty_like(src)
    with mmap.mmap(-1, size) as region:
        host = torch.frombuffer(memoryview(region), dtype=torch.uint8)
        assert ops.xpu_host_register(host.data_ptr(), size)
        try:
            to_host = (_u64([host.data_ptr()]), _u64([src.data_ptr()]),
                       _u64([size]))
            to_dev = (_u64([dst.data_ptr()]), _u64([host.data_ptr()]),
                      _u64([size]))
            for order, expected in ((_STREAM, stored),
                                    (_DURING_API_CALL, stale)):
                for _ in range(trials):
                    host.fill_(stale)
                    _busy(device)
                    assert ops.memcpy_batch_async(*to_host) == (0, 0)
                    assert ops.memcpy_batch_async(*to_dev, order) == (0, 0)
                    torch.xpu.synchronize()
                    assert torch.all(dst == expected), order
        finally:
            torch.xpu.synchronize()
            assert ops.xpu_host_unregister(host.data_ptr())
            del host


@pytest.mark.parametrize("device", DEVICES)
@torch.inference_mode()
def test_memcpy_batch_async_null_and_pageable_roundtrip(device: str) -> None:
    """Null pointers with nonzero sizes return (INVALID_VALUE, fail_idx),
    zero-sized null entries are ignored, and D2H->H2D through the same
    pageable host buffer in one batch preserves batch order."""
    torch.xpu.set_device(device)
    size = 1 << 16
    dev_src = torch.randint(0, 256, (size, ), dtype=torch.uint8, device=device)
    dev_dst = torch.zeros_like(dev_src)
    pageable = torch.zeros(size, dtype=torch.uint8)

    # Zero-sized null entry is skipped; nonzero null src/dst fails with index.
    assert ops.memcpy_batch_async(_u64([0]), _u64([0]), _u64([0])) == (0, 0)
    assert ops.memcpy_batch_async(_u64([dev_dst.data_ptr(), 0]),
                                  _u64([pageable.data_ptr(),
                                        dev_src.data_ptr()]),
                                  _u64([0, size])) == (1, 1)
    assert ops.memcpy_batch_async(_u64([dev_dst.data_ptr()]), _u64([0]),
                                  _u64([size])) == (1, 0)

    # D2H to pageable host followed by H2D from the same buffer in one batch.
    assert ops.memcpy_batch_async(
        _u64([pageable.data_ptr(), dev_dst.data_ptr()]),
        _u64([dev_src.data_ptr(), pageable.data_ptr()]),
        _u64([size, size])) == (0, 0)
    torch.xpu.synchronize()
    assert torch.equal(dev_dst.cpu(), dev_src.cpu())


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
