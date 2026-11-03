# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY V4 fused KV RMSNorm, Q/K RoPE and MLA cache insertion tests."""

import pytest
import torch

from tests.register_ops import concat_and_cache_mla
from tests.utils import KERNEL_DEVICE, REF_DEVICE, seed_everything

NOPE_DIM = 512
PE_DIM = 64
Q_NOPE_DIM = 192
Q_LORA_RANK = 2048
ROPE_THETA = 10000000.0
EPSILON = 1e-5
TILE = 128
NUM_TILES = NOPE_DIM // TILE
SCALES_OFFSET = NOPE_DIM
ROPE_OFFSET = SCALES_OFFSET + NUM_TILES * 4
ENTRY_BYTES = ROPE_OFFSET + PE_DIM * 2
DTYPES = [torch.bfloat16, torch.half]


@pytest.fixture(scope="module", autouse=True)
def require_xe3p_mla():
    if not torch.xpu.is_available():
        pytest.skip("MLA preprocessing requires an Xe3p XPU")
    device = torch.xpu.current_device()
    if (hasattr(torch.ops._xpu_C, "is_cri")
            and hasattr(torch.ops._xpu_C, "is_nvl_p")
            and not (torch.ops._xpu_C.is_cri(device)
                     or torch.ops._xpu_C.is_nvl_p(device))):
        pytest.skip("MLA preprocessing requires an Xe3p XPU")
    latent = torch.empty(0,
                         NOPE_DIM,
                         dtype=torch.bfloat16,
                         device=KERNEL_DEVICE)
    weight = torch.ones(NOPE_DIM, dtype=latent.dtype, device=KERNEL_DEVICE)
    query = torch.empty(0, 8, PE_DIM, dtype=latent.dtype, device=KERNEL_DEVICE)
    key = torch.empty(0, PE_DIM, dtype=latent.dtype, device=KERNEL_DEVICE)
    indices = torch.empty(0, dtype=torch.int64, device=KERNEL_DEVICE)
    table = torch.empty(0, PE_DIM, dtype=latent.dtype, device=KERNEL_DEVICE)
    cache = torch.empty(1,
                        64,
                        ENTRY_BYTES,
                        dtype=torch.uint8,
                        device=KERNEL_DEVICE)
    try:
        torch.ops._C_cache_ops.mla_norm_rope_cache(
            latent, weight, torch.empty_like(latent), query, key, indices,
            table, cache, indices, EPSILON, "fp8_ds_mla")
    except RuntimeError as error:
        if "Xe3p MLA preprocessing kernels are not built" in str(error):
            assert "BUILD_QUANT_ASM_XE3=ON" in str(error)
            pytest.skip(str(error))
        raise


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("anchor", [448.0, 3.0, 0.125])
@torch.inference_mode()
def test_mla_norm_rope_cache_fp8_boundaries(dtype, anchor):
    levels = [
        code / 512.0 if code < 8 else
        (1.0 + (code & 7) / 8.0) * 2.0**((code >> 3) - 7) for code in range(127)
    ]
    midpoints = [(lower + upper) * 0.5 * anchor / 448.0
                 for lower, upper in zip(levels, levels[1:])]
    centers = torch.tensor(midpoints, dtype=dtype, device=REF_DEVICE)
    below = torch.nextafter(centers, torch.full_like(centers, -float("inf")))
    above = torch.nextafter(centers, torch.full_like(centers, float("inf")))
    positive = torch.cat((below, centers, above))
    edges = torch.tensor([0.0, -0.0, anchor, -anchor],
                         dtype=dtype,
                         device=REF_DEVICE)
    candidates = torch.cat((positive, -positive, edges)).to(KERNEL_DEVICE)
    if dtype == torch.half and anchor == 3.0:
        codes = torch.arange(0x4201, dtype=torch.int32, device=REF_DEVICE)
        values = codes.to(torch.int16).view(torch.half).to(KERNEL_DEVICE)
        candidates = torch.cat((candidates, values, -values))
    kv_c = torch.ones(1, NOPE_DIM, dtype=dtype, device=KERNEL_DEVICE)
    query = torch.ones(1, 8, PE_DIM, dtype=dtype, device=KERNEL_DEVICE)
    key = torch.ones(1, PE_DIM, dtype=dtype, device=KERNEL_DEVICE)
    positions = torch.zeros(1, dtype=torch.int64, device=KERNEL_DEVICE)
    slots = torch.zeros(1, dtype=torch.int64, device=KERNEL_DEVICE)
    table = torch.zeros(1, PE_DIM, dtype=dtype, device=KERNEL_DEVICE)
    table[:, :PE_DIM // 2] = 1
    weight = torch.empty(NOPE_DIM, dtype=dtype, device=KERNEL_DEVICE)
    norm_out = torch.empty_like(kv_c)
    cache = torch.zeros(1,
                        64,
                        ENTRY_BYTES,
                        dtype=torch.uint8,
                        device=KERNEL_DEVICE)
    scale = torch.ones(1, dtype=torch.float32, device=KERNEL_DEVICE)
    reference_cache = torch.zeros_like(cache)
    payload_count = NUM_TILES * (TILE - 1)
    for start in range(0, candidates.numel(), payload_count):
        payload = torch.zeros(payload_count, dtype=dtype, device=KERNEL_DEVICE)
        chunk = candidates[start:start + payload_count]
        payload[:chunk.numel()] = chunk
        weight.view(NUM_TILES, TILE)[:, :-1] = payload.view(NUM_TILES, TILE - 1)
        weight.view(NUM_TILES, TILE)[:, -1] = anchor
        query.fill_(1)
        key.fill_(1)
        cache.zero_()
        torch.ops._C_cache_ops.mla_norm_rope_cache(kv_c, weight, norm_out,
                                                   query, key, positions, table,
                                                   cache, slots, 0.0,
                                                   "fp8_ds_mla")
        torch.testing.assert_close(norm_out,
                                   weight.unsqueeze(0),
                                   atol=0,
                                   rtol=0)
        torch.testing.assert_close(query,
                                   torch.ones_like(query),
                                   atol=0,
                                   rtol=0)
        torch.testing.assert_close(key, torch.ones_like(key), atol=0, rtol=0)
        reference_cache.zero_()
        concat_and_cache_mla(norm_out, key, reference_cache, slots,
                             "fp8_ds_mla", scale)
        torch.testing.assert_close(cache, reference_cache, atol=0, rtol=0)


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla"])
@pytest.mark.parametrize("num_tokens", [1, 16, 64])
@torch.inference_mode()
def test_mla_norm_rope_cache_rounds_only_after_weight(cache_dtype, num_tokens):
    device = KERNEL_DEVICE
    dtype = torch.bfloat16
    block_size = 64
    projection = torch.ones(num_tokens,
                            Q_LORA_RANK + NOPE_DIM + PE_DIM,
                            dtype=dtype,
                            device=device)
    kv_c = projection[:, Q_LORA_RANK:Q_LORA_RANK + NOPE_DIM]
    kv_c[:, NOPE_DIM // 2:] = 2
    key = projection[:, -PE_DIM:]
    query = torch.zeros(num_tokens, 8, PE_DIM, dtype=dtype, device=device)
    weight = torch.full((NOPE_DIM, ), 1.015625, dtype=dtype, device=device)
    norm_out = torch.empty_like(kv_c)
    expected_norm = torch.full_like(norm_out, 0.640625)
    expected_norm[:, NOPE_DIM // 2:] = 1.28125
    reference_input = kv_c.to(device=REF_DEVICE, dtype=torch.float32)
    reference_weight = weight.to(device=REF_DEVICE, dtype=torch.float32)
    inverse_rms = torch.rsqrt(
        reference_input.square().mean(dim=-1, keepdim=True) + EPSILON)
    reference_norm = (reference_input * inverse_rms * reference_weight).to(
        device=device, dtype=dtype)
    torch.testing.assert_close(reference_norm, expected_norm, atol=0, rtol=0)
    table = torch.zeros(1, PE_DIM, dtype=dtype, device=device)
    table[:, :PE_DIM // 2] = 1
    positions = torch.zeros(num_tokens, dtype=torch.int64, device=device)
    slots = torch.arange(num_tokens, dtype=torch.int64, device=device)
    packed = cache_dtype == "fp8_ds_mla"
    cache = torch.zeros(1,
                        block_size,
                        ENTRY_BYTES if packed else NOPE_DIM + PE_DIM,
                        dtype=torch.uint8 if packed else dtype,
                        device=device)
    reference_cache = torch.zeros_like(cache)
    scale = torch.ones(1, dtype=torch.float32, device=device)
    concat_and_cache_mla(reference_norm, key, reference_cache, slots,
                         cache_dtype, scale)

    torch.ops._C_cache_ops.mla_norm_rope_cache(kv_c, weight, norm_out, query,
                                               key, positions, table, cache,
                                               slots, EPSILON, cache_dtype)

    torch.testing.assert_close(norm_out, expected_norm, atol=0, rtol=0)
    torch.testing.assert_close(cache, reference_cache, atol=0, rtol=0)


def _ref_unpack(packed: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    num_tokens = packed.shape[0]
    nope = (packed[:, :SCALES_OFFSET].view(torch.float8_e4m3fn).float().view(
        num_tokens, NUM_TILES, TILE))
    scales = packed[:,
                    SCALES_OFFSET:ROPE_OFFSET].contiguous().view(torch.float32)
    out = torch.empty((num_tokens, NOPE_DIM + PE_DIM),
                      dtype=dtype,
                      device=packed.device)
    out[:, :NOPE_DIM] = (nope * scales.unsqueeze(-1)).reshape(
        num_tokens, NOPE_DIM).to(dtype)
    out[:, NOPE_DIM:] = packed[:, ROPE_OFFSET:].contiguous().view(
        torch.bfloat16).to(dtype)
    return out


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla"])
@pytest.mark.parametrize("num_tokens,num_slots", [(0, 0), (1, 1), (7, 4),
                                                  (257, 256)])
@pytest.mark.parametrize("num_heads", [1, 3, 8, 16, 32, 64])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("storage_offset", [0, 1])
@torch.inference_mode()
def test_mla_norm_rope_cache(dtype,
                             cache_dtype,
                             num_tokens,
                             num_slots,
                             num_heads,
                             block_size,
                             storage_offset,
                             query_storage_offset=0,
                             table_storage_offset=0,
                             head_padding=0):
    seed_everything(17)
    device = KERNEL_DEVICE
    num_blocks = max(32, (num_slots + block_size - 1) // block_size)
    projection_width = Q_LORA_RANK + NOPE_DIM + PE_DIM
    projection = torch.randn(num_tokens * projection_width + storage_offset,
                             dtype=dtype,
                             device=device)[storage_offset:].view(
                                 num_tokens, projection_width)
    projection[:, Q_LORA_RANK:Q_LORA_RANK + NOPE_DIM].mul_(0.25)
    if num_tokens:
        projection[0, Q_LORA_RANK:Q_LORA_RANK + NOPE_DIM] = 0
    reference_projection = projection.clone()
    kv_c = projection[:, Q_LORA_RANK:Q_LORA_RANK + NOPE_DIM]
    key = projection[:, -PE_DIM:]
    assert kv_c.stride(0) == key.stride(0) == 2624
    reference_kv = reference_projection[:, Q_LORA_RANK:Q_LORA_RANK + NOPE_DIM]
    reference_key = reference_projection[:, -PE_DIM:]
    query_width = Q_NOPE_DIM + PE_DIM + head_padding
    query = torch.randn(num_tokens * num_heads * query_width +
                        query_storage_offset,
                        dtype=dtype,
                        device=device)[query_storage_offset:].view(
                            num_tokens, num_heads,
                            query_width)[..., :Q_NOPE_DIM + PE_DIM]
    reference_query = query.clone()
    weight = torch.randn(NOPE_DIM + storage_offset, dtype=dtype,
                         device=device)[storage_offset:]
    reference_weight = weight.clone()
    norm_out = torch.empty(num_tokens * NOPE_DIM + storage_offset,
                           dtype=dtype,
                           device=device)[storage_offset:].view(
                               num_tokens, NOPE_DIM)
    reference_norm = torch.empty_like(norm_out)
    frequency = ROPE_THETA**(
        -torch.arange(0, PE_DIM, 2, dtype=torch.float32, device=device) /
        PE_DIM)
    angles = torch.arange(128, dtype=torch.float32,
                          device=device).unsqueeze(1) * frequency
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype)
    if table_storage_offset:
        table_storage = torch.empty(table.numel() + table_storage_offset,
                                    dtype=dtype,
                                    device=device)
        offset_table = table_storage[table_storage_offset:].view_as(table)
        offset_table.copy_(table)
        table = offset_table
    positions = torch.randint(0, 128, (num_tokens, ), device=device)
    slots = torch.randperm(num_blocks * block_size, device=device)[:num_slots]
    if num_slots > 1:
        slots[-1] = -1
    packed = cache_dtype == "fp8_ds_mla"
    entry_size = ENTRY_BYTES if packed else NOPE_DIM + PE_DIM
    cache_offset = storage_offset * 4 if packed else storage_offset
    cache = torch.zeros(num_blocks * block_size * entry_size + cache_offset,
                        dtype=torch.uint8 if packed else dtype,
                        device=device)[cache_offset:]
    cache = cache.view(num_blocks, block_size, entry_size)
    reference_cache = torch.zeros_like(cache)
    scale = torch.ones(1, dtype=torch.float32, device=device)

    torch.ops._C_cache_ops.mla_norm_rope_cache(kv_c, weight, norm_out,
                                               query[..., Q_NOPE_DIM:], key,
                                               positions, table, cache, slots,
                                               EPSILON, cache_dtype)
    if not num_tokens:
        assert cache.count_nonzero().item() == 0
        return
    torch.ops._C.rms_norm(reference_norm, reference_kv, reference_weight,
                          EPSILON)
    torch.ops._C.rotary_embedding(positions, reference_query[..., Q_NOPE_DIM:],
                                  reference_key, PE_DIM, table, False)
    tolerance = 0.016 if dtype == torch.bfloat16 else 0.002
    torch.testing.assert_close(norm_out,
                               reference_norm,
                               atol=tolerance,
                               rtol=tolerance)
    torch.testing.assert_close(query[..., Q_NOPE_DIM:],
                               reference_query[..., Q_NOPE_DIM:],
                               atol=tolerance,
                               rtol=tolerance)
    torch.testing.assert_close(key,
                               reference_key,
                               atol=tolerance,
                               rtol=tolerance)
    torch.testing.assert_close(query[..., :Q_NOPE_DIM],
                               reference_query[..., :Q_NOPE_DIM],
                               atol=0,
                               rtol=0)
    torch.testing.assert_close(kv_c, reference_kv, atol=0, rtol=0)

    concat_and_cache_mla(norm_out, key, reference_cache, slots, cache_dtype,
                         scale)
    torch.testing.assert_close(cache, reference_cache, atol=0, rtol=0)
    if packed:
        valid_slots = slots[slots >= 0]
        restored = _ref_unpack(cache.view(-1, ENTRY_BYTES)[valid_slots], dtype)
        valid_rows = torch.nonzero(slots >= 0).flatten()
        expected = torch.cat(
            (reference_norm[valid_rows], reference_key[valid_rows]), dim=-1)
        torch.testing.assert_close(restored, expected, atol=0.08, rtol=0.08)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla"])
@pytest.mark.parametrize("num_tokens,num_heads",
                         [(63, 64), (64, 64), (65, 64), (1366, 3), (255, 32),
                          (256, 32), (257, 32), (255, 64), (256, 64), (257, 64),
                          (1023, 32), (1024, 32), (1025, 32), (1024, 64)])
@pytest.mark.parametrize("query_offset,table_offset,head_padding", [(0, 0, 0),
                                                                    (1, 0, 0),
                                                                    (0, 1, 0),
                                                                    (0, 0, 1)])
def test_mla_norm_rope_cache_query_vector_dispatch(dtype, cache_dtype,
                                                   num_tokens, num_heads,
                                                   query_offset, table_offset,
                                                   head_padding):
    test_mla_norm_rope_cache(dtype, cache_dtype, num_tokens,
                             min(num_tokens, 256), num_heads, 64, 0,
                             query_offset, table_offset, head_padding)


@pytest.mark.parametrize("num_tokens", [4096, 8192])
@pytest.mark.parametrize("num_heads", [8, 16, 32, 64])
@pytest.mark.parametrize("storage_offset", [0, 1])
def test_mla_norm_rope_cache_large_fp8_shapes(num_tokens, num_heads,
                                              storage_offset):
    test_mla_norm_rope_cache(torch.bfloat16,
                             "fp8_ds_mla",
                             num_tokens,
                             num_tokens,
                             num_heads,
                             64,
                             storage_offset,
                             query_storage_offset=storage_offset,
                             table_storage_offset=storage_offset)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cache_dtype", ["auto", "fp8_ds_mla"])
@pytest.mark.parametrize("num_tokens,num_slots", [(0, 0), (1, 1), (4, 4),
                                                  (16, 12), (17, 17), (63, 60),
                                                  (64, 64), (65, 65)])
@pytest.mark.parametrize("storage_offset", [0, 1])
def test_mla_norm_rope_cache_small_shapes(dtype, cache_dtype, num_tokens,
                                          num_slots, storage_offset):
    test_mla_norm_rope_cache(dtype,
                             cache_dtype,
                             num_tokens,
                             num_slots,
                             8,
                             64,
                             storage_offset,
                             query_storage_offset=storage_offset,
                             table_storage_offset=storage_offset)
