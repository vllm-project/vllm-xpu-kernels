# SPDX-License-Identifier: Apache-2.0
import random

import pytest
import torch

import vllm_xpu_kernels._moe_C  # noqa: F401
from tests.utils import KERNEL_DEVICE, REF_DEVICE, seed_everything

DEVICE = REF_DEVICE
NUM_ROWS = [32, 1024]
HIDDEN_SIZE = [128]
TOTAL_EXPERTS_NUM = [32, 128, 2560]
TOP_KS = [1, 3, 8, 12, 16]
RECIPE_TO_DTYPE = {
    "bf16": (torch.bfloat16, None),
    "fp16": (torch.float16, None),
    "fp8": (torch.float8_e4m3fn, None),
    "mxfp8": (torch.float8_e4m3fn, torch.float8_e8m0fnu),
    "fp8block": (torch.float8_e4m3fn, torch.float32),
    "mxfp4": (torch.float4_e2m1fn_x2, torch.float8_e8m0fnu),
}

LOCAL_EXPERTS_NUM = [3, 8, 11]
EP_RANK = [0, 1, 2, 3]
EP_SIZE = [4]

#override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "num_rows": [32],
        "hidden_size": [128],
        "total_experts_num": [16],
        "topk": [1],
    },
    "test_remap_hidden_states": {
        "num_rows": [32],
        "hidden_size": [128],
        "total_experts_num": [16],
        "topk": [1],
        "has_expert_map": [True],
        "recipe": ["mxfp8"],
    },
    "test_init_expert_map": {
        "local_experts_num": [8],
        "ep_rank": [1],
    },
    "test_remap_hidden_states_copy_edges": {
        "recipe,num_rows,hidden_size,topk,routing,ids_dtype": [
            ("bf16", 1, 16, 1, "random", torch.int32),
            ("fp16", 32, 128, 8, "random", torch.int64),
            ("mxfp8", 1025, 128, 1, "random", torch.int32),
            ("fp16", 1025, 128, 8, "all_nonlocal", torch.int64),
        ],
    },
}


def _to_kernel(x):
    return None if x is None else x.to(KERNEL_DEVICE)


def _to_ref(x):
    return None if x is None else x.to(DEVICE)


def ref_remap_hidden_states(hidden_states, scales, remapped_hidden_states,
                            remapped_scales, expert_map,
                            rows_per_expert,
                            unpermuted_row_to_permuted_row, topk_ids,
                            total_experts_num, local_experts_num):
    if expert_map is not None:
        local_topk_ids = expert_map[topk_ids]
    else:
        local_topk_ids = topk_ids

    valid_mask = local_topk_ids >= 0
    valid_tensor = local_topk_ids[valid_mask]

    frequencies = torch.bincount(valid_tensor.flatten(),
                                 minlength=local_experts_num)
    prefix = torch.cat([
        torch.zeros(1, dtype=frequencies.dtype, device=frequencies.device),
        torch.cumsum(frequencies, dim=0)
    ])

    rows_per_expert.copy_(frequencies.to(torch.int32))

    expert_local_offset = torch.zeros((local_experts_num, ),
                                      dtype=torch.int32,
                                      device=local_topk_ids.device)
    num_rows = hidden_states.shape[0]
    topk = topk_ids.shape[1]
    if scales is not None and scales.dtype is torch.float8_e8m0fnu:
        scales = scales.view(torch.uint8)

    for i in range(num_rows):
        for j in range(topk):
            selected_expert = local_topk_ids[i, j].item()
            if selected_expert == -1:
                unpermuted_row_to_permuted_row[i, j] = -1
                continue
            first_token_offset_offset = prefix[
                selected_expert].item()
            offset = expert_local_offset[selected_expert]
            remapped_hidden_states[first_token_offset_offset +
                                   offset] = hidden_states[i]
            if scales is not None:
                remapped_scales[first_token_offset_offset + offset] = scales[i]
            unpermuted_row_to_permuted_row[
                i, j] = first_token_offset_offset + offset
            expert_local_offset[selected_expert] += 1


@pytest.mark.parametrize("num_rows", NUM_ROWS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZE)
@pytest.mark.parametrize("total_experts_num", TOTAL_EXPERTS_NUM)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("has_expert_map", [True, False])
@pytest.mark.parametrize("recipe",
                         ["bf16", "fp16", "fp8", "mxfp8", "mxfp4", "fp8block"])
def test_remap_hidden_states(num_rows, hidden_size, total_experts_num, topk,
                             has_expert_map, recipe, *, ids_dtype=None,
                             routing="random", ordered=False):
    seed_everything(7)

    data_dtype, scale_dtype = RECIPE_TO_DTYPE.get(recipe, (None, None))

    if has_expert_map:
        local_experts_num = total_experts_num // 2
    else:
        local_experts_num = total_experts_num

    if data_dtype in [torch.bfloat16, torch.float16]:
        hidden_states = torch.randn((num_rows, hidden_size),
                                    dtype=data_dtype,
                                    device=DEVICE)
        scales = None
    elif data_dtype is torch.float8_e4m3fn:
        hidden_states_fp32 = torch.randn((num_rows, hidden_size),
                                         dtype=torch.float32,
                                         device=DEVICE)
        hidden_states = hidden_states_fp32.to(torch.float8_e4m3fn)
        if recipe == "fp8block":
            block_k = 128
            scales = torch.randn((num_rows, hidden_size // block_k),
                                 device=DEVICE,
                                 dtype=torch.float32)
        elif recipe == "mxfp8":
            block_k = 16
            scales = torch.randint(1,
                                   256, (num_rows, hidden_size // block_k),
                                   device=DEVICE,
                                   dtype=torch.uint8).view(
                                       torch.float8_e8m0fnu)
        elif recipe == "fp8":
            scales = None
    elif data_dtype is torch.float4_e2m1fn_x2:
        block_k = 16  # two input elem in a 8bit
        hidden_states_fp32 = torch.randn((num_rows, hidden_size // 2),
                                         dtype=torch.float32,
                                         device=DEVICE)
        hidden_states = hidden_states_fp32.to(torch.uint8).view(
            torch.float4_e2m1fn_x2)
        scales = torch.randint(1,
                               256, (num_rows, hidden_size // 2 // block_k),
                               device=DEVICE,
                               dtype=torch.uint8).view(torch.float8_e8m0fnu)

    remapped_hidden_states = torch.empty_like(hidden_states).repeat_interleave(
        topk, dim=0)
    remapped_scales = None
    if scale_dtype is not None:
        remapped_scales = torch.empty_like(scales).repeat_interleave(topk,
                                                                     dim=0)
    # The op writes every entry of rows_per_expert, so it needs no zero fill;
    # poison it to check that.
    rows_per_expert = torch.full((local_experts_num, ),
                                 -1,
                                 dtype=torch.int32,
                                 device=DEVICE)
    unpermuted_row_to_permuted_row = torch.empty((num_rows, topk),
                                                 dtype=torch.int32,
                                                 device=DEVICE)

    expert_map = None
    if has_expert_map:
        expert_map = torch.full((total_experts_num, ),
                                -1,
                                dtype=torch.int64,
                                device=DEVICE)
        expert_map[torch.randperm(
            total_experts_num,
            device=DEVICE)[:local_experts_num]] = torch.randperm(
                local_experts_num, device=DEVICE)
        expert_map = expert_map.to(torch.int32)

    scores = torch.randn((num_rows, total_experts_num),
                         device=DEVICE,
                         dtype=torch.float32)
    _, topk_ids = torch.topk(scores, k=topk, dim=-1, sorted=False)
    if routing == "all_nonlocal":
        assert expert_map is not None
        nonlocal_ids = torch.where(expert_map < 0)[0]
        topk_ids = nonlocal_ids[:topk].expand(num_rows, topk).clone()
    elif routing == "concentrated":
        topk_ids = torch.arange(topk, device=DEVICE).expand(num_rows,
                                                            topk).clone()
    elif routing == "padded":
        # Padding tokens: every third token has no route, every fifth one a
        # dead last route.
        topk_ids[::3] = -1
        topk_ids[1::5, -1] = -1
    is_topk_ids_32 = random.randint(0, 1)
    if is_topk_ids_32:
        topk_ids = topk_ids.to(torch.int32)
    else:
        topk_ids = topk_ids.to(torch.int64)
    if ids_dtype is not None:
        topk_ids = topk_ids.to(ids_dtype)

    ref_remapped_hidden_states = remapped_hidden_states.clone()
    ref_rows_per_expert = rows_per_expert.clone()
    ref_unpermuted_row_to_permuted_row = unpermuted_row_to_permuted_row.clone()
    ref_remapped_scales = None
    if scale_dtype is not None:
        ref_remapped_scales = remapped_scales.clone()
        if scales.dtype is torch.float8_e8m0fnu:
            ref_remapped_scales = ref_remapped_scales.view(torch.uint8)

    ref_remap_hidden_states(hidden_states, scales, ref_remapped_hidden_states,
                            ref_remapped_scales, expert_map,
                            ref_rows_per_expert,
                            ref_unpermuted_row_to_permuted_row, topk_ids,
                            total_experts_num, local_experts_num)

    remapped_hidden_states_k = remapped_hidden_states.to(KERNEL_DEVICE)
    remapped_scales_k = _to_kernel(remapped_scales)
    rows_per_expert_k = rows_per_expert.to(KERNEL_DEVICE)
    unpermuted_row_to_permuted_row_k = unpermuted_row_to_permuted_row.to(
        KERNEL_DEVICE)
    # The ordered copy is selected by passing the inverse map; poison it with
    # an out-of-range token to check that every entry gets written.
    permuted_to_unpermuted_row_k = torch.full(
        (num_rows * topk, ), 1 << 30, dtype=torch.int32,
        device=KERNEL_DEVICE) if ordered else None
    torch.ops._moe_C.remap_hidden_states(
        _to_kernel(hidden_states),
        _to_kernel(scales),
        remapped_hidden_states_k,
        remapped_scales_k,
        _to_kernel(expert_map),
        rows_per_expert_k,
        unpermuted_row_to_permuted_row_k,
        _to_kernel(topk_ids),
        total_experts_num,
        local_experts_num,
        permuted_to_unpermuted_row=permuted_to_unpermuted_row_k)
    remapped_hidden_states = remapped_hidden_states_k.to(DEVICE)
    remapped_scales = _to_ref(remapped_scales_k)
    rows_per_expert = rows_per_expert_k.to(DEVICE)
    unpermuted_row_to_permuted_row = unpermuted_row_to_permuted_row_k.to(
        DEVICE)

    if data_dtype is torch.float4_e2m1fn_x2:
        remapped_hidden_states = remapped_hidden_states.view(torch.uint8)
        ref_remapped_hidden_states = ref_remapped_hidden_states.view(
            torch.uint8)

    valid = ref_unpermuted_row_to_permuted_row >= 0
    assert torch.all(unpermuted_row_to_permuted_row[~valid] == -1)
    valid_rows = unpermuted_row_to_permuted_row[valid]
    ref_valid_rows = ref_unpermuted_row_to_permuted_row[valid]
    assert torch.all(valid_rows >= 0)
    assert torch.all(valid_rows < rows_per_expert.sum())
    assert torch.unique(valid_rows).numel() == valid_rows.numel()
    if ordered:
        expected_tokens = torch.arange(
            num_rows, dtype=torch.int32,
            device=DEVICE).unsqueeze(1).expand(num_rows, topk)[valid]
        inverse_map = permuted_to_unpermuted_row_k.to(DEVICE)
        torch.testing.assert_close(inverse_map[valid_rows.long()],
                                   expected_tokens,
                                   rtol=0,
                                   atol=0)
        assert torch.all(inverse_map[valid_rows.numel():] == -1)
    unpermuted_hidden_states = remapped_hidden_states[valid_rows]
    ref_unpermuted_hidden_states = ref_remapped_hidden_states[ref_valid_rows]

    torch.testing.assert_close(unpermuted_hidden_states,
                               ref_unpermuted_hidden_states,
                               rtol=0,
                               atol=0,
                               equal_nan=True)
    torch.testing.assert_close(ref_rows_per_expert,
                               rows_per_expert,
                               rtol=0,
                               atol=0)
    if scale_dtype is not None:
        unpermuted_scales = remapped_scales[valid_rows]
        ref_unpermuted_scales = ref_remapped_scales[ref_valid_rows]
        if unpermuted_scales.dtype is torch.float8_e8m0fnu:
            unpermuted_scales = unpermuted_scales.view(torch.uint8)
            ref_unpermuted_scales = ref_unpermuted_scales.view(torch.uint8)
        torch.testing.assert_close(unpermuted_scales,
                                   ref_unpermuted_scales,
                                   rtol=0,
                                   atol=0,
                                   equal_nan=True)


@pytest.mark.parametrize("recipe,num_rows,hidden_size,topk,routing,ids_dtype", [
    ("bf16", 1, 16, 1, "random", torch.int32),
    ("fp16", 32, 128, 8, "random", torch.int64),
    ("bf16", 512, 4224, 10, "random", torch.int32),
    ("fp16", 512, 4224, 10, "random", torch.int64),
    ("bf16", 513, 4224, 10, "random", torch.int64),
    ("fp16", 513, 4224, 10, "random", torch.int32),
    ("fp8", 513, 4224, 10, "random", torch.int64),
    ("mxfp8", 513, 4224, 10, "random", torch.int32),
    ("mxfp4", 513, 4224, 10, "random", torch.int64),
    ("fp8block", 513, 4224, 10, "random", torch.int32),
    ("bf16", 1024, 4096, 8, "random", torch.int32),
    ("fp16", 1025, 4128, 10, "random", torch.int64),
    ("mxfp8", 1025, 128, 1, "random", torch.int32),
    ("bf16", 513, 4224, 10, "all_nonlocal", torch.int32),
    ("fp16", 1025, 128, 8, "all_nonlocal", torch.int64),
    ("bf16", 1025, 4096, 1, "concentrated", torch.int64),
])
def test_remap_hidden_states_copy_edges(recipe, num_rows, hidden_size, topk,
                                       routing, ids_dtype):
    # Use representative combinations, not a full Cartesian product.
    # 4224 is scale-block aligned with a copy tail for every recipe.
    test_remap_hidden_states(
        num_rows, hidden_size, 32, topk,
        routing != "concentrated", recipe, ids_dtype=ids_dtype, routing=routing)


# From 2048 rows the inverse map is filled; fp8/mx copies of rows wider than
# 4096 elements also run in permuted-row order (128 keeps token order).
@pytest.mark.parametrize("num_rows,hidden_size,topk", [(2048, 4224, 10),
                                                       (2051, 8192, 1),
                                                       (2048, 128, 8)])
@pytest.mark.parametrize("recipe",
                         ["bf16", "fp16", "fp8", "mxfp8", "mxfp4", "fp8block"])
def test_remap_hidden_states_ordered(num_rows, hidden_size, topk, recipe):
    test_remap_hidden_states(num_rows,
                             hidden_size,
                             32,
                             topk,
                             False,
                             recipe,
                             ordered=True)


@pytest.mark.parametrize("recipe", ["bf16", "fp8", "mxfp8"])
def test_remap_hidden_states_ordered_padded(recipe):
    test_remap_hidden_states(2048,
                             8192,
                             32,
                             8,
                             False,
                             recipe,
                             routing="padded",
                             ordered=True)


def _remap_with_inverse_map(num_rows, has_expert_map, inverse_map):
    topk, experts, hidden_size = 2, 8, 128
    hidden = torch.randn((num_rows, hidden_size),
                         dtype=torch.bfloat16,
                         device=KERNEL_DEVICE)
    remapped = torch.empty((num_rows * topk, hidden_size),
                           dtype=torch.bfloat16,
                           device=KERNEL_DEVICE)
    rows_per_expert = torch.empty((experts, ),
                                  dtype=torch.int32,
                                  device=KERNEL_DEVICE)
    row_map = torch.empty((num_rows, topk),
                          dtype=torch.int32,
                          device=KERNEL_DEVICE)
    topk_ids = torch.randint(0,
                             experts, (num_rows, topk),
                             dtype=torch.int32,
                             device=KERNEL_DEVICE)
    expert_map = torch.arange(
        experts, dtype=torch.int32,
        device=KERNEL_DEVICE) if has_expert_map else None
    torch.ops._moe_C.remap_hidden_states(
        hidden,
        None,
        remapped,
        None,
        expert_map,
        rows_per_expert,
        row_map,
        topk_ids,
        experts,
        experts,
        permuted_to_unpermuted_row=inverse_map)


def test_remap_hidden_states_ordered_rejects_expert_map():
    inverse_map = torch.empty((513 * 2, ),
                              dtype=torch.int32,
                              device=KERNEL_DEVICE)
    with pytest.raises(RuntimeError, match="not supported with expert_map"):
        _remap_with_inverse_map(513, True, inverse_map)


def test_remap_hidden_states_small_launch_leaves_inverse_map():
    # Below 2048 rows the ordered gather never runs, so the map is not filled.
    inverse_map = torch.full((2047 * 2, ),
                             1 << 30,
                             dtype=torch.int32,
                             device=KERNEL_DEVICE)
    _remap_with_inverse_map(2047, False, inverse_map)
    assert torch.all(inverse_map == 1 << 30).item()


@pytest.mark.parametrize("num_rows", [2, 513])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_remap_ignores_negative_expert_ids(num_rows, id_dtype):
    hidden_size = 128
    topk = 2
    hidden = torch.arange(num_rows * hidden_size,
                          dtype=torch.float32,
                          device=KERNEL_DEVICE).reshape(
                              num_rows, hidden_size).to(torch.bfloat16)
    map_storage = torch.tensor([0, 0, -1], dtype=torch.int32,
                               device=KERNEL_DEVICE)
    expert_map = map_storage[1:]
    assert expert_map.storage_offset() == 1
    assert (expert_map.untyped_storage().data_ptr() ==
            map_storage.untyped_storage().data_ptr())

    ids = torch.full((num_rows, topk), -1, dtype=id_dtype, device=KERNEL_DEVICE)
    ids[0] = torch.tensor([0, 1], dtype=id_dtype, device=KERNEL_DEVICE)

    remapped = torch.empty((num_rows * topk, hidden_size),
                           dtype=hidden.dtype,
                           device=KERNEL_DEVICE)
    counts = torch.zeros(1, dtype=torch.int32, device=KERNEL_DEVICE)
    mapping = torch.empty((num_rows, topk),
                          dtype=torch.int32,
                          device=KERNEL_DEVICE)

    torch.ops._moe_C.remap_hidden_states(hidden, None, remapped, None,
                                         expert_map, counts, mapping, ids, 2,
                                         1)

    assert counts.cpu().tolist() == [1]
    assert mapping[0].cpu().tolist() == [0, -1]
    assert torch.all(mapping[1:] == -1).item()
    torch.testing.assert_close(remapped[0].cpu(), hidden[0].cpu(), rtol=0,
                               atol=0)


@pytest.mark.parametrize("num_rows", [262144])
@pytest.mark.parametrize("hidden_size", [2048])
@pytest.mark.parametrize("total_experts_num", [128])
@pytest.mark.parametrize("topk", [8])
@pytest.mark.parametrize("has_expert_map", [False])
@pytest.mark.parametrize("recipe",
                         ["bf16", "fp16", "mxfp8", "mxfp4", "fp8block"])
def test_remap_hidden_states_overflow(num_rows, hidden_size, total_experts_num,
                                      topk, has_expert_map, recipe):
    seed_everything(7)

    data_dtype, scale_dtype = RECIPE_TO_DTYPE.get(recipe, (None, None))

    if has_expert_map:
        local_experts_num = total_experts_num // 2
    else:
        local_experts_num = total_experts_num

    if data_dtype in [torch.bfloat16, torch.float16]:
        hidden_states = torch.randn((num_rows, hidden_size),
                                    dtype=data_dtype,
                                    device=DEVICE)
        scales = None
    elif data_dtype is torch.float8_e4m3fn:
        hidden_states_fp32 = torch.randn((num_rows, hidden_size),
                                         dtype=torch.float32,
                                         device=DEVICE)
        hidden_states = hidden_states_fp32.to(torch.float8_e4m3fn)
        if recipe == "fp8block":
            block_k = 128
            scales = torch.randn((num_rows, hidden_size // block_k),
                                 device=DEVICE,
                                 dtype=torch.float32)
        elif recipe == "mxfp8":
            block_k = 16
            scales = torch.randint(1,
                                   256, (num_rows, hidden_size // block_k),
                                   device=DEVICE,
                                   dtype=torch.uint8).view(
                                       torch.float8_e8m0fnu)
    elif data_dtype is torch.float4_e2m1fn_x2:
        block_k = 16  # two input elem in a 8bit
        hidden_states_fp32 = torch.randn((num_rows, hidden_size // 2),
                                         dtype=torch.float32,
                                         device=DEVICE)
        hidden_states = hidden_states_fp32.to(torch.uint8).view(
            torch.float4_e2m1fn_x2)
        scales = torch.randint(1,
                               256, (num_rows, hidden_size // 2 // block_k),
                               device=DEVICE,
                               dtype=torch.uint8).view(torch.float8_e8m0fnu)

    remapped_hidden_states = torch.empty_like(hidden_states).repeat_interleave(
        topk, dim=0)
    remapped_scales = None
    if scale_dtype is not None:
        remapped_scales = torch.empty_like(scales).repeat_interleave(topk,
                                                                     dim=0)
    rows_per_expert = torch.zeros((local_experts_num),
                                            dtype=torch.int32,
                                            device=DEVICE)
    unpermuted_row_to_permuted_row = torch.empty((num_rows, topk),
                                                 dtype=torch.int32,
                                                 device=DEVICE)

    expert_map = None
    if has_expert_map:
        expert_map = torch.full((total_experts_num, ),
                                -1,
                                dtype=torch.int64,
                                device=DEVICE)
        expert_map[torch.randperm(
            total_experts_num,
            device=DEVICE)[:local_experts_num]] = torch.randperm(
                local_experts_num, device=DEVICE)
        expert_map = expert_map.to(torch.int32)

    scores = torch.randn((num_rows, total_experts_num),
                         device=DEVICE,
                         dtype=torch.float32)
    _, topk_ids = torch.topk(scores, k=topk, dim=-1, sorted=False)
    topk_ids = topk_ids.to(torch.int32)

    output_k = _to_kernel(remapped_hidden_states)
    output_scales_k = _to_kernel(remapped_scales)
    counts_k = _to_kernel(rows_per_expert)
    mapping_k = _to_kernel(unpermuted_row_to_permuted_row)
    torch.ops._moe_C.remap_hidden_states(
        _to_kernel(hidden_states), _to_kernel(scales), output_k,
        output_scales_k, _to_kernel(expert_map), counts_k, mapping_k,
        _to_kernel(topk_ids), total_experts_num, local_experts_num)

    mapping = mapping_k.to(DEVICE).to(torch.int64)
    local_ids = expert_map[topk_ids] if expert_map is not None else topk_ids
    valid = local_ids >= 0
    counts = torch.bincount(local_ids[valid], minlength=local_experts_num)
    torch.testing.assert_close(counts_k.to(DEVICE).to(torch.int64), counts)
    assert torch.all(mapping[~valid] == -1)
    torch.testing.assert_close(
        mapping[valid].sort().values,
        torch.arange(int(counts.sum()), device=DEVICE))
    prefix = torch.cat(
        [torch.zeros(1, dtype=torch.int64, device=DEVICE),
         counts.cumsum(0)])
    assert torch.all(mapping[valid] >= prefix[local_ids[valid]])
    assert torch.all(mapping[valid] < prefix[local_ids[valid] + 1])

    # Reuse the allocated reference-device outputs for the checks.
    remapped_hidden_states.view(torch.uint8).copy_(output_k.view(torch.uint8))
    if scales is not None:
        remapped_scales.view(torch.uint8).copy_(
            output_scales_k.view(torch.uint8))
    # Check every copied byte in bounded chunks, including packed/scale dtypes.
    # Avoid materializing another full num_rows * topk reference tensor.
    for start in range(0, num_rows, 1024):
        end = min(start + 1024, num_rows)
        mask = valid[start:end].flatten()
        destinations = mapping[start:end].flatten()[mask]
        actual = remapped_hidden_states.view(torch.uint8).index_select(
            0, destinations)
        expected = hidden_states[start:end].view(torch.uint8).repeat_interleave(
            topk, dim=0)[mask]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if scales is not None:
            actual = remapped_scales.view(torch.uint8).index_select(
                0, destinations)
            expected = scales[start:end].view(torch.uint8).repeat_interleave(
                topk, dim=0)[mask]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def ref_init_expert_map(expert_map, local_experts_num, ep_rank, ep_size):
    expert_map_tmp = torch.full((local_experts_num * ep_size, ),
                                -1,
                                dtype=torch.int32,
                                device=DEVICE)

    expert_map_tmp[ep_rank * local_experts_num:ep_rank * local_experts_num +
                   local_experts_num] = torch.arange(local_experts_num,
                                                     device=DEVICE,
                                                     dtype=torch.int32)

    expert_map.copy_(expert_map_tmp)


@pytest.mark.parametrize("local_experts_num", LOCAL_EXPERTS_NUM)
@pytest.mark.parametrize("ep_rank", EP_RANK)
@pytest.mark.parametrize("ep_size", EP_SIZE)
def test_init_expert_map(local_experts_num, ep_rank, ep_size):
    seed_everything(7)

    expert_map = torch.empty((local_experts_num * ep_size),
                             dtype=torch.int32,
                             device=DEVICE)
    ref_expert_map = expert_map.clone()

    ref_init_expert_map(ref_expert_map, local_experts_num, ep_rank, ep_size)
    expert_map_kernel = _to_kernel(expert_map)
    torch.ops._moe_C.init_expert_map(expert_map_kernel, local_experts_num, 
                                     ep_rank, ep_size)
    expert_map.copy_(expert_map_kernel.to(DEVICE))

    torch.testing.assert_close(expert_map, ref_expert_map, rtol=0, atol=0)


@pytest.mark.parametrize("num_rows", [1, 32, 257])
@pytest.mark.parametrize("hidden_size", [128, 2048])
@pytest.mark.parametrize("total_experts_num", [8, 128])
@pytest.mark.parametrize("topk", [1, 8])
def test_remap_hidden_states_mn_major_padded(num_rows, hidden_size,
                                             total_experts_num, topk):
    """remap_hidden_states can emit the activation scales straight into the
    per-expert MN-major, M-padded-to-4 surface that the mxfp grouped-GEMM
    mainloop indexes, and publishes the per-expert prefix descriptor that lets
    the gemm2 activation quant kernel write the same layout directly."""
    seed_everything(7)

    scale_k = hidden_size // 32
    hidden_states = torch.randint(0,
                                  256, (num_rows, hidden_size),
                                  dtype=torch.uint8,
                                  device=KERNEL_DEVICE).view(
                                      torch.float8_e4m3fn)
    scales = torch.randint(100,
                           140, (num_rows, scale_k),
                           dtype=torch.uint8,
                           device=KERNEL_DEVICE)
    topk_ids = torch.stack([
        torch.randperm(total_experts_num, device=KERNEL_DEVICE)[:topk]
        for _ in range(num_rows)
    ]).to(torch.int32)

    num_moe_inputs = num_rows * topk
    total_padded = num_moe_inputs + 3 * total_experts_num

    def _run(padded):
        rows = total_padded if padded else num_moe_inputs
        out_hs = torch.empty((num_moe_inputs, hidden_size),
                             dtype=hidden_states.dtype,
                             device=KERNEL_DEVICE)
        # Poisoned (0xFF = NaN): the kernel must write every byte of each
        # expert's block, including its M padding.
        out_s = torch.full((rows, scale_k),
                           0xFF,
                           dtype=torch.uint8,
                           device=KERNEL_DEVICE)
        rows_per_expert = torch.full((total_experts_num, ),
                                     -1,
                                     dtype=torch.int32,
                                     device=KERNEL_DEVICE)
        row_map = torch.empty((num_rows, topk),
                              dtype=torch.int32,
                              device=KERNEL_DEVICE)
        desc = torch.empty((2, total_experts_num + 1),
                           dtype=torch.int32,
                           device=KERNEL_DEVICE) if padded else None
        torch.ops._moe_C.remap_hidden_states(
            hidden_states=hidden_states,
            hidden_states_scales=scales.view(torch.float8_e8m0fnu),
            remapped_hidden_states=out_hs,
            remapped_hidden_states_scales=out_s.view(torch.float8_e8m0fnu),
            expert_map=None,
            rows_per_expert=rows_per_expert,
            unpermuted_row_to_permuted_row=row_map,
            topk_ids=topk_ids,
            total_experts_num=total_experts_num,
            local_experts_num=total_experts_num,
            expert_scale_desc=desc)
        return out_s, rows_per_expert, row_map, desc

    fused, rows_per_expert, row_map, desc = _run(True)

    # The descriptor rows must be the exclusive cumsums of rows and of
    # round_up_4(rows), each with the total appended.
    # The checks below index element-by-element in Python loops, so they stay
    # on the host regardless of REF_DEVICE.
    rpe = rows_per_expert.cpu()
    padded_rpe = (rpe + 3) & ~3
    zero = torch.zeros(1, dtype=torch.int32)
    torch.testing.assert_close(
        desc[0].cpu(), torch.cat([zero,
                                  torch.cumsum(rpe, 0, dtype=torch.int32)]))
    torch.testing.assert_close(
        desc[1].cpu(),
        torch.cat([zero, torch.cumsum(padded_rpe, 0, dtype=torch.int32)]))

    # The row order inside an expert is decided by atomics, so validate the
    # padded surface against the source rows through the emitted row map
    # rather than against a second (independently ordered) kernel run.
    fused_flat = fused.cpu().flatten()
    src = scales.cpu()
    row_map_c = row_map.cpu()
    row_prefix_c = desc[0].cpu()
    scale_prefix_c = desc[1].cpu()
    topk_ids_c = topk_ids.cpu()
    expected = torch.zeros_like(fused_flat)
    for r in range(num_rows):
        for i in range(topk):
            e = int(topk_ids_c[r, i])
            m_local = int(row_map_c[r, i]) - int(row_prefix_c[e])
            base = int(scale_prefix_c[e]) * scale_k
            ld = int(padded_rpe[e])
            idx = base + torch.arange(scale_k) * ld + m_local
            expected[idx] = src[r]
    # Only the per-expert blocks are written; the slack past the last block is
    # never read by the grouped GEMM.
    blocks = int(scale_prefix_c[-1]) * scale_k
    torch.testing.assert_close(fused_flat[:blocks],
                               expected[:blocks],
                               rtol=0,
                               atol=0)

    # ---- Non-padded (expert_scale_desc=None) path + reorder_mxfp_scales ----
    # A second run exercises the desc=None scale output (written row-major and
    # permuted by RemapHiddenStates, with ScaleRemap not launched) and the
    # standalone reorder_mxfp_scales op. Row placement inside an expert is
    # atomic-decided, so this run's order may differ from the padded run above;
    # validate each output against the source rows through *its own* row map
    # instead of comparing bytes across runs.
    plain, rpe2, row_map2, _ = _run(False)
    plain_c = plain.cpu()
    row_map2_c = row_map2.cpu()
    rpe2_c = rpe2.cpu()
    padded_rpe2 = (rpe2_c + 3) & ~3
    row_prefix2 = torch.cat([zero, torch.cumsum(rpe2_c, 0, dtype=torch.int32)])
    scale_prefix2 = torch.cat(
        [zero, torch.cumsum(padded_rpe2, 0, dtype=torch.int32)])

    # desc=None output is row-major permuted: source row r,i lands at row_map2.
    expected_plain = torch.zeros_like(plain_c)
    for r in range(num_rows):
        for i in range(topk):
            expected_plain[int(row_map2_c[r, i])] = src[r]
    torch.testing.assert_close(plain_c, expected_plain, rtol=0, atol=0)

    # reorder_mxfp_scales lifts that permuted surface into the padded MN-major
    # layout; check it against the source rows through the same run's row map.
    ref = torch.ops._moe_C.reorder_mxfp_scales(plain.view(torch.float8_e8m0fnu),
                                               rpe2, total_padded)
    ref_flat = ref.view(torch.uint8).cpu().flatten()
    expected_pad = torch.zeros_like(ref_flat)
    for r in range(num_rows):
        for i in range(topk):
            e = int(topk_ids_c[r, i])
            m_local = int(row_map2_c[r, i]) - int(row_prefix2[e])
            base = int(scale_prefix2[e]) * scale_k
            ld = int(padded_rpe2[e])
            idx = base + torch.arange(scale_k) * ld + m_local
            expected_pad[idx] = src[r]
    torch.testing.assert_close(ref_flat, expected_pad, rtol=0, atol=0)


@pytest.mark.parametrize("hidden_size", [128, 4224])
def test_remap_hidden_states_split_padded(hidden_size):
    # Existing padded cases use <=257 rows, so they miss the split inverse map.
    test_remap_hidden_states_mn_major_padded(513, hidden_size, 32, 8)


@pytest.mark.parametrize(
    "recipe,num_rows,hidden_bytes,topk,local_experts,total_experts,dead_ids",
    [
        # Few local scale bytes: the copy kernel finalizes the row mapping and
        # scatters the scales. 2560 bytes = whole 512-byte blocks, 1312 and
        # 224 leave a tail, 41 scale columns are not a multiple of 4.
        ("mxfp4", 600, 2560, 6, 12, 384, False),
        ("mxfp8", 1280, 1312, 10, 16, 512, True),
        ("mxfp8", 4000, 224, 8, 5, 160, False),
        ("mxfp4", 520, 64, 1, 2, 64, True),
        # Many local scale bytes: FinalizeRowMapping and ScaleRemap.
        ("mxfp4", 9000, 2560, 6, 12, 96, True),
    ])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_remap_hidden_states_expert_map_padded(recipe, num_rows, hidden_bytes,
                                               topk, local_experts,
                                               total_experts, dead_ids,
                                               ids_dtype):
    """Expert parallelism with the padded MN-major scale surface, on both
    sides of the scale-byte limit that selects who writes the scales."""
    seed_everything(11)
    dtype, scale_dtype = RECIPE_TO_DTYPE[recipe]
    # mxfp4 packs two values a byte: one scale per 16 bytes, mxfp8 per 32.
    scale_k = hidden_bytes // (16 if recipe == "mxfp4" else 32)
    hidden_states = torch.randint(0,
                                  256, (num_rows, hidden_bytes),
                                  dtype=torch.uint8,
                                  device=KERNEL_DEVICE)
    scales = torch.randint(100,
                           140, (num_rows, scale_k),
                           dtype=torch.uint8,
                           device=KERNEL_DEVICE)
    topk_ids = torch.rand((num_rows, total_experts),
                          device=KERNEL_DEVICE).argsort(dim=1)[:, :topk]
    topk_ids = topk_ids.contiguous()
    if dead_ids:
        # Routes that go to no expert (padding).
        topk_ids[torch.rand(topk_ids.shape, device=KERNEL_DEVICE) < 0.05] = -1
    topk_ids = topk_ids.to(ids_dtype)
    expert_map = torch.full((total_experts, ),
                            -1,
                            dtype=torch.int32,
                            device=KERNEL_DEVICE)
    expert_map[torch.randperm(
        total_experts, device=KERNEL_DEVICE)[:local_experts]] = torch.arange(
            local_experts, dtype=torch.int32, device=KERNEL_DEVICE)

    num_moe_inputs = num_rows * topk
    out_hs = torch.empty((num_moe_inputs, hidden_bytes),
                         dtype=torch.uint8,
                         device=KERNEL_DEVICE)
    # Poisoned: the kernel must write every byte of each expert's block,
    # including its M padding.
    out_s = torch.full((num_moe_inputs + 3 * local_experts, scale_k),
                       0xFF,
                       dtype=torch.uint8,
                       device=KERNEL_DEVICE)
    rows_per_expert = torch.full((local_experts, ),
                                 -1,
                                 dtype=torch.int32,
                                 device=KERNEL_DEVICE)
    row_map = torch.full((num_rows, topk),
                         -7,
                         dtype=torch.int32,
                         device=KERNEL_DEVICE)
    desc = torch.empty((2, local_experts + 1),
                       dtype=torch.int32,
                       device=KERNEL_DEVICE)
    torch.ops._moe_C.remap_hidden_states(
        hidden_states=hidden_states.view(dtype),
        hidden_states_scales=scales.view(scale_dtype),
        remapped_hidden_states=out_hs.view(dtype),
        remapped_hidden_states_scales=out_s.view(scale_dtype),
        expert_map=expert_map,
        rows_per_expert=rows_per_expert,
        unpermuted_row_to_permuted_row=row_map,
        topk_ids=topk_ids,
        total_experts_num=total_experts,
        local_experts_num=local_experts,
        expert_scale_desc=desc)

    ids = topk_ids.cpu().long()
    local = torch.where(ids >= 0,
                        expert_map.cpu().long()[ids.clamp(min=0)],
                        torch.full_like(ids, -1))
    live = local >= 0
    expert = local[live]
    rpe = torch.bincount(expert, minlength=local_experts)
    torch.testing.assert_close(rows_per_expert.cpu().long(), rpe)
    padded_rpe = (rpe + 3) & ~3
    zero = torch.zeros(1, dtype=torch.long)
    row_prefix = torch.cat([zero, torch.cumsum(rpe, 0)])
    scale_prefix = torch.cat([zero, torch.cumsum(padded_rpe, 0)])
    torch.testing.assert_close(desc[0].cpu().long(), row_prefix)
    torch.testing.assert_close(desc[1].cpu().long(), scale_prefix)

    # The row order inside an expert is decided by atomics: every local route
    # owns one row of its expert's block, other routes map to -1.
    rows = row_map.cpu().long()
    assert bool((rows[~live] == -1).all())
    dest = rows[live]
    assert bool(((dest >= row_prefix[expert]) &
                 (dest < row_prefix[expert + 1])).all())
    assert dest.unique().numel() == dest.numel()

    source = torch.nonzero(live)[:, 0]
    torch.testing.assert_close(out_hs.cpu()[dest],
                               hidden_states.cpu()[source],
                               rtol=0,
                               atol=0)

    index = ((scale_prefix[expert] * scale_k)[:, None] +
             torch.arange(scale_k)[None, :] * padded_rpe[expert][:, None] +
             (dest - row_prefix[expert])[:, None])
    blocks = int(scale_prefix[-1]) * scale_k
    expected = torch.zeros(blocks, dtype=torch.uint8)
    expected[index] = scales.cpu()[source]
    torch.testing.assert_close(out_s.cpu().flatten()[:blocks],
                               expected,
                               rtol=0,
                               atol=0)


@pytest.mark.parametrize("num_rows", [1, 51, 52, 257])
def test_qwen38_remap_local_count_boundary(num_rows):
    # Top-10 switches from one local-count kernel to global counting after
    # 512 token/expert pairs; exercise both sides with all 512 experts.
    test_remap_hidden_states_mn_major_padded(num_rows, 128, 512, 10)


def test_qwen38_remap_empty_outputs():
    hidden = torch.empty((0, 128), dtype=torch.float8_e4m3fn,
                         device=KERNEL_DEVICE)
    output = torch.empty_like(hidden)
    scales = torch.empty((0, 4), dtype=torch.float8_e8m0fnu,
                         device=KERNEL_DEVICE)
    output_scales = torch.empty((1536, 4), dtype=scales.dtype,
                                device=KERNEL_DEVICE)
    ids = torch.empty((0, 10), dtype=torch.int32, device=KERNEL_DEVICE)
    row_map = torch.empty_like(ids)
    counts = torch.full((512,), -1, dtype=torch.int32, device=KERNEL_DEVICE)
    desc = torch.full((2, 513), -1, dtype=torch.int32, device=KERNEL_DEVICE)
    torch.ops._moe_C.remap_hidden_states(
        hidden, scales, output, output_scales, None, counts, row_map, ids,
        512, 512, desc)
    torch.testing.assert_close(counts, torch.zeros_like(counts))
    torch.testing.assert_close(desc, torch.zeros_like(desc))


@pytest.mark.parametrize("num_rows,same_tokens", [(1, False), (4, True),
                                                  (4, False), (20, False),
                                                  (64, False), (600, False)])
@pytest.mark.parametrize("total_experts_num", [64, 512])
def test_remap_hidden_states_expert_plan(num_rows, same_tokens,
                                         total_experts_num):
    """remap writes the GEMMs' decode plan on every count path."""
    seed_everything(7)
    topk, hidden_size = 10, 256
    scale_k = hidden_size // 32
    hidden_states = torch.randint(0,
                                  256, (num_rows, hidden_size),
                                  dtype=torch.uint8,
                                  device=KERNEL_DEVICE).view(
                                      torch.float8_e4m3fn)
    scales = torch.randint(100,
                           140, (num_rows, scale_k),
                           dtype=torch.uint8,
                           device=KERNEL_DEVICE)
    first = torch.randperm(total_experts_num, device=KERNEL_DEVICE)[:topk]
    topk_ids = torch.stack([
        first if same_tokens else
        torch.randperm(total_experts_num, device=KERNEL_DEVICE)[:topk]
        for _ in range(num_rows)
    ]).to(torch.int32)
    num_moe_inputs = num_rows * topk
    out_hs = torch.empty((num_moe_inputs, hidden_size),
                         dtype=hidden_states.dtype,
                         device=KERNEL_DEVICE)
    out_s = torch.empty((num_moe_inputs + 3 * total_experts_num, scale_k),
                        dtype=torch.uint8,
                        device=KERNEL_DEVICE)
    rows_per_expert = torch.empty((total_experts_num, ),
                                  dtype=torch.int32,
                                  device=KERNEL_DEVICE)
    row_map = torch.empty((num_rows, topk),
                          dtype=torch.int32,
                          device=KERNEL_DEVICE)
    desc = torch.empty((2, total_experts_num + 1),
                       dtype=torch.int32,
                       device=KERNEL_DEVICE)
    plan = torch.full((4 * (total_experts_num + 1), ),
                      -7,
                      dtype=torch.int32,
                      device=KERNEL_DEVICE)
    torch.ops._moe_C.remap_hidden_states(
        hidden_states=hidden_states,
        hidden_states_scales=scales.view(torch.float8_e8m0fnu),
        remapped_hidden_states=out_hs,
        remapped_hidden_states_scales=out_s.view(torch.float8_e8m0fnu),
        expert_map=None,
        rows_per_expert=rows_per_expert,
        unpermuted_row_to_permuted_row=row_map,
        topk_ids=topk_ids,
        total_experts_num=total_experts_num,
        local_experts_num=total_experts_num,
        expert_scale_desc=desc,
        expert_plan=plan)
    rpe, d, p = rows_per_expert.cpu(), desc.cpu(), plan.cpu()
    live = torch.nonzero(rpe > 0).flatten()
    assert int(p[4 * total_experts_num]) == live.numel()
    assert int(p[4 * total_experts_num + 1]) == 0  # w2's tile counter
    ref = torch.stack([live, d[0][live], d[1][live], rpe[live]],
                      dim=1).to(torch.int32).flatten()
    torch.testing.assert_close(p[:4 * live.numel()], ref, rtol=0, atol=0)
