# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import vllm_xpu_kernels._moe_C  # noqa: F401
from tests.utils import REF_DEVICE, format_tc, seed_everything

DEVICE = REF_DEVICE
KERNEL_DEVICE = "xpu"


def _to_kernel(x):
    return None if x is None else x.to(KERNEL_DEVICE)
INPUT_LENGTHS = [1, 8, 1024, 8192]
HIDDEN_SIZE = [128, 1024, 8192]
NUM_EXPERTS = [16, 32, 128]
TOP_KS = [1, 3, 4, 6, 8, 12, 16]
EP_RANK = [0, 1, 2, 3]
EP_SIZE = [4]

#override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "input_len": [1],
        "hidden_size": [128],
        "num_experts": [16],
        "topk": [2],
        "ep_rank": [1],
        "dtype": [torch.bfloat16],
    },
}


def ref_moe_gather(output, moe_output, topk_weights,
                   unpermuted_row_to_permuted_row,
                   num_experts):
    input_len = output.shape[0]
    topk = topk_weights.shape[1]
    moe_indices = unpermuted_row_to_permuted_row.view(input_len, topk)

    selected_outputs = moe_output[
        moe_indices]  # (input_len, topk, hidden_size)
    mask = (moe_indices != -1).unsqueeze(-1)
    selected_outputs = selected_outputs * mask
    selected_outputs = selected_outputs.contiguous()

    selected_outputs_fp32 = selected_outputs.float()
    topk_weights_fp32 = topk_weights.float()
    output_fp32 = torch.einsum('ijk,ij->ik', selected_outputs_fp32,
                               topk_weights_fp32)
    output.copy_(output_fp32.to(output.dtype))


def _build_case(input_len, hidden_size, num_experts, topk, ep_rank,
                ep_size, dtype):
    num_experts_per_node = num_experts // ep_size
    expert_start_id = num_experts_per_node * ep_rank
    expert_end_id = expert_start_id + num_experts_per_node

    num_moe_inputs = input_len * topk

    moe_output = torch.randn((num_moe_inputs, hidden_size),
                             dtype=dtype,
                             device=DEVICE)

    scores = torch.randn((input_len, num_experts),
                         device=DEVICE,
                         dtype=torch.float32)
    expert_scores, expert_indices = torch.topk(scores,
                                               k=topk,
                                               dim=-1,
                                               sorted=False)

    expert_row_counts = torch.bincount(expert_indices.flatten(),
                                       minlength=num_experts)
    expert_row_counts = expert_row_counts[expert_start_id:expert_end_id]
    expert_cumsum = torch.cumsum(expert_row_counts, dim=0)

    permuted_row_to_unpermuted_row = torch.randperm((input_len * topk),
                                                    dtype=torch.int32,
                                                    device=DEVICE)
    unpermuted_row_to_permuted_row = torch.argsort(
        permuted_row_to_unpermuted_row).to(torch.int32)
    unpermuted_row_to_permuted_row[unpermuted_row_to_permuted_row >=
                                   expert_cumsum[-1]] = -1

    return (moe_output, expert_scores, unpermuted_row_to_permuted_row,
            num_experts_per_node)


@pytest.mark.parametrize("input_len", INPUT_LENGTHS)
@pytest.mark.parametrize("hidden_size", HIDDEN_SIZE)
@pytest.mark.parametrize("num_experts", NUM_EXPERTS)
@pytest.mark.parametrize("topk", TOP_KS)
@pytest.mark.parametrize("ep_rank", EP_RANK)
@pytest.mark.parametrize("ep_size", EP_SIZE)
@pytest.mark.parametrize("dtype",
                         [torch.bfloat16, torch.float16, torch.float32],
                         ids=format_tc)
def test_moe_gather(input_len, hidden_size, num_experts, topk, ep_rank,
                    ep_size, dtype):
    seed_everything(7)

    (moe_output, expert_scores, unpermuted_row_to_permuted_row,
     num_experts_per_node) = _build_case(input_len, hidden_size, num_experts,
                                         topk, ep_rank, ep_size, dtype)

    output = torch.empty((input_len, hidden_size), device=DEVICE, dtype=dtype)
    output_kernel = output.to(KERNEL_DEVICE)
    torch.ops._moe_C.moe_gather(output_kernel, _to_kernel(moe_output),
                                _to_kernel(expert_scores),
                                _to_kernel(unpermuted_row_to_permuted_row),
                                num_experts_per_node)
    output = output_kernel.to(DEVICE)

    ref_output = torch.empty((input_len, hidden_size),
                             device=DEVICE,
                             dtype=dtype)
    ref_moe_gather(ref_output, moe_output, expert_scores,
                   unpermuted_row_to_permuted_row,
                   num_experts_per_node)
    torch.testing.assert_close(output, ref_output, rtol=1e-2, atol=1e-2)


# Launches whose default swizzle row count (tokens // 124) puts the stride
# between token runs on a whole memory channel period of the 20 channel part,
# or on half of one: there the gather steps the row count down, which leaves
# more than one matrix row of tokens in place after the swizzled ones.
@pytest.mark.parametrize("input_len,hidden_size", [(4000, 5120), (2560, 4096),
                                                   (9000, 2304)])
@pytest.mark.parametrize("topk", [1, 6])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32],
                         ids=format_tc)
def test_moe_gather_swizzle_row_step(input_len, hidden_size, topk, dtype):
    seed_everything(7)

    (moe_output, expert_scores, unpermuted_row_to_permuted_row,
     num_experts_per_node) = _build_case(input_len, hidden_size, 32, topk, 1,
                                         4, dtype)

    output_kernel = torch.empty((input_len, hidden_size),
                                device=KERNEL_DEVICE,
                                dtype=dtype)
    torch.ops._moe_C.moe_gather(output_kernel, _to_kernel(moe_output),
                                _to_kernel(expert_scores),
                                _to_kernel(unpermuted_row_to_permuted_row),
                                num_experts_per_node)

    ref_output = torch.empty((input_len, hidden_size),
                             device=DEVICE,
                             dtype=dtype)
    ref_moe_gather(ref_output, moe_output, expert_scores,
                   unpermuted_row_to_permuted_row,
                   num_experts_per_node)
    torch.testing.assert_close(output_kernel.to(DEVICE),
                               ref_output,
                               rtol=1e-2,
                               atol=1e-2)


PAD_ELEMS = [1, 8, 64]


@pytest.mark.parametrize("pad", PAD_ELEMS)
@pytest.mark.parametrize("hidden_size", [1024, 2048])
@pytest.mark.parametrize("dtype",
                         [torch.bfloat16, torch.float16, torch.float32],
                         ids=format_tc)
def test_moe_gather_padded_src_stride(pad, hidden_size, dtype):
    seed_everything(7)

    input_len, num_experts, topk, ep_rank, ep_size = 64, 32, 4, 1, 4
    (moe_output, expert_scores, unpermuted_row_to_permuted_row,
     num_experts_per_node) = _build_case(input_len, hidden_size, num_experts,
                                         topk, ep_rank, ep_size, dtype)

    # The pitch has to be built on the device: transferring a padded CPU view
    # would silently repack it into a contiguous tensor and test nothing.
    pitch = hidden_size + pad
    storage = torch.empty((moe_output.shape[0], pitch),
                          dtype=dtype,
                          device=KERNEL_DEVICE)
    storage.fill_(float("nan"))
    padded = storage[:, :hidden_size]
    padded.copy_(moe_output)
    assert padded.stride() == (pitch, 1)

    output_kernel = torch.empty((input_len, hidden_size),
                                device=KERNEL_DEVICE,
                                dtype=dtype)
    torch.ops._moe_C.moe_gather(output_kernel, padded,
                                _to_kernel(expert_scores),
                                _to_kernel(unpermuted_row_to_permuted_row),
                                num_experts_per_node)

    ref_output = torch.empty((input_len, hidden_size),
                             device=DEVICE,
                             dtype=dtype)
    ref_moe_gather(ref_output, moe_output, expert_scores,
                   unpermuted_row_to_permuted_row, num_experts_per_node)
    torch.testing.assert_close(output_kernel.to(DEVICE),
                               ref_output,
                               rtol=1e-2,
                               atol=1e-2)


def _valid_kernel_args(input_len=8, hidden_size=128, topk=4,
                       dtype=torch.bfloat16):
    num_moe_inputs = input_len * topk
    return {
        "output":
        torch.empty((input_len, hidden_size),
                    dtype=dtype,
                    device=KERNEL_DEVICE),
        "moe_output":
        torch.randn((num_moe_inputs, hidden_size),
                    dtype=dtype,
                    device=KERNEL_DEVICE),
        "topk_weights":
        torch.randn((input_len, topk),
                    dtype=torch.float32,
                    device=KERNEL_DEVICE),
        "row_map":
        torch.arange(num_moe_inputs,
                     dtype=torch.int32,
                     device=KERNEL_DEVICE),
        "num_experts_per_node":
        8,
    }


def _call(args):
    torch.ops._moe_C.moe_gather(args["output"], args["moe_output"],
                                args["topk_weights"], args["row_map"],
                                args["num_experts_per_node"])


def test_moe_gather_accepts_valid_layout():
    seed_everything(7)
    _call(_valid_kernel_args())


def test_moe_gather_rejects_non_contiguous_output():
    seed_everything(7)
    args = _valid_kernel_args()
    args["output"] = torch.empty((8, 256),
                                 dtype=torch.bfloat16,
                                 device=KERNEL_DEVICE)[:, :128]
    assert not args["output"].is_contiguous()
    with pytest.raises(RuntimeError, match="output must be contiguous"):
        _call(args)


def test_moe_gather_rejects_strided_hidden_dim():
    seed_everything(7)
    args = _valid_kernel_args()
    args["moe_output"] = torch.randn((128, 32),
                                     dtype=torch.bfloat16,
                                     device=KERNEL_DEVICE).t()
    assert args["moe_output"].stride(-1) != 1
    with pytest.raises(RuntimeError,
                       match="unit-stride along the hidden dimension"):
        _call(args)


def test_moe_gather_rejects_row_stride_below_hidden_size():
    seed_everything(7)
    args = _valid_kernel_args()
    storage = torch.randn((33, 128), dtype=torch.bfloat16,
                          device=KERNEL_DEVICE)
    args["moe_output"] = storage.as_strided((32, 128), (127, 1))
    assert args["moe_output"].stride(-2) < args["moe_output"].shape[-1]
    with pytest.raises(RuntimeError, match="smaller than hidden_size"):
        _call(args)


def _inverse_row_map(unpermuted_row_to_permuted_row, topk):
    # Dead routes (-1) own no permuted row; their entries stay -1, as remap
    # leaves them.
    rows = unpermuted_row_to_permuted_row.flatten()
    live = rows >= 0
    permuted_to_unpermuted_row = torch.full_like(rows, -1)
    tokens = torch.arange(rows.numel(), dtype=torch.int32,
                          device=rows.device) // topk
    permuted_to_unpermuted_row[rows[live].long()] = tokens[live]
    return permuted_to_unpermuted_row


# The ordered gather takes at least 2048 tokens of more than 4096 elements.
@pytest.mark.parametrize("input_len", [2048, 2051])
@pytest.mark.parametrize("hidden_size", [5120, 8192])
@pytest.mark.parametrize("topk", [1, 8, 10])
@pytest.mark.parametrize("dtype",
                         [torch.bfloat16, torch.float16, torch.float32],
                         ids=format_tc)
def test_moe_gather_ordered(input_len, hidden_size, topk, dtype):
    seed_everything(7)
    (moe_output, expert_scores, unpermuted_row_to_permuted_row,
     num_experts_per_node) = _build_case(input_len, hidden_size, 128, topk, 0,
                                         1, dtype)
    assert torch.all(unpermuted_row_to_permuted_row >= 0)
    permuted_to_unpermuted_row = _inverse_row_map(
        unpermuted_row_to_permuted_row, topk)

    output_kernel = torch.empty((input_len, hidden_size),
                                device=KERNEL_DEVICE,
                                dtype=dtype)
    torch.ops._moe_C.moe_gather(output_kernel, _to_kernel(moe_output),
                                _to_kernel(expert_scores),
                                _to_kernel(unpermuted_row_to_permuted_row),
                                num_experts_per_node,
                                _to_kernel(permuted_to_unpermuted_row))

    ref_output = torch.empty((input_len, hidden_size),
                             device=DEVICE,
                             dtype=dtype)
    ref_moe_gather(ref_output, moe_output, expert_scores,
                   unpermuted_row_to_permuted_row, num_experts_per_node)
    torch.testing.assert_close(output_kernel.to(DEVICE),
                               ref_output,
                               rtol=1e-2,
                               atol=1e-2)


# Padding tokens (every topk id -1) own no permuted row; the ordered kernel
# must still zero their output rows.
@pytest.mark.parametrize("hidden_size", [5120, 8192])
def test_moe_gather_ordered_zeroes_unrouted_tokens(hidden_size):
    seed_everything(7)
    input_len, topk, dtype = 2048, 8, torch.bfloat16
    (moe_output, expert_scores, unpermuted_row_to_permuted_row,
     num_experts_per_node) = _build_case(input_len, hidden_size, 128, topk, 0,
                                         1, dtype)
    row_map = unpermuted_row_to_permuted_row.view(input_len, topk).clone()
    row_map[::3] = -1
    row_map[1::5, -1] = -1
    row_map = row_map.flatten()
    permuted_to_unpermuted_row = _inverse_row_map(row_map, topk)

    output_kernel = torch.full((input_len, hidden_size),
                               7.0,
                               device=KERNEL_DEVICE,
                               dtype=dtype)
    torch.ops._moe_C.moe_gather(output_kernel, _to_kernel(moe_output),
                                _to_kernel(expert_scores),
                                _to_kernel(row_map), num_experts_per_node,
                                _to_kernel(permuted_to_unpermuted_row))

    ref_output = torch.empty((input_len, hidden_size),
                             device=DEVICE,
                             dtype=dtype)
    ref_moe_gather(ref_output, moe_output, expert_scores, row_map,
                   num_experts_per_node)
    output = output_kernel.to(DEVICE)
    assert torch.all(output[::3] == 0)
    torch.testing.assert_close(output, ref_output, rtol=1e-2, atol=1e-2)


# Below the ordered gate the map is not read: a wrong one leaves the output
# correct.
@pytest.mark.parametrize("input_len,hidden_size", [(2047, 8192), (2048, 4096)])
def test_moe_gather_ignores_inverse_map_below_gate(input_len, hidden_size):
    seed_everything(7)
    topk, dtype = 8, torch.bfloat16
    (moe_output, expert_scores, unpermuted_row_to_permuted_row,
     num_experts_per_node) = _build_case(input_len, hidden_size, 128, topk, 0,
                                         1, dtype)
    wrong_map = torch.zeros(input_len * topk,
                            dtype=torch.int32,
                            device=KERNEL_DEVICE)
    output_kernel = torch.empty((input_len, hidden_size),
                                device=KERNEL_DEVICE,
                                dtype=dtype)
    torch.ops._moe_C.moe_gather(output_kernel, _to_kernel(moe_output),
                                _to_kernel(expert_scores),
                                _to_kernel(unpermuted_row_to_permuted_row),
                                num_experts_per_node, wrong_map)
    ref_output = torch.empty((input_len, hidden_size),
                             device=DEVICE,
                             dtype=dtype)
    ref_moe_gather(ref_output, moe_output, expert_scores,
                   unpermuted_row_to_permuted_row, num_experts_per_node)
    torch.testing.assert_close(output_kernel.to(DEVICE),
                               ref_output,
                               rtol=1e-2,
                               atol=1e-2)


def test_moe_gather_rejects_bad_inverse_map():
    seed_everything(7)
    args = _valid_kernel_args()
    bad_map = torch.zeros(args["row_map"].numel() - 1,
                          dtype=torch.int32,
                          device=KERNEL_DEVICE)
    with pytest.raises(RuntimeError, match="permuted_to_unpermuted_row must"):
        torch.ops._moe_C.moe_gather(args["output"], args["moe_output"],
                                    args["topk_weights"], args["row_map"],
                                    args["num_experts_per_node"], bad_map)
