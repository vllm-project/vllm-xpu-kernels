# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from typing import Optional

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.utils import format_tc, run_with_xpu_graph
from vllm_xpu_kernels.flash_attn_interface import flash_attn_varlen_func

NUM_HEADS = [(8, 2)]
HEAD_SIZES = [64, 80, 128, 256, 512]
BLOCK_SIZES = [16, 64, 512]
DTYPES = [torch.half, torch.bfloat16]
QDTYPES = [None]
NUM_BLOCKS = [2048]
SOFT_CAPS = [None]
SLIDING_WINDOWS = [(-1, 127), (127, -1), (64, 64), (-1, -1)]
SINK = [False, True]
CASUAL = [False, True]
PAGED = [False, True]
FP8KV = [torch.float8_e4m3fn, None]
# Cross-layer tests model the offloading KV connector's uniform cache layout,
# where each layer view has a larger physical page stride.
NUM_LAYERS = [2, 16]

# Local-mask kernels serving bidir_range; causal runs as an unbounded window.
# head_size=192 covers subgroup tiles with fewer query rows than lanes.
BIDIR_KERNELS = [
    pytest.param(64, (-1, -1), False, id="h64-causal"),
    pytest.param(128, (-1, -1), False, id="h128-causal"),
    pytest.param(128, (127, 0), False, id="h128-window"),
    pytest.param(128, (127, 0), True, id="h128-window-clamp"),
    pytest.param(192, (-1, -1), False, id="h192-causal"),
    pytest.param(256, (-1, -1), False, id="h256-causal"),
    pytest.param(256, (127, 0), False, id="h256-window"),
    pytest.param(256, (127, 0), True, id="h256-window-clamp"),
]

# Per sequence: (query_len, kv_len, inclusive [start, end] key ranges).
BIDIR_CASES = [
    pytest.param([(700, 700, [(100, 355)])], id="one-image"),
    # The last range runs past kv_len, like an image split across chunks.
    pytest.param([(300, 1000, [(10, 200), (750, 900), (950, 1100)])],
                 id="context"),
    pytest.param([(600, 600, [(0, 255), (300, 330), (331, 400)]),
                  (513, 513, []), (1, 900, [(5, 300)]), (1, 600, [(100, 599)]),
                  (450, 450, [(200, 449)])],
                 id="mixed"),
    pytest.param([(4, 40, [(37, 39)]), (4, 50, []), (4, 60, [(54, 57)])],
                 id="uniform-qlen"),
]


def ref_paged_attn(query: torch.Tensor,
                   key_cache: torch.Tensor,
                   value_cache: torch.Tensor,
                   query_lens: list[int],
                   kv_lens: list[int],
                   block_tables: torch.Tensor,
                   scale: float,
                   window_size_left: Optional[int] = None,
                   window_size_right: Optional[int] = None,
                   soft_cap: Optional[float] = None,
                   is_paged: Optional[bool] = True,
                   casual: Optional[bool] = False,
                   sink: Optional[torch.Tensor] = None,
                   q_descale: Optional[torch.Tensor] = None,
                   k_descale: Optional[torch.Tensor] = None,
                   v_descale: Optional[torch.Tensor] = None,
                   is_fp8kv: bool = False,
                   is_fp8_query: bool = False,
                   dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    num_seqs = len(query_lens)
    block_tables = block_tables.cpu().numpy()
    if is_paged:
        _, block_size, num_kv_heads, head_size = key_cache.shape
        v_head_size = value_cache.shape[-1]
    else:
        _, num_kv_heads, head_size = key_cache.shape
        v_head_size = value_cache.shape[-1]
    out_dtype = dtype if is_fp8kv else value_cache.dtype

    # Compute in fp32 and round only the output. Rounding q * scale, the
    # dequantized K/V or P to bf16 costs up to ~3e-2 where P @ V cancels,
    # more than the kernel's own error.
    query = query.to(torch.float32)
    if is_fp8_query:
        query = query * q_descale

    outputs: list[torch.Tensor] = []
    start_idx = 0
    start_idx_kv = 0
    for i in range(num_seqs):
        query_len = query_lens[i]
        kv_len = kv_lens[i]
        q = query[start_idx:start_idx + query_len] * scale

        if is_paged:
            num_kv_blocks = (kv_len + block_size - 1) // block_size
            block_indices = block_tables[i, :num_kv_blocks]

            k = key_cache[block_indices].view(-1, num_kv_heads, head_size)
            k = k[:kv_len]
            v = value_cache[block_indices].view(-1, num_kv_heads, v_head_size)
            v = v[:kv_len]
        else:
            k = key_cache[start_idx_kv:start_idx_kv + kv_len]
            v = value_cache[start_idx_kv:start_idx_kv + kv_len]

        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1],
                                        dim=1).contiguous()
            v = torch.repeat_interleave(v, q.shape[1] // v.shape[1],
                                        dim=1).contiguous()

        k = k.to(torch.float32)
        v = v.to(torch.float32)
        if is_fp8kv:
            k = k * k_descale
            v = v * v_descale
        attn = torch.einsum("qhd,khd->hqk", q, k)
        empty_mask = torch.ones(query_len, kv_len)
        mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()
        if window_size_right > 0 or window_size_left > 0:
            if window_size_right < 0:
                window_size_right = max(kv_lens)
            if window_size_left < 0:
                window_size_left = max(kv_lens)

            mask_right = torch.triu(empty_mask,
                                    diagonal=kv_len - query_len +
                                    window_size_right + 1).bool()
            mask_left = torch.triu(empty_mask,
                                   diagonal=kv_len - query_len -
                                   window_size_left).bool().logical_not()
            mask_local = mask_right | mask_left
            attn.masked_fill_(mask_local, float("-inf"))
        if soft_cap is not None:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        if casual:
            attn.masked_fill_(mask, float("-inf"))
        if sink is not None:
            sink_expanded = sink.view(sink.size()[0], 1,
                                      1).expand(attn.size()[0],
                                                attn.size()[1], 1)
            attn = torch.cat([attn, sink_expanded], dim=-1)
        attn = torch.softmax(attn, dim=-1)
        if sink is not None:
            attn = attn[..., :-1]
        out = torch.einsum("hqk,khd->qhd", attn, v)

        outputs.append(out)
        start_idx += query_len
        start_idx_kv += kv_len

    return torch.cat(outputs, dim=0).to(out_dtype)


#override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "test_varlen_with_paged_kv": {
        "seq_lens": [[(1, 1328), (5, 18), (129, 463)]],
        "head_size": [64, 128],
        "num_heads": [(8, 2)],
        "num_blocks": [64],
        "window_size": [(-1, -1), (127, 127)],
        "is_paged": [True],
        "stride_pad": [0, 32]
    },
    "test_varlen_with_interleaved_paged_kv": {
        "seq_lens": [[(1, 1328), (5, 18), (129, 463)]],
        "head_size": [64, 128],
        "num_heads": [(8, 2)],
        "num_blocks": [64],
        "window_size": [(-1, -1), (127, 127)],
    },
    "test_decode_with_paged_kv": {
        "seq_lens": [[(1, 1025), (1, 523), (1, 37)]],
        "num_heads": [(8, 2)],
        "head_size": [64, 128],
        "num_blocks": [64],
        "window_size": [(-1, -1), (127, -1)],
    },
    "test_decode_with_paged_kv_mla": {
        "seq_lens": [[(1, 1025), (1, 523), (1, 37)]],
        "num_heads": [(8, 1)],
        "head_size_kv": [(192, 128)],
        "num_blocks": [2048],
    },
    "test_varlen_with_cross_layer_paged_kv": {
        "seq_lens": [[(1, 1328), (5, 18), (129, 463)]],
        "head_size": [64, 128],
        "num_heads": [(8, 2)],
        "num_blocks": [64],
        "window_size": [(-1, -1), (127, 127)],
        "num_layers": [2],
    },
    "test_varlen_paged_kv_large_surface_height": {
        "dtype": [torch.bfloat16],
        "is_casual": [False],
    },
    "test_decode_paged_kv_large_surface_height": {
        "dtype": [torch.bfloat16],
    },
    "test_decode_with_paged_kv_softmax_lse": {
        "seq_lens": [[(1, 523), (1, 37), (1, 2011)]],
        "num_heads": [(8, 2)],
        "head_size": [128],
        "block_size": [16, 64],
    },
    "test_varlen_with_paged_kv_softmax_lse": {
        "seq_lens": [[(17, 73), (130, 211)]],
        "head_size": [128],
        "block_size": [64],
        "extra": [(False, (-1, -1), False)],
    },
    "test_mixed_paged_kv_softmax_lse": {
        "extra": [(False, (-1, -1))],
    },
    "test_decode_with_cross_layer_paged_kv": {
        "seq_lens": [[(1, 1025), (1, 523), (1, 37)]],
        "num_heads": [(8, 2)],
        "head_size": [64, 128],
        "num_blocks": [64],
        "window_size": [(-1, -1), (127, -1)],
        "num_layers": [2],
    },
    "test_varlen_paged_bidir": {
        "head_size,window_size,clamp":
        [BIDIR_KERNELS[1], BIDIR_KERNELS[3], BIDIR_KERNELS[4]],
        "block_size": [64],
    },
    "test_varlen_bidir_fallback": {
        "window_size,clamp": [((127, 0), True)],
    },
}


@pytest.mark.parametrize("seq_lens", [[(1, 1328), (5, 18), (129, 463)]])
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("window_size", SLIDING_WINDOWS)
@pytest.mark.parametrize("dtype", DTYPES, ids=format_tc)
@pytest.mark.parametrize("soft_cap", SOFT_CAPS)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("fa_version", [2])
@pytest.mark.parametrize("q_dtype", QDTYPES, ids=format_tc)
@pytest.mark.parametrize("is_sink", SINK)
@pytest.mark.parametrize("is_casual", CASUAL)
@pytest.mark.parametrize("is_paged", PAGED)
@pytest.mark.parametrize("fp8_dtype", FP8KV, ids=format_tc)
@pytest.mark.parametrize("stride_pad", [0, 32])
@torch.inference_mode()
def test_varlen_with_paged_kv(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    window_size: tuple[int, int],
    dtype: torch.dtype,
    block_size: int,
    soft_cap: Optional[float],
    num_blocks: int,
    fa_version: int,
    q_dtype: Optional[torch.dtype],
    is_sink: bool,
    is_casual: bool,
    is_paged: bool,
    fp8_dtype: Optional[torch.dtype],
    stride_pad: int,
    nonpaged_gqa: bool = False,
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if block_size == 128 and num_blocks == 32768 and head_size >= 192:
        pytest.skip("skip test cases that may run out of Memory.")
    if stride_pad > 0 and fp8_dtype is not None:
        pytest.skip("non-contiguous Q/K/V with FP8 KV cache not tested")
    if stride_pad > 0 and q_dtype is not None:
        pytest.skip("non-contiguous Q/K/V with quantized query not tested")
    # if q_dtype is not None and (dtype != torch.bfloat16 or fa_version == 2):
    #     pytest.skip("Flash attention with quantized inputs is only "
    #                 "supported on version 3 with bfloat16 base type")
    torch.manual_seed(4242)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    if stride_pad > 0:
        padded_head = head_size + stride_pad
        query_padded = torch.randn(sum(query_lens),
                                   num_query_heads,
                                   padded_head,
                                   dtype=dtype)
        query_padded[:, :, :head_size] = query
        query = query_padded[:, :, :head_size]
        assert not query.is_contiguous()
        assert query.stride(-1) == 1
    if is_paged:
        key_cache = torch.randn(num_blocks,
                                block_size,
                                num_kv_heads,
                                head_size,
                                dtype=dtype)
    else:
        # Non-paged K/V has one head per query head unless nonpaged_gqa.
        kv_heads = num_kv_heads if nonpaged_gqa else num_query_heads
        key_cache = torch.randn(sum(kv_lens),
                                kv_heads,
                                head_size,
                                dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    if stride_pad > 0 and not is_paged:
        padded_head = head_size + stride_pad
        k_padded = torch.randn(*key_cache.shape[:-1],
                                padded_head,
                                dtype=dtype)
        k_padded[..., :head_size] = key_cache
        key_cache = k_padded[..., :head_size]
        v_padded = torch.randn(*value_cache.shape[:-1],
                                padded_head,
                                dtype=dtype)
        v_padded[..., :head_size] = value_cache
        value_cache = v_padded[..., :head_size]
        assert not key_cache.is_contiguous()
        assert not value_cache.is_contiguous()
        assert key_cache.stride(-1) == 1
        assert value_cache.stride(-1) == 1

    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    cu_kv_lens = torch.tensor([0] + kv_lens,
                              dtype=torch.int32).cumsum(dim=0,
                                                        dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (num_seqs, max_num_blocks_per_seq),
                                 dtype=torch.int32)
    sink = None
    if is_sink:
        sink = torch.randn(num_query_heads, dtype=dtype)

    maybe_quantized_query = query
    maybe_quantized_key_cache = key_cache
    maybe_quantized_value_cache = value_cache
    q_descale = None  #noqa: F841
    k_descale = None  #noqa: F841
    v_descale = None  #noqa: F841
    scale_shape = (num_seqs, num_kv_heads)
    is_fp8_query = q_dtype is not None
    if is_fp8_query:
        q_descale = (torch.abs(query).max() / 200).to(torch.float32)
        maybe_quantized_query = (query / q_descale).to(q_dtype)
    is_fp8kv = fp8_dtype is not None
    if is_fp8kv:
        k_descale = (torch.abs(key_cache).max() / 200).to(torch.float32)
        v_descale = (torch.abs(value_cache).max() / 200).to(torch.float32)
        maybe_quantized_key_cache = (key_cache / k_descale).to(fp8_dtype)
        maybe_quantized_value_cache = (value_cache / v_descale).to(fp8_dtype)

    if is_paged:
        output = flash_attn_varlen_func(maybe_quantized_query,
                                        maybe_quantized_key_cache,
                                        maybe_quantized_value_cache,
                                        max_query_len,
                                        cu_query_lens,
                                        max_kv_len,
                                        seqused_k=seq_k,
                                        q_descale=q_descale.expand(scale_shape)
                                        if q_descale is not None else None,
                                        k_descale=k_descale.expand(scale_shape)
                                        if k_descale is not None else None,
                                        v_descale=v_descale.expand(scale_shape)
                                        if v_descale is not None else None,
                                        softmax_scale=scale,
                                        causal=is_casual,
                                        block_table=block_tables,
                                        window_size=window_size,
                                        s_aux=sink)
    else:
        output = flash_attn_varlen_func(maybe_quantized_query,
                                        maybe_quantized_key_cache,
                                        maybe_quantized_value_cache,
                                        max_query_len,
                                        cu_query_lens,
                                        max_kv_len,
                                        cu_seqlens_k=cu_kv_lens,
                                        q_descale=q_descale.expand(scale_shape)
                                        if q_descale is not None else None,
                                        k_descale=k_descale.expand(scale_shape)
                                        if k_descale is not None else None,
                                        v_descale=v_descale.expand(scale_shape)
                                        if v_descale is not None else None,
                                        softmax_scale=scale,
                                        causal=is_casual,
                                        block_table=None,
                                        window_size=window_size,
                                        s_aux=sink)

    ref_output = ref_paged_attn(
        query=query.contiguous(),
        key_cache=maybe_quantized_key_cache.contiguous(),
        value_cache=maybe_quantized_value_cache.contiguous(),
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        casual=is_casual,
        is_paged=is_paged,
        sink=sink,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        is_fp8kv=is_fp8kv,
        is_fp8_query=is_fp8_query,
        dtype=dtype)
    atol, rtol = 2e-2, 1e-2
    if q_dtype is not None:
        atol, rtol = 1.5e-1, 1.5e-1
    if window_size[0] != -1 or window_size[1] != -1:
        atol, rtol = 1.5e-2, 1.5e-2
    if fp8_dtype is not None:
        atol, rtol = 1.5e-2, 1.5e-2
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol), \
        f"{torch.max(torch.abs(output - ref_output))}"
    torch.xpu.empty_cache()


@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("causal", [False, True])
@torch.inference_mode()
def test_varlen_with_paged_kv_head_size_72(block_size: int,
                                           causal: bool) -> None:
    """Validate head_size=72 through the padded head80 chunk policies."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(2026)

    seq_lens = [(1, 257), (3, 129), (5, 65)]
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads, num_kv_heads = (8, 2)
    head_size = 72
    dtype = torch.bfloat16
    num_blocks = 256
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=dtype)
    value_cache = torch.randn_like(key_cache)

    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)
    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (len(seq_lens), max_num_blocks_per_seq),
                                 dtype=torch.int32)

    output = flash_attn_varlen_func(query,
                                    key_cache,
                                    value_cache,
                                    max_query_len,
                                    cu_query_lens,
                                    max_kv_len,
                                    seqused_k=seq_k,
                                    softmax_scale=scale,
                                    causal=causal,
                                    block_table=block_tables,
                                    window_size=(-1, -1),
                                    s_aux=None)

    ref_output = ref_paged_attn(query=query,
                                key_cache=key_cache,
                                value_cache=value_cache,
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=causal,
                                is_paged=True,
                                sink=None,
                                window_size_left=-1,
                                window_size_right=-1,
                                dtype=dtype)

    max_diff = torch.max(torch.abs(output.float() - ref_output.float()))
    torch.testing.assert_close(output, ref_output, atol=2e-2, rtol=2e-2,
                               msg=f"max abs diff: {max_diff}")
    torch.xpu.empty_cache()


@pytest.mark.parametrize("seq_lens", [[(1, 1328), (5, 18), (129, 463)]])
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("window_size", SLIDING_WINDOWS)
@pytest.mark.parametrize("dtype", DTYPES, ids=format_tc)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("is_sink", SINK)
@pytest.mark.parametrize("is_casual", CASUAL)
@torch.inference_mode()
def test_varlen_with_interleaved_paged_kv(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    window_size: tuple[int, int],
    dtype: torch.dtype,
    block_size: int,
    num_blocks: int,
    is_sink: bool,
    is_casual: bool,
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if block_size == 128 and num_blocks == 32768 and head_size >= 192:
        pytest.skip("skip test cases that may run out of Memory.")

    torch.manual_seed(42)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)

    combined_kv = torch.randn(num_blocks,
                              2 * block_size,
                              num_kv_heads,
                              head_size,
                              dtype=dtype)
    key_cache = combined_kv[:, :block_size, :, :]
    value_cache = combined_kv[:, block_size:, :, :]

    assert key_cache.shape == value_cache.shape
    assert key_cache.stride(0) == 2 * block_size * num_kv_heads * head_size

    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (num_seqs, max_num_blocks_per_seq),
                                 dtype=torch.int32)
    sink = None
    if is_sink:
        sink = torch.randn(num_query_heads, dtype=dtype)

    output = flash_attn_varlen_func(query,
                                    key_cache,
                                    value_cache,
                                    max_query_len,
                                    cu_query_lens,
                                    max_kv_len,
                                    seqused_k=seq_k,
                                    softmax_scale=scale,
                                    causal=is_casual,
                                    block_table=block_tables,
                                    window_size=window_size,
                                    s_aux=sink)

    key_cache_ref = key_cache.contiguous()
    value_cache_ref = value_cache.contiguous()
    ref_output = ref_paged_attn(query=query,
                                key_cache=key_cache_ref,
                                value_cache=value_cache_ref,
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=is_casual,
                                is_paged=True,
                                sink=sink,
                                window_size_left=window_size[0],
                                window_size_right=window_size[1])

    atol, rtol = 1e-2, 1e-2
    if window_size[0] != -1 or window_size[1] != -1 or dtype == torch.bfloat16:
        atol, rtol = 1.5e-2, 1.5e-2
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol), \
        f"{torch.max(torch.abs(output - ref_output))}"
    torch.xpu.empty_cache()


@pytest.mark.parametrize("seq_lens",
                         [[(1, 523), (1, 37), (1, 2011)], [(1, 13000)]])
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", HEAD_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("dtype", DTYPES, ids=format_tc)
@pytest.mark.parametrize("soft_cap", SOFT_CAPS)
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@pytest.mark.parametrize("fa_version", [2])
@pytest.mark.parametrize("q_dtype", QDTYPES, ids=format_tc)
@pytest.mark.parametrize("is_sink", SINK)
@pytest.mark.parametrize("fp8_dtype", FP8KV, ids=format_tc)
@pytest.mark.parametrize("window_size", SLIDING_WINDOWS)
@torch.inference_mode()
def test_decode_with_paged_kv(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    block_size: int,
    soft_cap: Optional[float],
    num_blocks: int,
    fa_version: int,
    q_dtype: Optional[torch.dtype],
    is_sink: bool,
    fp8_dtype: Optional[torch.dtype],
    window_size: tuple[int, int],
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    # # FIXME: remove skip
    # if q_dtype is not None and (dtype != torch.bfloat16 or fa_version == 2):
    #     pytest.skip("Flash attention with quantized inputs is only "
    #                 "supported on version 3 with bfloat16 base type")
    # NOTE: head_size=512 + block_size>=128 was previously skipped because the
    # kv_tile=_128 decode policy + head_size=512 ShapePV exceeded SLM. The
    # _128 policy is no longer dispatched; all multiples of 64 use the
    # kv_tile=_64 policy (see paged_decode_utils.hpp::dispatch_by_page_size),
    # so SLM usage is independent of block_size for block_size>=64. The
    # head_size=512 case has been verified to pass for all BLOCK_SIZES.
    if num_heads == (16, 1) and head_size == 256:
        pytest.skip("skip test cases that may run out of SLM.")
    if block_size == 128 and num_blocks == 32768 and head_size >= 192:
        pytest.skip("skip test cases that may run out of Memory.")
    if is_sink and window_size != (-1, -1):
        pytest.skip("sink not supported with sliding window")
    if (window_size[0] != -1 or window_size[1] != -1) and (
            os.getenv("SKIP_HANG_KERNEL") == "1"):
        pytest.skip("skip local attn to avoid runtime hang on CI.")
    torch.manual_seed(42)
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)

    seq_k = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (num_seqs, max_num_blocks_per_seq),
                                 dtype=torch.int32)
    sink = None
    if is_sink:
        sink = torch.randn(num_query_heads, dtype=dtype)

    maybe_quantized_query = query
    maybe_quantized_key_cache = key_cache
    maybe_quantized_value_cache = value_cache
    q_descale = None  #noqa: F841
    k_descale = None  #noqa: F841
    v_descale = None  #noqa: F841
    scale_shape = (num_seqs, num_kv_heads)
    if q_dtype is not None:
        # QKV are drawn from N(0, 1): no need for a fp8 scaling factor
        maybe_quantized_query = query.to(q_dtype)
        maybe_quantized_key_cache = key_cache.to(q_dtype)
        maybe_quantized_value_cache = value_cache.to(q_dtype)

        scale_shape = (num_seqs, num_kv_heads)
        q_descale = torch.ones(scale_shape, dtype=torch.float32)  #noqa: F841
        k_descale = torch.ones(scale_shape, dtype=torch.float32)  #noqa: F841
        v_descale = torch.ones(scale_shape, dtype=torch.float32)  #noqa: F841
    is_fp8kv = False
    if fp8_dtype is not None:
        is_fp8kv = True
        k_descale = (torch.abs(key_cache).max() / 200).to(torch.float32)
        v_descale = (torch.abs(value_cache).max() / 200).to(torch.float32)
        maybe_quantized_key_cache = (key_cache / k_descale).to(fp8_dtype)
        maybe_quantized_value_cache = (value_cache / v_descale).to(fp8_dtype)

    output = flash_attn_varlen_func(maybe_quantized_query,
                                    maybe_quantized_key_cache,
                                    maybe_quantized_value_cache,
                                    max_query_len,
                                    cu_query_lens,
                                    max_kv_len,
                                    seqused_k=seq_k,
                                    softmax_scale=scale,
                                    causal=False,
                                    block_table=block_tables,
                                    k_descale=k_descale.expand(scale_shape)
                                    if k_descale is not None else None,
                                    v_descale=v_descale.expand(scale_shape)
                                    if v_descale is not None else None,
                                    window_size=window_size,
                                    s_aux=sink)

    ref_output = ref_paged_attn(query=query,
                                key_cache=maybe_quantized_key_cache,
                                value_cache=maybe_quantized_value_cache,
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=False,
                                is_paged=True,
                                sink=sink,
                                k_descale=k_descale,
                                v_descale=v_descale,
                                window_size_left=window_size[0],
                                window_size_right=window_size[1],
                                is_fp8kv=is_fp8kv,
                                dtype=dtype)
    atol, rtol = 1e-2, 1e-2
    if q_dtype is not None:
        atol, rtol = 1.5e-1, 1.5e-1
    if fp8_dtype is not None:
        atol, rtol = 1.5e-2, 1.5e-2
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol), \
        f"{torch.max(torch.abs(output - ref_output))}"
    torch.xpu.empty_cache()


# Head sizes whose per-head stride is not a multiple of 64 bytes (72/80 in
# half/bf16) give odd heads a misaligned block-2D surface base; the kernel
# re-aligns it (block_2d_align.hpp). Mixed kv_lens cover the single-split and
# split-K decode paths, num_heads (8, 2) covers odd Q heads and an odd KV head.
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("head_size", [72, 80])
@pytest.mark.parametrize("dtype", DTYPES, ids=format_tc)
@torch.inference_mode()
def test_decode_with_paged_kv_unaligned_head_size(block_size: int,
                                                  head_size: int,
                                                  dtype: torch.dtype) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(2026)

    kv_lens = [523, 37, 2011]
    query_lens = [1] * len(kv_lens)
    num_query_heads, num_kv_heads = (8, 2)
    num_blocks = 256
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)

    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)
    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (len(kv_lens), max_num_blocks_per_seq),
                                 dtype=torch.int32)

    output = flash_attn_varlen_func(query,
                                    key_cache,
                                    value_cache,
                                    max_query_len,
                                    cu_query_lens,
                                    max_kv_len,
                                    seqused_k=seq_k,
                                    softmax_scale=scale,
                                    causal=False,
                                    block_table=block_tables,
                                    window_size=(-1, -1),
                                    s_aux=None)

    ref_output = ref_paged_attn(query=query,
                                key_cache=key_cache,
                                value_cache=value_cache,
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=False,
                                is_paged=True,
                                sink=None,
                                window_size_left=-1,
                                window_size_right=-1,
                                dtype=dtype)

    max_diff = torch.max(torch.abs(output.float() - ref_output.float()))
    torch.testing.assert_close(output,
                               ref_output,
                               atol=1e-2,
                               rtol=1e-2,
                               msg=f"max abs diff: {max_diff}")
    torch.xpu.empty_cache()


# Large GQA / MQA ratios (num_heads_q / num_heads_kv > 16). The decode kernel
# tiles the packed GQA head-group across the grid's Q dimension, so ratios that
# exceed the qgroup tile size (8/16) are supported. Falcon-7B uses MQA with
# 71 query heads and a single KV head.
@pytest.mark.parametrize("seq_lens", [[(1, 523), (1, 37), (1, 211)],
                                      [(1, 13000)]])
@pytest.mark.parametrize("num_heads", [(71, 1), (16, 1), (17, 1)])
@pytest.mark.parametrize("head_size", [64])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("dtype", DTYPES, ids=format_tc)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("num_blocks", NUM_BLOCKS)
@torch.inference_mode()
def test_decode_large_gqa_ratio(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    block_size: int,
    causal: bool,
    num_blocks: int,
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(42)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    num_seqs = len(seq_lens)
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)
    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (num_seqs, max_num_blocks_per_seq),
                                 dtype=torch.int32)

    output = flash_attn_varlen_func(query,
                                    key_cache,
                                    value_cache,
                                    max_query_len,
                                    cu_query_lens,
                                    max_kv_len,
                                    seqused_k=seq_k,
                                    softmax_scale=scale,
                                    causal=causal,
                                    block_table=block_tables,
                                    window_size=(-1, -1))
    ref_output = ref_paged_attn(query=query,
                                key_cache=key_cache,
                                value_cache=value_cache,
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=causal,
                                is_paged=True,
                                window_size_left=-1,
                                window_size_right=-1,
                                dtype=dtype)
    atol, rtol = 1.5e-2, 1.5e-2
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol), \
        f"{torch.max(torch.abs(output - ref_output))}"
    torch.xpu.empty_cache()


@pytest.mark.parametrize("seq_lens",
                         [[(1, 523), (1, 37), (1, 2011)], [(1, 13000)]])
@pytest.mark.parametrize("num_heads", [(8, 2)])
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("num_blocks", [2048])
@pytest.mark.parametrize(
    "noncontig_mode",
    ["strided_rows", "permuted_heads", "sliced_buffer"],
)
@torch.inference_mode()
def test_decode_with_paged_kv_noncontiguous_q(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    block_size: int,
    num_blocks: int,
    noncontig_mode: str,
) -> None:
    """Paged decode with a non-contiguous query tensor.

    The kernel previously assumed Q was fully contiguous (it builds
    Q's strides via cute::make_cute_packed_stride). Only stride(-1)==1
    was checked at the API boundary, so callers passing non-contiguous Q
    views (slice with stride>1, permuted/transposed, slice of a wider
    buffer) silently read wrong memory. This test exercises the three
    common non-contiguous shapes and asserts kernel parity with the
    reference implementation.
    """
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(42)

    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads, num_kv_heads = num_heads
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5
    total_q = sum(query_lens)

    if noncontig_mode == "strided_rows":
        # Build a 2x-tall query buffer and take every other row. Resulting
        # stride(0) = 2 * num_query_heads * head_size, stride(-1) = 1.
        if total_q == 1:
            pytest.skip(
                "strided_rows requires >1 query tokens to be non-contiguous")
        big_q = torch.randn(total_q * 2,
                            num_query_heads,
                            head_size,
                            dtype=dtype)
        query_noncontig = big_q[::2]
    elif noncontig_mode == "permuted_heads":
        # Allocate as [total_q, head_size, num_query_heads] and permute the
        # last two dims. Logical shape is [total_q, num_query_heads,
        # head_size] but stride(1) == 1 and stride(-1) == head_size... so we
        # additionally make the last dim contiguous via a contiguous head_dim
        # by allocating [total_q, num_query_heads, head_size] then permuting
        # heads via an index_select-style stride trick.
        big_q = torch.randn(total_q,
                            num_query_heads * 2,
                            head_size,
                            dtype=dtype)
        # take every other head; stride(1) = 2 * head_size, stride(-1) = 1
        query_noncontig = big_q[:, ::2, :]
    else:
        # sliced_buffer: query is a slice of a wider head_size buffer
        big_q = torch.randn(total_q,
                            num_query_heads,
                            head_size * 2,
                            dtype=dtype)
        query_noncontig = big_q[..., :head_size]
        # stride(-1) is still 1, but stride(1) = 2*head_size (non-packed)
    assert not query_noncontig.is_contiguous(), (
        "test setup error: query must be non-contiguous")
    assert query_noncontig.stride(-1) == 1
    assert query_noncontig.shape == (total_q, num_query_heads, head_size)

    # Reference uses a contiguous copy with identical values.
    query_ref = query_noncontig.contiguous()

    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (num_seqs, max_num_blocks_per_seq),
                                 dtype=torch.int32)

    output = flash_attn_varlen_func(query_noncontig,
                                    key_cache,
                                    value_cache,
                                    max_query_len,
                                    cu_query_lens,
                                    max_kv_len,
                                    seqused_k=seq_k,
                                    softmax_scale=scale,
                                    causal=False,
                                    block_table=block_tables,
                                    window_size=(-1, -1))

    ref_output = ref_paged_attn(query=query_ref,
                                key_cache=key_cache,
                                value_cache=value_cache,
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=False,
                                is_paged=True,
                                window_size_left=-1,
                                window_size_right=-1,
                                dtype=dtype)
    atol, rtol = 1e-2, 1e-2
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol), \
        f"{torch.max(torch.abs(output - ref_output))}"
    torch.xpu.empty_cache()


def ref_softmax_lse(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    scale: float,
    casual: bool,
) -> torch.Tensor:
    """Compute the reference log-sum-exp of the scaled pre-softmax scores.

    Matches the LSE produced by the xe_2 chunk_prefill kernel:
        lse[q, h] = log( sum_k exp(scale * (Q[q, h] . K[k, h])) )
    with optional causal masking. This helper covers the non-paged global
    attention tests; ref_paged_softmax_lse covers paged/local/sink cases.
    Returns a tensor of shape [num_query_heads, sum(query_lens)] in float32.
    """
    num_query_heads = query.shape[1]
    lse_list: list[torch.Tensor] = []
    start_q = 0
    start_kv = 0
    for query_len, kv_len in zip(query_lens, kv_lens):
        q = query[start_q:start_q + query_len].float()
        k = key_cache[start_kv:start_kv + kv_len].float()
        # GQA: broadcast K heads to Q heads if needed
        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
        # [heads, query_len, kv_len]
        attn = torch.einsum("qhd,khd->hqk", q, k) * scale
        if casual:
            mask = torch.triu(
                torch.ones(query_len, kv_len, device=attn.device),
                diagonal=kv_len - query_len + 1,
            ).bool()
            attn.masked_fill_(mask, float("-inf"))
        # logsumexp over kv dim -> [heads, query_len]
        lse = torch.logsumexp(attn, dim=-1)
        assert lse.shape == (num_query_heads, query_len)
        lse_list.append(lse)
        start_q += query_len
        start_kv += kv_len
    return torch.cat(lse_list, dim=1)


# Non-paged softmax_lse remains limited to global attention without sinks.
# Causal is orthogonal. Keep the parameter grid small since the outer loop
# count multiplies with these.
#
# Note on seq_lens: the cases mix single-token (decode-style) sequences with
# multi-token prefill sequences that span more than one query row per tile.
# The kernel's LSE write recovers each work-item's true query-row coordinate
# from the softmax fragment layout, so every q-row of every tile must be
# populated (no zero rows). This exercises the full SoftmaxLSE=true template
# path (dispatch, epilogue, write-out) and validates the log-sum-exp math.
@pytest.mark.parametrize("seq_lens", [
    [(1, 1328), (1, 18), (1, 463), (1, 37)],
    [(17, 1328), (1, 18), (130, 463), (5, 37)],
    [(256, 256), (200, 463)],
])
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", [128, 192])
@pytest.mark.parametrize("dtype", DTYPES, ids=format_tc)
@pytest.mark.parametrize("is_casual", CASUAL)
@pytest.mark.parametrize("fa_version", [2])
@torch.inference_mode()
def test_varlen_with_softmax_lse(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    dtype: torch.dtype,
    is_casual: bool,
    fa_version: int,
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(4242)

    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads, num_kv_heads = num_heads
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    # Non-paged layout: key_cache uses num_query_heads (pre-GQA broadcast
    # done by caller in the non-paged path), matching test_varlen_with_paged_kv.
    key_cache = torch.randn(sum(kv_lens),
                            num_query_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)

    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    cu_kv_lens = torch.tensor([0] + kv_lens,
                              dtype=torch.int32).cumsum(dim=0,
                                                        dtype=torch.int32)

    out, softmax_lse = flash_attn_varlen_func(query,
                                              key_cache,
                                              value_cache,
                                              max_query_len,
                                              cu_query_lens,
                                              max_kv_len,
                                              cu_seqlens_k=cu_kv_lens,
                                              softmax_scale=scale,
                                              causal=is_casual,
                                              block_table=None,
                                              window_size=(-1, -1),
                                              return_softmax_lse=True)

    # Output shape matches ref, and LSE shape is [num_heads_q, total_seqlen_q]
    total_q = sum(query_lens)
    assert softmax_lse.shape == (num_query_heads, total_q), softmax_lse.shape
    assert softmax_lse.dtype == torch.float32

    # Reference output (reuses the existing helper).
    ref_output = ref_paged_attn(
        query=query.contiguous(),
        key_cache=key_cache.contiguous(),
        value_cache=value_cache.contiguous(),
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=torch.zeros((len(seq_lens), 1), dtype=torch.int32),
        scale=scale,
        casual=is_casual,
        is_paged=False,
        sink=None,
        window_size_left=-1,
        window_size_right=-1,
        dtype=dtype,
    )
    ref_lse = ref_softmax_lse(
        query=query.contiguous(),
        key_cache=key_cache.contiguous(),
        query_lens=query_lens,
        kv_lens=kv_lens,
        scale=scale,
        casual=is_casual,
    )

    atol, rtol = 2e-2, 1e-2
    torch.testing.assert_close(out, ref_output, atol=atol, rtol=rtol)
    # LSE is float32 and computed in log space — compare with a modest
    # tolerance that covers bf16 Q/K accumulation noise.
    torch.testing.assert_close(softmax_lse.float(),
                               ref_lse.float(),
                               atol=5e-2,
                               rtol=5e-2)
    torch.xpu.empty_cache()


def ref_paged_softmax_lse(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
    casual: bool,
    window_size: tuple[int, int] = (-1, -1),
    sink: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference LSE for paged prefill and mixed prefill/decode batches."""
    block_tables_np = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape
    num_query_heads = query.shape[1]
    window_size_left, window_size_right = window_size
    lse_list: list[torch.Tensor] = []
    start_q = 0

    for i, (query_len, kv_len) in enumerate(zip(query_lens, kv_lens)):
        q = query[start_q:start_q + query_len].float()
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables_np[i, :num_kv_blocks]
        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)
        k = k[:kv_len].float()
        if num_query_heads != num_kv_heads:
            k = torch.repeat_interleave(k,
                                        num_query_heads // num_kv_heads,
                                        dim=1)

        attn = torch.einsum("qhd,khd->hqk", q, k) * scale
        empty_mask = torch.ones(query_len, kv_len, device=attn.device)
        if window_size_left > 0 or window_size_right > 0:
            left = (max(kv_lens)
                    if window_size_left < 0 else window_size_left)
            right = (max(kv_lens)
                     if window_size_right < 0 else window_size_right)
            mask_right = torch.triu(
                empty_mask,
                diagonal=kv_len - query_len + right + 1).bool()
            mask_left = torch.triu(
                empty_mask,
                diagonal=kv_len - query_len - left).bool().logical_not()
            attn.masked_fill_(mask_right | mask_left, float("-inf"))
        if casual:
            causal_mask = torch.triu(
                empty_mask, diagonal=kv_len - query_len + 1).bool()
            attn.masked_fill_(causal_mask, float("-inf"))
        if sink is not None:
            sink_expanded = sink.float().view(-1, 1, 1).expand(
                num_query_heads, query_len, 1)
            attn = torch.cat([attn, sink_expanded], dim=-1)

        lse = torch.logsumexp(attn, dim=-1)
        assert lse.shape == (num_query_heads, query_len)
        lse_list.append(lse)
        start_q += query_len

    return torch.cat(lse_list, dim=1)


@pytest.mark.parametrize("seq_lens", [[(17, 73), (130, 211)]])
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize(
    "extra",
    [
        pytest.param((False, (-1, -1), False), id="global"),
        pytest.param((True, (-1, -1), False), id="causal"),
    ],
)
@torch.inference_mode()
def test_varlen_with_paged_kv_softmax_lse(
    seq_lens: list[tuple[int, int]],
    head_size: int,
    block_size: int,
    extra: tuple[bool, tuple[int, int], bool],
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(31415)

    casual, window_size, is_sink = extra
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads, num_kv_heads = 8, 2
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    num_blocks = 64
    scale = head_size**-0.5
    dtype = torch.bfloat16

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(0,
                                                          dtype=torch.int32)
    max_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (len(seq_lens), max_blocks_per_seq),
                                 dtype=torch.int32)
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32)
    sink = torch.randn(num_query_heads, dtype=dtype) if is_sink else None

    out, softmax_lse = flash_attn_varlen_func(
        query,
        key_cache,
        value_cache,
        max_query_len,
        cu_query_lens,
        max_kv_len,
        seqused_k=seqused_k,
        softmax_scale=scale,
        causal=casual,
        block_table=block_tables,
        window_size=window_size,
        s_aux=sink,
        return_softmax_lse=True,
        is_mix_batch=False,
    )

    ref_output = ref_paged_attn(query=query,
                                key_cache=key_cache,
                                value_cache=value_cache,
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=casual,
                                is_paged=True,
                                sink=sink,
                                window_size_left=window_size[0],
                                window_size_right=window_size[1],
                                dtype=dtype)
    ref_lse = ref_paged_softmax_lse(query=query,
                                    key_cache=key_cache,
                                    query_lens=query_lens,
                                    kv_lens=kv_lens,
                                    block_tables=block_tables,
                                    scale=scale,
                                    casual=casual,
                                    window_size=window_size,
                                    sink=sink)

    assert softmax_lse.shape == (num_query_heads, sum(query_lens))
    assert softmax_lse.dtype == torch.float32
    torch.testing.assert_close(out, ref_output, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(softmax_lse.float(),
                               ref_lse.float(),
                               atol=5e-2,
                               rtol=5e-2)
    torch.xpu.empty_cache()


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param((False, (-1, -1)), id="global"),
    ],
)
@torch.inference_mode()
def test_mixed_paged_kv_softmax_lse(
    extra: tuple[bool, tuple[int, int]],
) -> None:
    """Both chunk prefill and paged decode populate one shared LSE output."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(2718)

    is_sink, window_size = extra
    query_lens = [17, 1, 5, 1]
    kv_lens = [73, 129, 37, 205]
    num_query_heads, num_kv_heads = 8, 2
    head_size, block_size = 64, 64
    num_blocks = 32
    scale = head_size**-0.5
    dtype = torch.bfloat16

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(0,
                                                          dtype=torch.int32)
    max_kv_len = max(kv_lens)
    max_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (len(query_lens), max_blocks_per_seq),
                                 dtype=torch.int32)
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32)
    sink = torch.randn(num_query_heads, dtype=dtype) if is_sink else None

    out, softmax_lse = flash_attn_varlen_func(
        query,
        key_cache,
        value_cache,
        max(query_lens),
        cu_query_lens,
        max_kv_len,
        seqused_k=seqused_k,
        softmax_scale=scale,
        causal=False,
        block_table=block_tables,
        window_size=window_size,
        s_aux=sink,
        return_softmax_lse=True,
        is_mix_batch=True,
    )

    ref_output = ref_paged_attn(query=query,
                                key_cache=key_cache,
                                value_cache=value_cache,
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=False,
                                is_paged=True,
                                sink=sink,
                                window_size_left=window_size[0],
                                window_size_right=window_size[1],
                                dtype=dtype)
    ref_lse = ref_paged_softmax_lse(query=query,
                                    key_cache=key_cache,
                                    query_lens=query_lens,
                                    kv_lens=kv_lens,
                                    block_tables=block_tables,
                                    scale=scale,
                                    casual=False,
                                    window_size=window_size,
                                    sink=sink)

    assert softmax_lse.shape == (num_query_heads, sum(query_lens))
    assert softmax_lse.dtype == torch.float32
    torch.testing.assert_close(out, ref_output, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(softmax_lse.float(),
                               ref_lse.float(),
                               atol=5e-2,
                               rtol=5e-2)
    torch.xpu.empty_cache()


def ref_paged_decode_softmax_lse(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    kv_lens: list[int],
    block_tables: torch.Tensor,
    scale: float,
    window_size_left: int = -1,
    window_size_right: int = -1,
    sink: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference log-sum-exp for single-token (decode) paged queries.

    Mirrors the masking of ref_paged_attn with query_len == 1 and returns
    [num_query_heads, num_seqs] in float32:
        lse[h, i] = log( sum_k exp(scale * Q.K) [+ exp(sink[h])] )
    The optional sink term is included because the kernel folds it into the
    softmax denominator (see DecodeFwdEpilogue / chunk_prefill_kernel).
    """
    block_tables_np = block_tables.cpu().numpy()
    _, block_size, num_kv_heads, head_size = key_cache.shape
    lse_list: list[torch.Tensor] = []
    for i, kv_len in enumerate(kv_lens):
        q = query[i:i + 1].float() * scale
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables_np[i, :num_kv_blocks]
        k = key_cache[block_indices].view(-1, num_kv_heads, head_size)
        k = k[:kv_len].float()
        if q.shape[1] != k.shape[1]:
            k = torch.repeat_interleave(k, q.shape[1] // k.shape[1], dim=1)
        # [heads, 1, kv_len]
        attn = torch.einsum("qhd,khd->hqk", q, k).float()
        if window_size_left > 0 or window_size_right > 0:
            empty_mask = torch.ones(1, kv_len)
            left = max(kv_lens) if window_size_left < 0 else window_size_left
            right = max(kv_lens) if window_size_right < 0 else window_size_right
            mask_right = torch.triu(empty_mask,
                                    diagonal=kv_len - 1 + right + 1).bool()
            mask_left = torch.triu(empty_mask,
                                   diagonal=kv_len - 1 -
                                   left).bool().logical_not()
            attn.masked_fill_(mask_right | mask_left, float("-inf"))
        if sink is not None:
            sink_expanded = sink.float().view(-1, 1, 1).expand(
                attn.shape[0], 1, 1)
            attn = torch.cat([attn, sink_expanded], dim=-1)
        lse_list.append(torch.logsumexp(attn, dim=-1))  # [heads, 1]
    return torch.cat(lse_list, dim=1)


# Paged decode softmax_lse. Unlike chunk_prefill (which only supports LSE on
# the !Paged && !Local && !Sink specialization), the decode path writes LSE
# from a runtime pointer, so paged / sliding-window / sink are all covered.
#
# The parameter grid deliberately spans the three code paths that produce the
# final softmax statistics:
#   * num_splits_kv=1              -> FMHA epilogue writes LSE (no reduce)
#   * num_splits_kv>1, long seqs   -> ReduceSplitK combines per-split stats
#   * num_splits_kv>1, short seqs  -> one active split passes through
#                                     ReduceSplitK
# `use_split_plan` additionally exercises the compact-grid (work_list) path.
@pytest.mark.parametrize("seq_lens", [
    [(1, 523), (1, 37), (1, 2011)],
    [(1, 13000)],
    [(1, 64), (1, 8192), (1, 5)],
])
@pytest.mark.parametrize("num_heads", [(8, 2), (16, 16)])
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("num_splits_kv", [None, 1, 8])
@pytest.mark.parametrize("use_split_plan", [False, True])
@pytest.mark.parametrize("extra", [(False, (-1, -1)), (True, (-1, -1)),
                                   (False, (127, -1))])
@torch.inference_mode()
def test_decode_with_paged_kv_softmax_lse(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
    num_splits_kv: Optional[int],
    use_split_plan: bool,
    extra: tuple[bool, tuple[int, int]],
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(42)

    is_sink, window_size = extra
    if use_split_plan and (num_splits_kv is None or num_splits_kv <= 1):
        pytest.skip("split plan requires num_splits_kv > 1")
    if window_size != (-1, -1) and os.getenv("SKIP_HANG_KERNEL") == "1":
        pytest.skip("skip local attn to avoid runtime hang on CI.")

    # Smaller than NUM_BLOCKS[0] to keep the (16, 16) x block_size=64 cache
    # allocation reasonable; still covers the longest kv_len in the grid.
    num_blocks = 1024
    num_seqs = len(seq_lens)
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads, num_kv_heads = num_heads
    assert num_query_heads % num_kv_heads == 0
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(num_seqs, num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.arange(num_seqs + 1, dtype=torch.int32)
    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (num_seqs, max_num_blocks_per_seq),
                                 dtype=torch.int32)
    sink = torch.randn(num_query_heads, dtype=dtype) if is_sink else None

    kwargs = {}
    if use_split_plan:
        kwargs["host_kv_lens"] = torch.tensor(kv_lens, dtype=torch.int32)
    else:
        kwargs["seqused_k"] = torch.tensor(kv_lens, dtype=torch.int32)

    out, softmax_lse = flash_attn_varlen_func(
        query,
        key_cache,
        value_cache,
        1,  # max_seqlen_q
        cu_query_lens,
        max_kv_len,
        softmax_scale=scale,
        causal=False,
        block_table=block_tables,
        window_size=window_size,
        s_aux=sink,
        num_splits_kv=num_splits_kv,
        return_softmax_lse=True,
        **kwargs,
    )

    assert softmax_lse.shape == (num_query_heads, num_seqs)
    assert softmax_lse.dtype == torch.float32

    ref_output = ref_paged_attn(query=query,
                                key_cache=key_cache,
                                value_cache=value_cache,
                                query_lens=[1] * num_seqs,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=False,
                                is_paged=True,
                                sink=sink,
                                window_size_left=window_size[0],
                                window_size_right=window_size[1],
                                dtype=dtype)
    ref_lse = ref_paged_decode_softmax_lse(
        query=query,
        key_cache=key_cache,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        sink=sink,
    )

    torch.testing.assert_close(out, ref_output, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(softmax_lse.float(),
                               ref_lse.float(),
                               atol=5e-2,
                               rtol=5e-2)
    torch.xpu.empty_cache()


@pytest.mark.parametrize(
    "case,num_splits_kv,head_size,block_size,kv_len",
    [
        pytest.param("single", 1, 64, 64, 2053, id="single-split"),
        pytest.param("short-fallback",
                     8,
                     64,
                     64,
                     31 * 64,
                     id="requested-8-short-fallback"),
        pytest.param("true-even",
                     8,
                     64,
                     64,
                     32 * 64,
                     id="true-split-even"),
        pytest.param("true-tail",
                     8,
                     64,
                     64,
                     32 * 64 + 5,
                     id="true-split-uneven-tail"),
        pytest.param("true-block16",
                     8,
                     128,
                     16,
                     32 * 16,
                     id="true-split-block16"),
    ],
)
@torch.inference_mode()
def test_decode_paged_kv_split_k_accuracy(
    case: str,
    num_splits_kv: int,
    head_size: int,
    block_size: int,
    kv_len: int,
) -> None:
    """Compare path-guaranteed decode split modes with a torch reference."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(2026)

    num_query_heads, num_kv_heads = 8, 2
    num_kv_blocks = (kv_len + block_size - 1) // block_size
    scale = head_size**-0.5
    dtype = torch.bfloat16

    # block_size is also the selected K tile width for these cases. The kernel
    # only collapses requested split-K when there are fewer than 32 K tiles.
    if case == "short-fallback":
        assert num_kv_blocks < 32
    elif num_splits_kv > 1:
        assert num_kv_blocks >= 32

    query = torch.zeros(1,
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    head_scale = torch.linspace(0.85,
                                1.15,
                                num_query_heads,
                                dtype=torch.float32).to(dtype)
    query[0, :, 0] = head_size**0.5 * head_scale

    key_cache = torch.zeros(num_kv_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    page_logits = torch.linspace(-3.0,
                                 3.0,
                                 num_kv_blocks,
                                 dtype=torch.float32).to(dtype)
    key_cache[:, :, 0, 0] = page_logits[:, None]
    key_cache[:, :, 1, 0] = page_logits[:, None] + 0.375
    value_cache = torch.randn_like(key_cache)

    cu_query_lens = torch.tensor([0, 1], dtype=torch.int32)
    kv_lens = torch.tensor([kv_len], dtype=torch.int32)
    block_tables = torch.arange(num_kv_blocks,
                                dtype=torch.int32).reshape(1, -1)

    def run(splits: int, return_lse: bool):
        return flash_attn_varlen_func(
            query,
            key_cache,
            value_cache,
            1,
            cu_query_lens,
            kv_len,
            seqused_k=kv_lens,
            softmax_scale=scale,
            causal=False,
            block_table=block_tables,
            window_size=(-1, -1),
            num_splits_kv=splits,
            return_softmax_lse=return_lse,
        )

    out, softmax_lse = run(num_splits_kv, True)
    out_without_lse = run(num_splits_kv, False)

    ref_output = ref_paged_attn(query=query,
                                key_cache=key_cache,
                                value_cache=value_cache,
                                query_lens=[1],
                                kv_lens=[kv_len],
                                block_tables=block_tables,
                                scale=scale,
                                casual=False,
                                is_paged=True,
                                window_size_left=-1,
                                window_size_right=-1,
                                dtype=dtype)
    ref_lse = ref_paged_decode_softmax_lse(query=query,
                                           key_cache=key_cache,
                                           kv_lens=[kv_len],
                                           block_tables=block_tables,
                                           scale=scale)

    assert softmax_lse.shape == (num_query_heads, 1)
    assert softmax_lse.dtype == torch.float32
    torch.testing.assert_close(out, ref_output, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_without_lse, out, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(softmax_lse.float(),
                               ref_lse.float(),
                               atol=2e-2,
                               rtol=2e-2)

    if num_splits_kv > 1:
        single_out, single_lse = run(1, True)
        torch.testing.assert_close(out, single_out, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(softmax_lse,
                                   single_lse,
                                   atol=2e-2,
                                   rtol=2e-2)
    torch.xpu.empty_cache()


# Regression test for the attention sink row mapping in the decode epilogue.
# The softmax statistics (softmax_lse) are reported per
# packed-GQA row, and the sink must be the one belonging to that row. A random
# sink over a long KV cache is nearly invisible in the result, so this test
# makes the sink dominate: sink[h] = 20 + (h % head_group_q) is far above every
# score, hence lse[h] ~= sink[h] and any row mix-up shows up immediately.
@pytest.mark.parametrize("num_heads", [(8, 1), (8, 2), (8, 4), (16, 2)])
@pytest.mark.parametrize("num_splits_kv", [1, 8])
@pytest.mark.parametrize("kv_len", [5, 2048])
@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_decode_paged_kv_sink_row_mapping(
    num_heads: tuple[int, int],
    num_splits_kv: int,
    kv_len: int,
    use_graph: bool,
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    num_query_heads, num_kv_heads = num_heads
    head_group_q = num_query_heads // num_kv_heads
    head_size, block_size, dtype = 64, 64, torch.bfloat16
    num_blocks = 128
    scale = head_size**-0.5
    num_kv_blocks = (kv_len + block_size - 1) // block_size

    query = torch.randn(1, num_query_heads, head_size, dtype=dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.arange(2, dtype=torch.int32)
    block_tables = torch.randint(0,
                                 num_blocks, (1, num_kv_blocks),
                                 dtype=torch.int32)
    sink = torch.tensor([20.0 + (h % head_group_q)
                         for h in range(num_query_heads)],
                        dtype=dtype)
    seq_k = torch.tensor([kv_len], dtype=torch.int32)

    def run(q, k, v):
        return flash_attn_varlen_func(
            q,
            k,
            v,
            1,
            cu_query_lens,
            kv_len,
            softmax_scale=scale,
            causal=False,
            block_table=block_tables,
            window_size=(-1, -1),
            s_aux=sink,
            num_splits_kv=num_splits_kv,
            return_softmax_lse=True,
            seqused_k=seq_k,
        )

    if use_graph:
        out, softmax_lse = run_with_xpu_graph(
            run, [query, key_cache, value_cache])
    else:
        out, softmax_lse = run(query, key_cache, value_cache)

    # Each row must recover its own sink, not a neighbour's.
    recovered = (softmax_lse.float().flatten() - 20.0).round().int().cpu()
    expected = torch.tensor([h % head_group_q for h in range(num_query_heads)],
                            dtype=torch.int32,
                            device="cpu")
    torch.testing.assert_close(recovered, expected)

    ref_output = ref_paged_attn(query=query,
                                key_cache=key_cache,
                                value_cache=value_cache,
                                query_lens=[1],
                                kv_lens=[kv_len],
                                block_tables=block_tables,
                                scale=scale,
                                casual=False,
                                is_paged=True,
                                sink=sink,
                                window_size_left=-1,
                                window_size_right=-1,
                                dtype=dtype)
    ref_lse = ref_paged_decode_softmax_lse(query=query,
                                           key_cache=key_cache,
                                           kv_lens=[kv_len],
                                           block_tables=block_tables,
                                           scale=scale,
                                           sink=sink)

    torch.testing.assert_close(out, ref_output, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(softmax_lse.float(),
                               ref_lse.float(),
                               atol=5e-2,
                               rtol=5e-2)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("seq_lens", [[(1, 1328), (5, 18), (129, 463)]])
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("window_size", [(-1, -1), (127, 127)])
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("num_layers", NUM_LAYERS)
@pytest.mark.parametrize("fp8_dtype", FP8KV, ids=format_tc)
@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_varlen_with_cross_layer_paged_kv(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
    num_layers: int,
    window_size: tuple[int, int],
    fp8_dtype: Optional[torch.dtype],
    use_graph: bool,
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(4242)
    num_blocks = NUM_BLOCKS[0]
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)

    combined_kv_cache = torch.randn(num_blocks,
                                    num_layers,
                                    2,
                                    block_size,
                                    num_kv_heads,
                                    head_size,
                                    dtype=dtype)
    key_cache = combined_kv_cache[:, 0, 0, :, :, :]
    value_cache = combined_kv_cache[:, 0, 1, :, :, :]
    assert key_cache.shape == value_cache.shape
    assert key_cache.stride(0) == num_layers * 2 * block_size * \
       num_kv_heads * head_size

    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (num_seqs, max_num_blocks_per_seq),
                                 dtype=torch.int32)

    maybe_quantized_query = query
    maybe_quantized_key_cache = key_cache
    maybe_quantized_value_cache = value_cache
    k_descale = None  #noqa: F841
    v_descale = None  #noqa: F841
    scale_shape = (num_seqs, num_kv_heads)
    is_fp8kv = fp8_dtype is not None
    if is_fp8kv:
        k_descale = (torch.abs(key_cache).max() / 200).to(torch.float32)
        v_descale = (torch.abs(value_cache).max() / 200).to(torch.float32)
        maybe_quantized_key_cache = (key_cache / k_descale).to(fp8_dtype)
        maybe_quantized_value_cache = (value_cache / v_descale).to(fp8_dtype)

    def run(q, k, v):
        return flash_attn_varlen_func(q,
                                      k,
                                      v,
                                      max_query_len,
                                      cu_query_lens,
                                      max_kv_len,
                                      seqused_k=seq_k,
                                      k_descale=k_descale.expand(scale_shape)
                                      if k_descale is not None else None,
                                      v_descale=v_descale.expand(scale_shape)
                                      if v_descale is not None else None,
                                      softmax_scale=scale,
                                      causal=False,
                                      block_table=block_tables,
                                      window_size=window_size,
                                      s_aux=None)

    kv_inputs = [
        maybe_quantized_query, maybe_quantized_key_cache,
        maybe_quantized_value_cache
    ]
    output = (run_with_xpu_graph(run, kv_inputs)
              if use_graph else run(*kv_inputs))

    ref_output = ref_paged_attn(
        query=query.contiguous(),
        key_cache=maybe_quantized_key_cache.contiguous(),
        value_cache=maybe_quantized_value_cache.contiguous(),
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        casual=False,
        is_paged=True,
        sink=None,
        k_descale=k_descale,
        v_descale=v_descale,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        is_fp8kv=is_fp8kv,
        is_fp8_query=False,
        dtype=dtype)
    atol, rtol = 2e-2, 1e-2
    if window_size[0] != -1 or window_size[1] != -1:
        atol, rtol = 1.5e-2, 1.5e-2
    if fp8_dtype is not None:
        atol, rtol = 1.5e-2, 1.5e-2
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol), \
        f"{torch.max(torch.abs(output - ref_output))}"
    torch.xpu.empty_cache()


# Regression for the Intel Xe 2D block-load surface-height overflow.
# The paged-KV mainloop folds the physical block index into the 2D surface
# height (Y). That field is only 24-bit (max 2**24 = 16,777,216 rows), so when
# `block_idx * page_stride_rows` exceeds it the address wraps and high blocks
# silently read zeros -> wrong attention. This is only reachable with a large
# `block_size` (2048) combined with a large physical page stride (e.g. the
# offloading KV connector's cross-layer cache), which the other paged-KV tests
# do not cover (they use block_size in {16, 64, 512}). We deliberately map each
# sequence's blocks to the TOP of the block pool so that the highest referenced
# block produces a Y offset above 2**24.
def _run_large_surface_height_case(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    num_layers: int,
    dtype: torch.dtype,
    is_casual: bool,
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(4242)

    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    blocks_needed = sum((kv_len + block_size - 1) // block_size
                        for kv_len in kv_lens)

    # Physical page stride (in KV rows) between two consecutive blocks in the
    # tall 2D K/V surface. The cross-layer interleaved cache inflates it by
    # `num_layers * 2` (2 = interleaved key/value).
    page_stride_rows = num_layers * 2 * block_size
    # Choose the pool so the top block's Y offset exceeds the 24-bit limit while
    # keeping the allocation reasonable.
    surface_limit = 1 << 24
    num_blocks = surface_limit // page_stride_rows + 128
    assert (num_blocks - 1) * page_stride_rows > surface_limit
    assert num_blocks >= blocks_needed

    # Skip if the device cannot comfortably hold the cache. Besides the pool
    # itself, ref_paged_attn calls .contiguous() on the two strided K/V slices,
    # each materializing a dense copy of every block.
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    pool_bytes = (num_blocks * page_stride_rows * num_kv_heads * head_size *
                  bytes_per_elem)
    dense_kv_bytes = 2 * (num_blocks * block_size * num_kv_heads * head_size *
                          bytes_per_elem)
    needed_bytes = pool_bytes + dense_kv_bytes
    total_mem = torch.xpu.get_device_properties(0).total_memory
    if needed_bytes > 0.6 * total_mem:
        pytest.skip(f"needs ~{needed_bytes / 2**30:.1f} GiB, "
                    f"device has {total_mem / 2**30:.1f} GiB")

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)

    combined_kv_cache = torch.randn(num_blocks,
                                    num_layers,
                                    2,
                                    block_size,
                                    num_kv_heads,
                                    head_size,
                                    dtype=dtype)
    key_cache = combined_kv_cache[:, 0, 0, :, :, :]
    value_cache = combined_kv_cache[:, 0, 1, :, :, :]
    assert key_cache.shape == value_cache.shape
    assert key_cache.stride(0) == page_stride_rows * num_kv_heads * head_size

    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)

    # Map every sequence's logical blocks to distinct physical blocks taken from
    # the TOP of the pool, guaranteeing the highest physical index (and thus a
    # Y offset above 2**24) is actually read.
    block_tables = torch.zeros((num_seqs, max_num_blocks_per_seq),
                               dtype=torch.int32)
    next_block = num_blocks - 1
    for i in range(num_seqs):
        n = (kv_lens[i] + block_size - 1) // block_size
        for j in range(n):
            block_tables[i, j] = next_block
            next_block -= 1

    output = flash_attn_varlen_func(query,
                                    key_cache,
                                    value_cache,
                                    max_query_len,
                                    cu_query_lens,
                                    max_kv_len,
                                    seqused_k=seq_k,
                                    softmax_scale=scale,
                                    causal=is_casual,
                                    block_table=block_tables,
                                    window_size=(-1, -1),
                                    s_aux=None)

    ref_output = ref_paged_attn(
        query=query.contiguous(),
        key_cache=key_cache.contiguous(),
        value_cache=value_cache.contiguous(),
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_tables=block_tables,
        scale=scale,
        casual=is_casual,
        is_paged=True,
        window_size_left=-1,
        window_size_right=-1,
        dtype=dtype)
    atol, rtol = 2e-2, 1e-2
    max_diff = torch.max(torch.abs(output.float() - ref_output.float()))
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol,
                               msg=f"max abs diff: {max_diff}")
    torch.xpu.empty_cache()


# Prefill path: mixed query lengths exercise the FMHA mainloop.
@pytest.mark.parametrize("seq_lens", [[(1, 2048), (3, 4096), (5, 2000)]])
@pytest.mark.parametrize("num_heads", [(8, 2)])
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("block_size", [2048])
@pytest.mark.parametrize("num_layers", [2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half], ids=format_tc)
@pytest.mark.parametrize("is_casual", [False, True])
@torch.inference_mode()
def test_varlen_paged_kv_large_surface_height(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    num_layers: int,
    dtype: torch.dtype,
    is_casual: bool,
) -> None:
    _run_large_surface_height_case(seq_lens, num_heads, head_size, block_size,
                                   num_layers, dtype, is_casual)


# Decode counterpart: query_len == 1 per sequence exercises the decode mainloop.
@pytest.mark.parametrize("seq_lens", [[(1, 2048), (1, 4096), (1, 2000)]])
@pytest.mark.parametrize("num_heads", [(8, 2)])
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("block_size", [2048])
@pytest.mark.parametrize("num_layers", [2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half], ids=format_tc)
@torch.inference_mode()
def test_decode_paged_kv_large_surface_height(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    num_layers: int,
    dtype: torch.dtype,
) -> None:
    query_lens = [x[0] for x in seq_lens]
    assert all(q == 1 for q in query_lens), \
        "decode path requires query_len == 1"
    _run_large_surface_height_case(seq_lens, num_heads, head_size, block_size,
                                   num_layers, dtype, is_casual=False)


# Regression for paged KV caches whose page stride is not a whole number of K
# tiles. vLLM's hybrid KV cache pads every cache group to the largest page, so
# an attention layer can get pages whose stride (in KV rows) is, e.g., 12240 =
# 21.25 * 576. The mainloops index K/V in tiles, so such pages used to be read
# at wrong offsets (wrong or all-zero output). "interleaved" stores K and V in
# each row, as vLLM does; "separate" uses two caches. With separate caches,
# head size 72, 2 KV heads (288-byte rows) and a 65-row stride, every odd
# page's base is 32 bytes off the 64-byte alignment that block-2D loads need.
def _uses_xe3p_attention() -> bool:
    force = os.environ.get("FORCE_XE3P_KERNEL", "").strip().upper()
    if force in ("1", "ON", "TRUE", "YES", "Y"):
        return True
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    return bool(torch.ops._xpu_C.is_xe3p_arch(0))


@pytest.mark.parametrize("seq_lens", [
    [(1, 523), (5, 37), (129, 463)],
    [(1, 523), (1, 37), (1, 2011)],
    [(8, 523), (8, 37), (8, 911)],
],
                         ids=["prefill", "decode", "uniform_q8"])
@pytest.mark.parametrize(
    "head_size, num_heads, block_size, page_stride_rows, layout", [
        (128, (4, 1), 64, 80, "interleaved"),
        (128, (8, 2), 64, 80, "interleaved"),
        (128, (4, 1), 576, 12240, "interleaved"),
        (128, (8, 2), 576, 12240, "interleaved"),
        (72, (8, 2), 64, 65, "separate"),
    ])
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("is_casual", [False, True])
@torch.inference_mode()
def test_varlen_paged_kv_unaligned_page_stride(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    page_stride_rows: int,
    layout: str,
    dtype: torch.dtype,
    is_casual: bool,
) -> None:
    if _uses_xe3p_attention():
        pytest.skip("Xe3P attention mainloops do not support page strides "
                    "that are not tile-aligned yet")
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(7)

    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads, num_kv_heads = num_heads
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    blocks_needed = sum((kv_len + block_size - 1) // block_size
                        for kv_len in kv_lens)
    num_blocks = blocks_needed + 8

    # Pages are padded to `page_stride_rows` rows.
    if layout == "interleaved":
        # One row holds K and V of every KV head.
        row = num_kv_heads * 2 * head_size
        pool = torch.randn(num_blocks * page_stride_rows * row, dtype=dtype)
        kv_cache = torch.as_strided(
            pool, (num_blocks, block_size, num_kv_heads, 2 * head_size),
            (page_stride_rows * row, row, 2 * head_size, 1))
        key_cache, value_cache = kv_cache.split(head_size, dim=-1)
    else:
        row = num_kv_heads * head_size
        shape = (num_blocks, block_size, num_kv_heads, head_size)
        stride = (page_stride_rows * row, row, head_size, 1)
        key_cache, value_cache = (torch.as_strided(
            torch.randn(num_blocks * page_stride_rows * row, dtype=dtype),
            shape, stride) for _ in range(2))
    assert key_cache.stride(0) // key_cache.stride(1) == page_stride_rows

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)

    # Scatter the logical blocks over the pool, so that high physical blocks
    # are read.
    perm = torch.randperm(num_blocks, device="cpu")[:blocks_needed]
    block_tables = torch.zeros((num_seqs, max_num_blocks_per_seq),
                               dtype=torch.int32)
    pos = 0
    for i, kv_len in enumerate(kv_lens):
        n = (kv_len + block_size - 1) // block_size
        block_tables[i, :n] = perm[pos:pos + n].to(torch.int32)
        pos += n

    output = flash_attn_varlen_func(query,
                                    key_cache,
                                    value_cache,
                                    max_query_len,
                                    cu_query_lens,
                                    max_kv_len,
                                    seqused_k=seq_k,
                                    softmax_scale=scale,
                                    causal=is_casual,
                                    block_table=block_tables,
                                    window_size=(-1, -1),
                                    s_aux=None)

    ref_output = ref_paged_attn(query=query.contiguous(),
                                key_cache=key_cache.contiguous(),
                                value_cache=value_cache.contiguous(),
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=is_casual,
                                is_paged=True,
                                window_size_left=-1,
                                window_size_right=-1,
                                dtype=dtype)
    max_diff = torch.max(torch.abs(output.float() - ref_output.float()))
    torch.testing.assert_close(output,
                               ref_output,
                               atol=2e-2,
                               rtol=1e-2,
                               msg=f"max abs diff: {max_diff}")
    torch.xpu.empty_cache()


@pytest.mark.parametrize("seq_lens", [[(1, 523), (1, 37), (1, 2011)]])
@pytest.mark.parametrize("num_heads", NUM_HEADS)
@pytest.mark.parametrize("head_size", [64, 128])
@pytest.mark.parametrize("block_size", [16])
@pytest.mark.parametrize("dtype", [torch.bfloat16], ids=format_tc)
@pytest.mark.parametrize("num_layers", NUM_LAYERS)
@pytest.mark.parametrize("window_size", [(-1, -1), (127, -1)])
@pytest.mark.parametrize("fp8_dtype", FP8KV, ids=format_tc)
@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_decode_with_cross_layer_paged_kv(
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
    num_layers: int,
    window_size: tuple[int, int],
    fp8_dtype: Optional[torch.dtype],
    use_graph: bool,
) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(42)
    num_blocks = NUM_BLOCKS[0]
    num_seqs = len(seq_lens)
    query_lens = [x[0] for x in seq_lens]
    kv_lens = [x[1] for x in seq_lens]
    num_query_heads = num_heads[0]
    num_kv_heads = num_heads[1]
    assert num_query_heads % num_kv_heads == 0
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    combined_kv_cache = torch.randn(num_blocks,
                                    num_layers,
                                    2,
                                    block_size,
                                    num_kv_heads,
                                    head_size,
                                    dtype=dtype)
    key_cache = combined_kv_cache[:, 0, 0, :, :, :]
    value_cache = combined_kv_cache[:, 0, 1, :, :, :]
    assert key_cache.shape == value_cache.shape
    assert key_cache.stride(0) == num_layers * 2 * block_size * \
       num_kv_heads * head_size

    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)

    seq_k = torch.tensor(kv_lens, dtype=torch.int32)

    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (num_seqs, max_num_blocks_per_seq),
                                 dtype=torch.int32)
    maybe_quantized_query = query
    maybe_quantized_key_cache = key_cache
    maybe_quantized_value_cache = value_cache
    k_descale = None  #noqa: F841
    v_descale = None  #noqa: F841
    scale_shape = (num_seqs, num_kv_heads)
    is_fp8kv = False
    if fp8_dtype is not None:
        is_fp8kv = True
        k_descale = (torch.abs(key_cache).max() / 200).to(torch.float32)
        v_descale = (torch.abs(value_cache).max() / 200).to(torch.float32)
        maybe_quantized_key_cache = (key_cache / k_descale).to(fp8_dtype)
        maybe_quantized_value_cache = (value_cache / v_descale).to(fp8_dtype)

    def run(q, k, v):
        return flash_attn_varlen_func(q,
                                      k,
                                      v,
                                      max_query_len,
                                      cu_query_lens,
                                      max_kv_len,
                                      seqused_k=seq_k,
                                      softmax_scale=scale,
                                      causal=False,
                                      block_table=block_tables,
                                      k_descale=k_descale.expand(scale_shape)
                                      if k_descale is not None else None,
                                      v_descale=v_descale.expand(scale_shape)
                                      if v_descale is not None else None,
                                      window_size=window_size,
                                      s_aux=None)

    kv_inputs = [
        maybe_quantized_query, maybe_quantized_key_cache,
        maybe_quantized_value_cache
    ]
    output = (run_with_xpu_graph(run, kv_inputs)
              if use_graph else run(*kv_inputs))

    ref_output = ref_paged_attn(query=query,
                                key_cache=maybe_quantized_key_cache.contiguous(),
                                value_cache=maybe_quantized_value_cache.contiguous(),
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=False,
                                is_paged=True,
                                sink=None,
                                k_descale=k_descale,
                                v_descale=v_descale,
                                window_size_left=window_size[0],
                                window_size_right=window_size[1],
                                is_fp8kv=is_fp8kv,
                                dtype=dtype)
    atol, rtol = 1e-2, 1e-2
    if fp8_dtype is not None:
        atol, rtol = 1.5e-2, 1.5e-2
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol), \
        f"{torch.max(torch.abs(output - ref_output))}"
    torch.xpu.empty_cache()


# Speculative-decoding fast path: a uniform, small, causal query length per
# sequence (q_len = num_speculative_tokens + 1) must be routed to the split-K
# decode kernel and still match the causal reference exactly.
@pytest.mark.parametrize("q_len", [2, 3, 4])
@pytest.mark.parametrize("seq_lens", [[(1328, ), (18, ), (463, )],
                                      [(1025, ), (523, ), (37, ), (200, )]])
@pytest.mark.parametrize("num_heads", [(8, 2), (16, 1)])
@pytest.mark.parametrize("head_size", [128])
@pytest.mark.parametrize("block_size", [16, 32, 64])
@pytest.mark.parametrize("window_size", [(-1, -1), (256, 0)])
@pytest.mark.parametrize("dtype", DTYPES, ids=format_tc)
@pytest.mark.parametrize("is_sink", [False, True])
@pytest.mark.parametrize("num_blocks", [4096])
@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_spec_decode_uniform_qlen(
    q_len: int,
    seq_lens: list[tuple[int]],
    num_heads: tuple[int, int],
    head_size: int,
    block_size: int,
    window_size: tuple[int, int],
    dtype: torch.dtype,
    is_sink: bool,
    num_blocks: int,
    use_graph: bool,
) -> None:
    import vllm_xpu_kernels.flash_attn_interface as fai

    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(4242)

    num_seqs = len(seq_lens)
    query_lens = [q_len] * num_seqs
    kv_lens = [x[0] for x in seq_lens]
    num_query_heads, num_kv_heads = num_heads
    assert num_query_heads % num_kv_heads == 0
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)

    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)
    max_num_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks, (num_seqs, max_num_blocks_per_seq),
                                 dtype=torch.int32)
    sink = torch.randn(num_query_heads, dtype=dtype) if is_sink else None

    # Confirm the spec-decode fast path is actually taken.
    orig_spec = fai._spec_decode_varlen_fwd
    used = {"flag": False, "q_len": 0}

    def _traced(*args, **kwargs):
        used["flag"] = True
        used["q_len"] = args[0].shape[0] // (args[4].numel() - 1)
        return orig_spec(*args, **kwargs)

    def run(q, k, v):
        return flash_attn_varlen_func(q,
                                      k,
                                      v,
                                      q_len,
                                      cu_query_lens,
                                      max_kv_len,
                                      seqused_k=seq_k,
                                      softmax_scale=scale,
                                      causal=True,
                                      block_table=block_tables,
                                      window_size=list(window_size),
                                      s_aux=sink)

    fai._spec_decode_varlen_fwd = _traced
    try:
        if use_graph:
            output = run_with_xpu_graph(run, [query, key_cache, value_cache])
        else:
            output = run(query, key_cache, value_cache)
    finally:
        fai._spec_decode_varlen_fwd = orig_spec

    assert used["flag"] and used["q_len"] == q_len, \
        "speculative-decode fast path was not taken"

    ref_output = ref_paged_attn(query=query.contiguous(),
                                key_cache=key_cache.contiguous(),
                                value_cache=value_cache.contiguous(),
                                query_lens=query_lens,
                                kv_lens=kv_lens,
                                block_tables=block_tables,
                                scale=scale,
                                casual=True,
                                is_paged=True,
                                sink=sink,
                                window_size_left=window_size[0],
                                window_size_right=window_size[1],
                                dtype=dtype)
    atol, rtol = 2e-2, 1e-2
    if window_size[0] != -1 or window_size[1] != -1:
        atol, rtol = 1.5e-2, 1.5e-2
    torch.testing.assert_close(output, ref_output, atol=atol, rtol=rtol), \
        f"{torch.max(torch.abs(output - ref_output))}"
    torch.xpu.empty_cache()


@pytest.mark.parametrize("query_lens", [(8, 1, 3, 4), (0, 8, 0, 3), (8, 0)])
@pytest.mark.parametrize("window_size,is_sink", [((-1, -1), False),
                                               ((256, 0), False),
                                               ((-1, -1), True)])
@pytest.mark.parametrize("dtype", DTYPES, ids=format_tc)
@torch.inference_mode()
def test_spec_decode_varlen_graph_replay(query_lens, window_size, dtype,
                                        is_sink, monkeypatch):
    """Variable causal queries and padding remain correct after graph replay."""

    torch.set_default_device("xpu")
    torch.manual_seed(4242)
    device = "xpu:0"
    num_seqs = len(query_lens)
    num_tokens = max(16, sum(query_lens))
    query = torch.randn(num_tokens, 4, 128, dtype=dtype, device=device)
    key_cache = torch.randn(128, 64, 1, 128, dtype=dtype, device=device)
    value_cache = torch.randn_like(key_cache)
    tables = torch.randint(0, 128, (num_seqs, 40), dtype=torch.int32,
                           device=device)
    block_tables = tables.clone()
    boundaries = torch.empty(num_seqs + 1, dtype=torch.int32, device=device)
    seq_k = torch.empty(num_seqs, dtype=torch.int32, device=device)
    sink = torch.randn(4, dtype=dtype, device=device) if is_sink else None
    native_fwd = torch.ops._vllm_fa2_C.varlen_fwd
    launches = []

    def checked_fwd(*args):
        launches.append(args[10])
        assert args[10] == 1
        return native_fwd(*args)

    monkeypatch.setattr(torch.ops._vllm_fa2_C, "varlen_fwd", checked_fwd)

    def set_lengths(lengths, step=0):
        boundaries.copy_(torch.tensor([0] + list(lengths), dtype=torch.int32,
                                     device=device).cumsum(0))
        kv_lens = [2039 + 29 * index + 17 * step if length else 0
                   for index, length in enumerate(lengths)]
        seq_k.copy_(torch.tensor(kv_lens, dtype=torch.int32, device=device))
        block_tables.copy_(tables)
        block_tables.masked_fill_((seq_k == 0)[:, None], -1)
        return kv_lens

    def run():
        return flash_attn_varlen_func(
            query, key_cache, value_cache, 8, boundaries, 2200,
            seqused_k=seq_k, softmax_scale=128**-0.5, causal=True,
            block_table=block_tables, window_size=window_size, s_aux=sink)

    set_lengths(query_lens)
    run()
    run()
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        captured_output = run()
    assert launches and all(length == 1 for length in launches)

    layouts = (query_lens, tuple(reversed(query_lens)),
               tuple(length // 2 for length in query_lens))
    for step, lengths in enumerate(layouts):
        tables.copy_(tables.roll(1, dims=1))
        kv_lens = set_lengths(lengths, step)
        query.normal_()
        eager_output = run()
        graph.replay()
        active = [index for index, length in enumerate(lengths) if length]
        reference = ref_paged_attn(
            query=query[:sum(lengths)], key_cache=key_cache,
            value_cache=value_cache,
            query_lens=[lengths[index] for index in active],
            kv_lens=[kv_lens[index] for index in active],
            block_tables=block_tables[active], scale=128**-0.5,
            casual=True, is_paged=True, sink=sink,
            window_size_left=window_size[0],
            window_size_right=window_size[1], dtype=dtype)
        for output in (eager_output, captured_output):
            torch.testing.assert_close(output[:sum(lengths)], reference,
                                       atol=2e-2, rtol=1.5e-2)
            assert torch.count_nonzero(output[sum(lengths):]).item() == 0


@pytest.mark.parametrize("provide_out", [False, True])
@pytest.mark.parametrize("error_message", [
    "decode variant not compiled",
    "unrelated decode failure",
])
@torch.inference_mode()
def test_spec_decode_varlen_kernel_error(provide_out, error_message,
                                         monkeypatch):
    """Missing variants preserve padded outputs; unrelated errors propagate."""
    torch.set_default_device("xpu")
    torch.manual_seed(4242)
    query = torch.randn(16, 4, 128, dtype=torch.bfloat16)
    key_cache = torch.randn(128, 64, 1, 128, dtype=query.dtype)
    value_cache = torch.randn_like(key_cache)
    query_lens = [0, 8, 0, 3, 0]
    kv_lens = [0, 2039, 0, 2097, 0]
    boundaries = torch.tensor([0, 0, 8, 8, 11, 11], dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)
    block_tables = torch.randint(0, 128, (5, 40), dtype=torch.int32)
    block_tables[seq_k == 0] = -1
    metadata = [boundaries, seq_k, block_tables]
    original_metadata = [tensor.clone() for tensor in metadata]
    out = torch.full_like(query, float("nan")) if provide_out else None
    error = RuntimeError(error_message)
    launches = []

    def missing_decode(*args):
        launches.append(args[10])
        assert args[10] == 1
        raise error

    monkeypatch.setattr(torch.ops._vllm_fa2_C, "varlen_fwd", missing_decode)

    def run():
        return flash_attn_varlen_func(
            query, key_cache, value_cache, 8, boundaries, max(kv_lens),
            seqused_k=seq_k, causal=True, block_table=block_tables, out=out)

    if "not compiled" not in error_message:
        with pytest.raises(RuntimeError, match=error_message) as exc_info:
            run()
        assert exc_info.value is error
    else:
        output = run()
        active = [1, 3]
        reference = ref_paged_attn(
            query=query[:sum(query_lens)], key_cache=key_cache,
            value_cache=value_cache,
            query_lens=[query_lens[index] for index in active],
            kv_lens=[kv_lens[index] for index in active],
            block_tables=block_tables[active], scale=128**-0.5,
            casual=True, window_size_left=-1, window_size_right=-1,
            dtype=query.dtype)
        assert output.shape == query.shape
        if provide_out:
            assert output is out
        torch.testing.assert_close(output[:sum(query_lens)], reference,
                                   atol=2e-2, rtol=1.5e-2)
        assert torch.count_nonzero(output[sum(query_lens):]).item() == 0

    assert launches == [1]
    for actual, original in zip(metadata, original_metadata):
        torch.testing.assert_close(actual, original)


# ---------------------------------------------------------------------------
# Regression: paged-decode attention-sink + small sliding-window NaN.
#
# gpt-oss style models combine per-layer sliding-window attention with an
# attention sink (``s_aux``). On the xe_2 paged-decode path this produced NaN
# (which poisoned the KV cache and caused runaway generation).
#
# Root cause (``inf * 0 = NaN``): the decode ``_64`` policy splits one 64-wide
# K-tile column-wise across ReduceK=4 subgroups (``sg = (pos%64)//16``). With a
# small window the surviving window covers only ~2 K-tiles. When one subgroup
# (sg0) has a very negative in-window logit max while another (sg3) holds the
# global max, and the first out-of-window column adjacent to the window
# (``c = win_start-1``, also in sg0, masked to -inf) is present, the sink term
# added on sg0's *local* max, ``exp2(sink*log2e - sg0_max)``, overflows to
# ``+inf``; the cross-subgroup rescale ``exp2(sg0_max - gmax)`` is ``0`` ->
# ``inf * 0 = NaN``. Fixed by folding the sink after reduce_A using the global
# ``rA_max`` (and indexing the sink with the correct packed head-group row).
#
# The synthetic trigger below reproduces the exact necessary conditions (found
# by per-element ablation of a captured failing tensor): unpatched kernel emits
# 512 NaNs (5/5 seeds), patched kernel emits none. ``test_decode_with_paged_kv``
# historically skips sink + sliding window, so this was never covered.
# ---------------------------------------------------------------------------
_SINKWIN_NUM_KV_HEADS = 8
_SINKWIN_GQA = 8
_SINKWIN_NUM_QUERY_HEADS = _SINKWIN_NUM_KV_HEADS * _SINKWIN_GQA  # 64
_SINKWIN_HEAD_SIZE = 64
_SINKWIN_BLOCK_SIZE = 64
_SINKWIN_KV_LEN = 960          # 960 % 64 == 0 -> window covers 2 clean tiles
_SINKWIN_WINDOW_LEFT = 127
_SINKWIN_SCALE = _SINKWIN_HEAD_SIZE ** -0.5
_SINKWIN_TILE_K = 64
_SINKWIN_SUBW = 16             # 4 subgroups * 16 cols == TILE_K
# Per-subgroup in-window scaled-logit targets: sg0 very negative, sg3 = gmax.
_SINKWIN_SG_LOGIT = {0: -100.0, 1: -60.0, 2: -37.0, 3: 9.0}
_SINKWIN_MASKED_COL_LOGIT = -133.0   # first out-of-window column (win_start-1)
_SINKWIN_SINK_VALUE = 0.55


def _build_sink_window_trigger(dtype, seed=0):
    """Deterministically build a single-sequence decode call that trips the
    sink + sliding-window ``inf*0`` NaN. Tensors are built on CPU."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    nq = _SINKWIN_NUM_QUERY_HEADS
    nkv = _SINKWIN_NUM_KV_HEADS
    hd = _SINKWIN_HEAD_SIZE
    bs = _SINKWIN_BLOCK_SIZE
    kv_len = _SINKWIN_KV_LEN
    win_start = kv_len - _SINKWIN_WINDOW_LEFT
    num_blocks = (kv_len + bs - 1) // bs

    q = torch.randn(1, nq, hd, generator=gen, device="cpu")
    k = torch.randn(num_blocks, bs, nkv, hd, generator=gen, device="cpu") * 0.5
    v = torch.randn(num_blocks, bs, nkv, hd, generator=gen, device="cpu")

    def set_logit(kv_head, col, target, qhat, qnorm):
        amp = target / (_SINKWIN_SCALE * qnorm)
        k[col // bs, col % bs, kv_head] = amp * qhat

    for kvh in range(nkv):
        qv = q[0, kvh * _SINKWIN_GQA].clone()
        qnorm = float(qv.norm()) + 1e-6
        qhat = qv / qnorm
        for col in range(win_start, kv_len):
            sg = (col % _SINKWIN_TILE_K) // _SINKWIN_SUBW
            set_logit(kvh, col, _SINKWIN_SG_LOGIT[sg], qhat, qnorm)
        # first masked out-of-window column adjacent to the window (sg0):
        set_logit(kvh, win_start - 1, _SINKWIN_MASKED_COL_LOGIT, qhat, qnorm)

    block_table = torch.arange(num_blocks, dtype=torch.int32,
                               device="cpu").view(1, num_blocks)
    sink = torch.full((nq,), _SINKWIN_SINK_VALUE, device="cpu")
    return q.to(dtype), k.to(dtype), v.to(dtype), block_table, sink.to(dtype)

def _run_sink_window_kernel(q, k, v, block_table, sink, use_graph=False):
    kv_len = _SINKWIN_KV_LEN
    cu = torch.tensor([0, 1], dtype=torch.int32, device="xpu")
    seqused_k = torch.tensor([kv_len], dtype=torch.int32, device="xpu")
    q, k, v = q.to("xpu"), k.to("xpu"), v.to("xpu")
    block_table = block_table.to("xpu")
    sink = sink.to("xpu") if sink is not None else None

    def run(q_in):
        return flash_attn_varlen_func(
            q_in, k, v,
            1,                       # max_seqlen_q (pure decode)
            cu,
            kv_len,                  # max_seqlen_k
            seqused_k=seqused_k,
            softmax_scale=_SINKWIN_SCALE,
            causal=True,
            block_table=block_table,
            window_size=[_SINKWIN_WINDOW_LEFT, 0],
            s_aux=sink,
        )

    if not use_graph:
        return run(q)
    return run_with_xpu_graph(run, [q])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half], ids=format_tc)
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_decode_sink_sliding_window_no_nan(dtype, seed, use_graph):
    """Synthetic sink + small sliding-window decode reproducing the ``inf*0``
    NaN on the unpatched kernel (512 NaNs, 5/5 seeds). The patched kernel must
    emit no NaN/Inf and a finite, bounded output.

    The trigger deliberately drives degenerate per-subgroup logits to force the
    ``inf*0`` path, so tight numerical parity is not meaningful here; the
    assertion is "no NaN/Inf and a sane, bounded softmax average of v".
    """
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")

    q, k, v, block_table, sink = _build_sink_window_trigger(dtype, seed)
    output = _run_sink_window_kernel(q, k, v, block_table, sink,
                                     use_graph=use_graph).float()

    n_nan = int(torch.isnan(output).sum())
    assert n_nan == 0, (f"kernel produced {n_nan} NaN (sink + sliding window "
                        f"inf*0 regression, dtype={dtype}, seed={seed})")
    assert not torch.isinf(output).any(), "kernel produced Inf"

    # Output is a convex combination of value rows, so it must stay within the
    # magnitude of the V it averages -- an inf-poisoned / unnormalized result
    # would blow past this bound.
    v_absmax = v.float().abs().max().item()
    assert output.abs().max().item() <= v_absmax + 1e-1, (
        f"output magnitude {output.abs().max().item():.3f} exceeds |v| "
        f"{v_absmax:.3f} -> not a valid softmax average")

    if use_graph:
        eager_output = _run_sink_window_kernel(q, k, v, block_table,
                                               sink).float()
        torch.testing.assert_close(output, eager_output, atol=0, rtol=0)
    torch.xpu.empty_cache()


@pytest.mark.parametrize(
    "head_size,block_size,num_heads,window_size,sink_mode,num_splits_kv",
    [
        # Local + Sink (gpt-oss-20b shape) with distinct per-head sinks.
        pytest.param(64, 64, (64, 8), (127, 0), "distinct", 1,
                     id="local-sink-h64-b64-s1"),
        pytest.param(64, 64, (64, 8), (127, 0), "distinct", 4,
                     id="local-sink-h64-b64-s4"),
        # Huge positive sink >> logits (tests fmax(rA_max, sink_log2) rescale).
        pytest.param(64, 64, (16, 2), (127, 0), "dominant", 1,
                     id="dominant-sink-h64-b64-s1"),
        pytest.param(64, 64, (16, 2), (127, 0), "dominant", 4,
                     id="dominant-sink-h64-b64-s4"),
        # -inf sink must not emit NaN and must match the no-sink reference.
        pytest.param(64, 64, (16, 2), (127, 0), "neg_inf", 1,
                     id="neginf-sink-h64-b64-s1"),
        # ReduceK == 1 (block_size=16) with distinct per-head sinks.
        pytest.param(128, 16, (8, 1), (-1, -1), "distinct", 1,
                     id="reducek1-sink-h128-b16-s1"),
        # Partial-tail qgroup=16 (12 < 16) with ReduceSGQ > 1 SLM row padding.
        pytest.param(256, 64, (12, 1), (-1, -1), "distinct", 1,
                     id="q16-tail-sink-h256-b64-s1"),
        pytest.param(256, 64, (12, 1), (-1, -1), "distinct", 4,
                     id="q16-tail-sink-h256-b64-s4"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half], ids=format_tc)
@torch.inference_mode()
def test_decode_sink_post_reduce_edge_cases(
    head_size: int,
    block_size: int,
    num_heads: tuple[int, int],
    window_size: tuple[int, int],
    sink_mode: str,
    num_splits_kv: int,
    dtype: torch.dtype,
) -> None:
    """Verify post-reduce sink folding, LSE, and SLM padding edge cases."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(1234)

    num_q_heads, num_kv_heads = num_heads
    kv_len = 2560 if num_splits_kv > 1 else 256
    num_blocks = (kv_len + block_size - 1) // block_size + 4
    scale = head_size**-0.5

    q = torch.randn(1, num_q_heads, head_size, dtype=dtype)
    k = torch.randn(num_blocks, block_size, num_kv_heads, head_size,
                    dtype=dtype) * 0.5
    v = torch.randn(num_blocks, block_size, num_kv_heads, head_size,
                    dtype=dtype)
    cu_q = torch.tensor([0, 1], dtype=torch.int32)
    seqused_k = torch.tensor([kv_len], dtype=torch.int32)
    block_table = torch.arange(
        (kv_len + block_size - 1) // block_size, dtype=torch.int32).view(1, -1)

    if sink_mode == "distinct":
        sink = torch.linspace(-2.0, 3.0, num_q_heads, dtype=dtype)
    elif sink_mode == "dominant":
        sink = torch.full((num_q_heads, ), 40.0, dtype=dtype)
    else:
        assert sink_mode == "neg_inf"
        sink = torch.full((num_q_heads, ), float("-inf"), dtype=dtype)

    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        1,
        cu_q,
        kv_len,
        seqused_k=seqused_k,
        softmax_scale=scale,
        causal=True,
        block_table=block_table,
        window_size=window_size,
        s_aux=sink,
        return_softmax_lse=True,
        num_splits_kv=num_splits_kv,
    )

    assert not torch.isnan(out).any(), "output contains NaN"
    assert not torch.isinf(out).any(), "output contains Inf"
    assert not torch.isnan(lse).any(), "lse contains NaN"
    assert not torch.isinf(lse).any(), "lse contains Inf"

    ref_sink = None if sink_mode == "neg_inf" else sink
    ref_out = ref_paged_attn(
        query=q,
        key_cache=k,
        value_cache=v,
        query_lens=[1],
        kv_lens=[kv_len],
        block_tables=block_table,
        scale=scale,
        casual=True,
        is_paged=True,
        sink=ref_sink,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        dtype=dtype,
    )
    ref_lse = ref_paged_decode_softmax_lse(
        query=q,
        key_cache=k,
        kv_lens=[kv_len],
        block_tables=block_table,
        scale=scale,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        sink=ref_sink,
    )

    atol = 2e-2 if dtype == torch.bfloat16 else 1e-2
    rtol = 1e-2
    torch.testing.assert_close(out.float(), ref_out.float(),
                               atol=atol, rtol=rtol)
    torch.testing.assert_close(lse.float(), ref_lse.float(),
                               atol=2e-2, rtol=1e-2)
    torch.xpu.empty_cache()


def _dynamic_causal_inputs(dtype,
                           head_size,
                           paged,
                           query_lens=(1, 5, 7),
                           kv_lens=(9, 12, 7)):
    query_lens, kv_lens = list(query_lens), list(kv_lens)
    num_query_heads, num_kv_heads = 4, 2
    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype,
                        device="xpu")
    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32,
                                 device="xpu").cumsum(0, dtype=torch.int32)

    if not paged:
        key = torch.randn(sum(kv_lens),
                          num_kv_heads,
                          head_size,
                          dtype=dtype,
                          device="xpu")
        value = torch.randn_like(key)
        cu_kv_lens = torch.tensor([0] + kv_lens,
                                  dtype=torch.int32,
                                  device="xpu").cumsum(0, dtype=torch.int32)
        return (query, key, value, query_lens, kv_lens, cu_query_lens,
                cu_kv_lens, None, None)

    block_size = 64
    blocks_per_seq = [(length + block_size - 1) // block_size
                      for length in kv_lens]
    key = torch.randn(sum(blocks_per_seq),
                      block_size,
                      num_kv_heads,
                      head_size,
                      dtype=dtype,
                      device="xpu")
    value = torch.randn_like(key)
    block_table = torch.zeros(len(kv_lens),
                              max(blocks_per_seq),
                              dtype=torch.int32,
                              device="xpu")
    next_block = 0
    for seq, count in enumerate(blocks_per_seq):
        block_table[seq, :count] = torch.arange(next_block,
                                                next_block + count,
                                                dtype=torch.int32,
                                                device="xpu")
        next_block += count
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device="xpu")
    return (query, key, value, query_lens, kv_lens, cu_query_lens, None,
            seqused_k, block_table)


def _dynamic_causal_reference(query, key, value, query_lens, kv_lens,
                              block_table, dynamic_causal, window_size,
                              dtype):
    outputs = []
    query_start = 0
    kv_start = 0
    for seq, (query_len, kv_len) in enumerate(zip(query_lens, kv_lens)):
        query_slice = query[query_start:query_start + query_len]
        if block_table is None:
            key_slice = key[kv_start:kv_start + kv_len]
            value_slice = value[kv_start:kv_start + kv_len]
            table = torch.zeros((1, 1), dtype=torch.int32, device=query.device)
        else:
            key_slice = key
            value_slice = value
            table = block_table[seq:seq + 1]
        outputs.append(
            ref_paged_attn(query=query_slice,
                           key_cache=key_slice,
                           value_cache=value_slice,
                           query_lens=[query_len],
                           kv_lens=[kv_len],
                           block_tables=table,
                           scale=query.shape[-1]**-0.5,
                           casual=bool(dynamic_causal[seq]),
                           is_paged=block_table is not None,
                           window_size_left=window_size[0],
                           window_size_right=window_size[1],
                           dtype=dtype))
        query_start += query_len
        kv_start += kv_len
    return torch.cat(outputs)


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("window_size", [(-1, -1), (31, 0)])
@pytest.mark.parametrize("head_size", [64, 256])
@pytest.mark.parametrize("dtype", DTYPES, ids=format_tc)
@torch.inference_mode()
def test_dynamic_causal_varlen(paged, window_size, head_size, dtype):
    """One launch must honor mixed, all-causal, and all-bidirectional masks."""
    if _is_xe3p():
        pytest.skip("dynamic_causal is not supported by the XE3P kernel")
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(2026)
    inputs = _dynamic_causal_inputs(dtype, head_size, paged)
    (query, key, value, query_lens, kv_lens, cu_query_lens, cu_kv_lens,
     seqused_k, block_table) = inputs

    for causal_values in ([1, 0, 1], [1, 1, 1], [0, 0, 0]):
        dynamic_causal = torch.tensor(causal_values,
                                      dtype=torch.int32,
                                      device="xpu")
        output = flash_attn_varlen_func(
            query,
            key,
            value,
            max(query_lens),
            cu_query_lens,
            max(kv_lens),
            cu_seqlens_k=cu_kv_lens,
            seqused_k=seqused_k,
            softmax_scale=head_size**-0.5,
            causal=causal_values == [0, 0, 0],
            block_table=block_table,
            window_size=list(window_size),
            dynamic_causal=dynamic_causal,
        )
        reference_window = ((window_size[0], window_size[0])
                            if window_size[1] == 0 else window_size)
        reference = _dynamic_causal_reference(
            query, key, value, query_lens, kv_lens, block_table,
            causal_values, reference_window, dtype)
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("head_size", [64, 256])
@torch.inference_mode()
def test_dynamic_causal_window_multi_tile(paged, head_size):
    """Causal sequences must stop at the diagonal under a symmetric window."""
    if _is_xe3p():
        pytest.skip("dynamic_causal is not supported by the XE3P kernel")
    torch.set_default_device("xpu")
    torch.manual_seed(2028)
    query_lens, kv_lens = [300, 129, 257], [300, 200, 400]
    (query, key, value, query_lens, kv_lens, cu_q, cu_k, seqused_k,
     block_table) = _dynamic_causal_inputs(torch.bfloat16, head_size, paged,
                                           query_lens, kv_lens)
    for causal_values in ([1, 0, 1], [0, 1, 0], [1, 1, 1]):
        output = flash_attn_varlen_func(
            query,
            key,
            value,
            max(query_lens),
            cu_q,
            max(kv_lens),
            cu_seqlens_k=cu_k,
            seqused_k=seqused_k,
            block_table=block_table,
            window_size=[64, 0],
            dynamic_causal=torch.tensor(causal_values,
                                        dtype=torch.int32,
                                        device="xpu"),
        )
        reference = _dynamic_causal_reference(query, key, value, query_lens,
                                              kv_lens, block_table,
                                              causal_values, (64, 64),
                                              torch.bfloat16)
        torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("paged", [False, True])
@torch.inference_mode()
def test_legacy_causal_window_remains_one_sided(paged):
    torch.set_default_device("xpu")
    torch.manual_seed(2027)
    inputs = _dynamic_causal_inputs(torch.bfloat16, 64, paged)
    (query, key, value, query_lens, kv_lens, cu_q, cu_k, seqused_k,
     block_table) = inputs
    output = flash_attn_varlen_func(query,
                                    key,
                                    value,
                                    max(query_lens),
                                    cu_q,
                                    max(kv_lens),
                                    cu_seqlens_k=cu_k,
                                    seqused_k=seqused_k,
                                    causal=True,
                                    block_table=block_table,
                                    window_size=[31, 0])
    reference = _dynamic_causal_reference(query, key, value, query_lens,
                                          kv_lens, block_table, [1, 1, 1],
                                          (31, 0), torch.bfloat16)
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "dynamic_causal,error",
    [
        (lambda: torch.tensor([1, 0], dtype=torch.int64, device="xpu"),
         "dtype torch.int32"),
        (lambda: torch.tensor([[1, 0]], dtype=torch.int32, device="xpu"),
         "1-D tensor"),
        (lambda: torch.tensor([1], dtype=torch.int32, device="xpu"),
         "length must equal"),
        (lambda: torch.zeros(4, dtype=torch.int32, device="xpu")[::2],
         "contiguous"),
        (lambda: torch.tensor([1, 0], dtype=torch.int32, device="cpu"),
         "XPU"),
    ],
)
@torch.inference_mode()
def test_dynamic_causal_validation(dynamic_causal, error):
    torch.set_default_device("xpu")
    inputs = _dynamic_causal_inputs(torch.bfloat16, 64, False)
    query, key, value, query_lens, kv_lens, cu_q, cu_k, _, _ = inputs
    with pytest.raises(RuntimeError, match=error):
        flash_attn_varlen_func(query,
                               key,
                               value,
                               max(query_lens),
                               cu_q,
                               max(kv_lens),
                               cu_seqlens_k=cu_k,
                               dynamic_causal=dynamic_causal())


@torch.inference_mode()
def test_dynamic_causal_missing_kernel_does_not_fallback(monkeypatch):
    torch.set_default_device("xpu")
    inputs = _dynamic_causal_inputs(torch.bfloat16, 64, False)
    query, key, value, query_lens, kv_lens, cu_q, cu_k, _, _ = inputs

    def missing_kernel(*args):
        raise RuntimeError("kernel configuration was not compiled")

    monkeypatch.setattr(torch.ops._vllm_fa2_C, "varlen_fwd", missing_kernel)
    with pytest.raises(RuntimeError, match="not compiled"):
        flash_attn_varlen_func(
            query,
            key,
            value,
            max(query_lens),
            cu_q,
            max(kv_lens),
            cu_seqlens_k=cu_k,
            dynamic_causal=torch.tensor([1, 0, 1],
                                        dtype=torch.int32,
                                        device="xpu"),
        )


@torch.inference_mode()
def test_dynamic_causal_xpu_graph_replay():
    if _is_xe3p():
        pytest.skip("dynamic_causal is not supported by the XE3P kernel")
    torch.set_default_device("xpu")
    inputs = _dynamic_causal_inputs(torch.bfloat16, 64, False)
    query, key, value, query_lens, kv_lens, cu_q, cu_k, _, _ = inputs
    dynamic_causal = torch.tensor([1, 0, 1],
                                  dtype=torch.int32,
                                  device="xpu")
    output = torch.empty_like(query)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        flash_attn_varlen_func(query,
                               key,
                               value,
                               max(query_lens),
                               cu_q,
                               max(kv_lens),
                               cu_seqlens_k=cu_k,
                               out=output,
                               dynamic_causal=dynamic_causal)
    torch.xpu.synchronize()

    dynamic_causal.copy_(torch.tensor([0, 1, 0],
                                      dtype=torch.int32,
                                      device="xpu"))
    graph.replay()
    torch.xpu.synchronize()
    reference = _dynamic_causal_reference(query, key, value, query_lens,
                                          kv_lens, None, [0, 1, 0],
                                          (-1, -1), torch.bfloat16)
    torch.testing.assert_close(output, reference, atol=2e-2, rtol=2e-2)


def _is_xe2() -> bool:
    if not torch.xpu.is_available():
        return False
    return bool(torch.ops._xpu_C.is_xe2_arch(0))


def _is_xe3p() -> bool:
    return torch.xpu.is_available() and bool(
        torch.ops._xpu_C.is_cri(0) or torch.ops._xpu_C.is_nvl_p(0))


def _bidir_inputs(seqs, head_size, block_size):
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(0)

    num_query_heads, num_kv_heads, num_blocks = 8, 2, 1024
    dtype = torch.bfloat16
    query_lens = [q_len for q_len, _, _ in seqs]
    kv_lens = [kv_len for _, kv_len, _ in seqs]
    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=dtype)
    value_cache = torch.randn_like(key_cache)
    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)
    max_num_blocks_per_seq = (max(kv_lens) + block_size - 1) // block_size
    block_tables = torch.randint(0,
                                 num_blocks,
                                 (len(seqs), max_num_blocks_per_seq),
                                 dtype=torch.int32)
    range_rows = []
    for q_len, kv_len, ranges in seqs:
        for pos in range(kv_len - q_len, kv_len):
            range_rows.append(
                next(((s, e) for s, e in ranges if s <= pos <= e), (-1, -1)))
    bidir_range = torch.tensor(range_rows, dtype=torch.int32)
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32)
    return (query, key_cache, value_cache, cu_query_lens, seqused_k,
            block_tables, bidir_range)


def _ref_bidir_attn(query, key_cache, value_cache, seqs, block_tables, scale,
                    window_left, clamp):
    """fp32 reference: the causal (and window) mask widened by the ranges."""
    _, block_size, num_kv_heads, head_size = key_cache.shape
    outputs = []
    start = 0
    for i, (q_len, kv_len, ranges) in enumerate(seqs):
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        blocks = block_tables[i, :num_kv_blocks].long()
        k = key_cache[blocks].reshape(-1, num_kv_heads, head_size)[:kv_len]
        v = value_cache[blocks].reshape(-1, num_kv_heads, head_size)[:kv_len]
        q = query[start:start + q_len].float()
        group = q.shape[1] // num_kv_heads
        k = k.float().repeat_interleave(group, dim=1)
        v = v.float().repeat_interleave(group, dim=1)
        q_pos = torch.arange(kv_len - q_len, kv_len)[:, None]
        k_pos = torch.arange(kv_len)[None, :]
        keep = k_pos <= q_pos
        in_window = torch.ones_like(keep)
        if window_left >= 0:
            in_window = q_pos - k_pos <= window_left
        same_range = torch.zeros_like(keep)
        for r_start, r_end in ranges:
            same_range |= ((q_pos >= r_start) & (q_pos <= r_end) &
                           (k_pos >= r_start) & (k_pos <= r_end))
        if clamp:
            keep = (keep | same_range) & in_window
        else:
            keep = (keep & in_window) | same_range
        attn = torch.einsum("qhd,khd->hqk", q, k) * scale
        attn.masked_fill_(~keep, float("-inf"))
        outputs.append(torch.einsum("hqk,khd->qhd", attn.softmax(-1), v))
        start += q_len
    return torch.cat(outputs)


@pytest.mark.skipif(not (_is_xe2() or _is_xe3p()),
                    reason="bidir_range needs the XE2 or XE3 chunk prefill "
                    "kernels")
@pytest.mark.parametrize("seqs", BIDIR_CASES)
@pytest.mark.parametrize("head_size,window_size,clamp", BIDIR_KERNELS)
@pytest.mark.parametrize("block_size", [16, 64])
@torch.inference_mode()
def test_varlen_paged_bidir(seqs, head_size, window_size, clamp, block_size,
                            monkeypatch):
    """A query inside a range attends to the whole range, others stay causal."""
    xe3p = _is_xe3p()
    if not xe3p and block_size == 16 and head_size > 128:
        pytest.skip("default paged-decode config has no page-16 tuple "
                    "for head sizes above 128")
    import vllm_xpu_kernels.flash_attn_interface as fai

    def _no_spec_decode(*args, **kwargs):
        raise AssertionError("bidir_range must bypass the spec-decode path")

    def _no_fallback(*args, **kwargs):
        raise AssertionError("local-mask kernel was not compiled")

    monkeypatch.setattr(fai, "_spec_decode_varlen_fwd", _no_spec_decode)
    monkeypatch.setattr(fai, "_fallback_varlen_attn", _no_fallback)
    (query, key_cache, value_cache, cu_query_lens, seqused_k, block_tables,
     bidir_range) = _bidir_inputs(seqs, head_size, block_size)
    scale = head_size**-0.5
    # On XE3 the decode rows of a mixed batch run in the decode kernel. There
    # are no hd192 or hd256 page-16 decode tuples in the default conf: those
    # decode in prefill.
    is_mix_batch = (xe3p and head_size != 192
                    and not (head_size == 256 and block_size == 16))

    output = flash_attn_varlen_func(query,
                                    key_cache,
                                    value_cache,
                                    max(q_len for q_len, _, _ in seqs),
                                    cu_query_lens,
                                    max(kv_len for _, kv_len, _ in seqs),
                                    seqused_k=seqused_k,
                                    softmax_scale=scale,
                                    causal=True,
                                    window_size=window_size,
                                    block_table=block_tables,
                                    is_mix_batch=is_mix_batch,
                                    bidir_range=bidir_range,
                                    bidir_clamp=clamp)

    ref_output = _ref_bidir_attn(query, key_cache, value_cache, seqs,
                                 block_tables, scale, window_size[0], clamp)
    torch.testing.assert_close(output.float(),
                               ref_output,
                               atol=2e-2,
                               rtol=1e-2)


@pytest.mark.parametrize("seqs", BIDIR_CASES)
@pytest.mark.parametrize("window_size,clamp", [((-1, -1), False),
                                               ((127, 0), False),
                                               ((127, 0), True)])
@torch.inference_mode()
def test_varlen_bidir_fallback(seqs, window_size, clamp):
    """The PyTorch fallback applies bidir_range like the kernels."""
    import vllm_xpu_kernels.flash_attn_interface as fai

    head_size = 128
    (query, key_cache, value_cache, cu_query_lens, seqused_k, block_tables,
     bidir_range) = _bidir_inputs(seqs, head_size, block_size=16)
    scale = head_size**-0.5

    output, _ = fai._fallback_varlen_attn(query,
                                          key_cache,
                                          value_cache,
                                          cu_query_lens,
                                          None,
                                          seqused_k,
                                          block_tables,
                                          scale,
                                          True,
                                          window_size,
                                          0.0,
                                          bidir_range=bidir_range,
                                          bidir_clamp=clamp)

    ref_output = _ref_bidir_attn(query, key_cache, value_cache, seqs,
                                 block_tables, scale, window_size[0], clamp)
    torch.testing.assert_close(output.float(),
                               ref_output,
                               atol=2e-2,
                               rtol=1e-2)


# Pages of 192 and 576 keys hold a non-power-of-two number of K tiles.
NON_POW2_PAGE_SIZES = [192, 576]


NON_POW2_PAGE_MASKS = [
    pytest.param(False, (-1, -1), id="global"),
    pytest.param(True, (-1, -1), id="causal"),
    # The window starts Q tiles inside a page.
    pytest.param(True, (200, -1), id="window"),
]


# Over 2048 keys: global head-128 attention leaves the persistent scheduler.
NON_POW2_PAGE_SEQ_LENS = [(600, 2600), (300, 1500)]


# Causal tiles over 8K keys end with a work-group join of their subgroups.
CAUSAL_LONG_KV_SEQ_LENS = [(256, 8448), (17, 9000)]


# Head-256 short causal queries take the small tile (see policy_dispatch_impl).
SHORT_Q_HEAD256_SEQ_LENS = [
    [(16, 16)] * 8,
    [(64, 2048), (1, 300), (33, 33)],
    [(512, 1024), (5, 5), (300, 300)],
    [(65, 65), (128, 128)],
]


SHORT_Q_HEAD256_LSE_SEQ_LENS = [[(17, 73), (130, 211), (9, 9)],
                                [(17, 1500), (64, 64)]]


# Head-128 causal batches for each causal_tile_rows() tile (64, 128, 256 rows).
CAUSAL_TILES_HEAD128_SEQ_LENS = [
    [(100, 100), (37, 60)],
    [(129, 463), (5, 18)],
    [(300, 1500), (17, 73)],
]


# Head-256 causal GQA groups of 8+ query heads share each Q tile (GQA fusion).
# Each batch takes one branch of use_gqa_fusion on devices of 32-64 Xe cores.
GQA_FUSED_HEAD256_CASES = [
    # short queries behind longer KV: a fused tile per core
    ((16, 2), [(16, 80)] * 31 + [(9, 9)]),
    ((64, 4), [(5, 5), (64, 2048), (1, 300), (33, 33)]),
    # longer queries: 6+ waves of fused tiles
    ((32, 1), [(130, 1100), (17, 17), (300, 300), (512, 512)] * 3),
    # short prompts: the fused tiles fill one wave
    ((16, 2), [(16, 16)] * 63 + [(9, 9)]),
]


@pytest.mark.parametrize("block_size", NON_POW2_PAGE_SIZES)
@pytest.mark.parametrize("is_casual,window_size", NON_POW2_PAGE_MASKS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@torch.inference_mode()
def test_varlen_paged_non_pow2_page_tiles(
    block_size: int,
    is_casual: bool,
    window_size: tuple[int, int],
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_xpu_kernels.flash_attn_interface as fai

    def _no_fallback(*args, **kwargs):
        raise AssertionError("unexpected fallback to PyTorch reference")

    monkeypatch.setattr(fai, "_fallback_varlen_attn", _no_fallback)
    test_varlen_with_paged_kv(seq_lens=NON_POW2_PAGE_SEQ_LENS,
                              num_heads=(8, 2),
                              head_size=128,
                              window_size=window_size,
                              dtype=dtype,
                              block_size=block_size,
                              soft_cap=None,
                              num_blocks=64,
                              fa_version=2,
                              q_dtype=None,
                              is_sink=False,
                              is_casual=is_casual,
                              is_paged=True,
                              fp8_dtype=None,
                              stride_pad=0)


@pytest.mark.parametrize("block_size", NON_POW2_PAGE_SIZES)
@pytest.mark.parametrize("is_casual", [False, True], ids=["global", "causal"])
@torch.inference_mode()
def test_varlen_paged_non_pow2_page_tiles_lse(
    block_size: int,
    is_casual: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_xpu_kernels.flash_attn_interface as fai

    def _no_fallback(*args, **kwargs):
        raise AssertionError("unexpected fallback to PyTorch reference")

    monkeypatch.setattr(fai, "_fallback_varlen_attn", _no_fallback)
    test_varlen_with_paged_kv_softmax_lse(seq_lens=NON_POW2_PAGE_SEQ_LENS,
                                          head_size=128,
                                          block_size=block_size,
                                          extra=(is_casual, (-1, -1), False))


@pytest.mark.parametrize("head_size", [64, 128, 256])
@pytest.mark.parametrize("is_paged", [True, False])
@torch.inference_mode()
def test_varlen_causal_long_kv_join(
    head_size: int,
    is_paged: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_xpu_kernels.flash_attn_interface as fai

    def _no_fallback(*args, **kwargs):
        raise AssertionError("unexpected fallback to PyTorch reference")

    monkeypatch.setattr(fai, "_fallback_varlen_attn", _no_fallback)
    test_varlen_with_paged_kv(seq_lens=CAUSAL_LONG_KV_SEQ_LENS,
                              num_heads=(8, 2),
                              head_size=head_size,
                              window_size=(-1, -1),
                              dtype=torch.bfloat16,
                              block_size=64,
                              soft_cap=None,
                              num_blocks=2048,
                              fa_version=2,
                              q_dtype=None,
                              is_sink=False,
                              is_casual=True,
                              is_paged=is_paged,
                              fp8_dtype=None,
                              stride_pad=0,
                              nonpaged_gqa=True)


@torch.inference_mode()
def test_varlen_paged_causal_long_kv_join_lse(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import vllm_xpu_kernels.flash_attn_interface as fai

    def _no_fallback(*args, **kwargs):
        raise AssertionError("unexpected fallback to PyTorch reference")

    monkeypatch.setattr(fai, "_fallback_varlen_attn", _no_fallback)
    test_varlen_with_paged_kv_softmax_lse(seq_lens=CAUSAL_LONG_KV_SEQ_LENS,
                                          head_size=128,
                                          block_size=64,
                                          extra=(True, (-1, -1), False))


@pytest.mark.parametrize("seq_lens", SHORT_Q_HEAD256_SEQ_LENS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("fp8_dtype", FP8KV, ids=format_tc)
@pytest.mark.parametrize("is_paged", [True, False])
@torch.inference_mode()
def test_varlen_causal_short_q_head256(
    seq_lens: list[tuple[int, int]],
    dtype: torch.dtype,
    fp8_dtype: Optional[torch.dtype],
    is_paged: bool,
) -> None:
    test_varlen_with_paged_kv(seq_lens=seq_lens,
                              num_heads=(8, 2),
                              head_size=256,
                              window_size=(-1, -1),
                              dtype=dtype,
                              block_size=64,
                              soft_cap=None,
                              num_blocks=2048,
                              fa_version=2,
                              q_dtype=None,
                              is_sink=False,
                              is_casual=True,
                              is_paged=is_paged,
                              fp8_dtype=fp8_dtype,
                              stride_pad=0,
                              nonpaged_gqa=True)


@pytest.mark.parametrize("seq_lens", SHORT_Q_HEAD256_LSE_SEQ_LENS)
@torch.inference_mode()
def test_varlen_paged_causal_short_q_head256_lse(
        seq_lens: list[tuple[int, int]]) -> None:
    test_varlen_with_paged_kv_softmax_lse(seq_lens=seq_lens,
                                          head_size=256,
                                          block_size=64,
                                          extra=(True, (-1, -1), False))


@pytest.mark.parametrize("seq_lens", CAUSAL_TILES_HEAD128_SEQ_LENS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("fp8_dtype", FP8KV, ids=format_tc)
@pytest.mark.parametrize("is_paged", [True, False])
@torch.inference_mode()
def test_varlen_causal_tiles_head128(
    seq_lens: list[tuple[int, int]],
    dtype: torch.dtype,
    fp8_dtype: Optional[torch.dtype],
    is_paged: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_xpu_kernels.flash_attn_interface as fai

    def _no_fallback(*args, **kwargs):
        raise AssertionError("unexpected fallback to PyTorch reference")

    monkeypatch.setattr(fai, "_fallback_varlen_attn", _no_fallback)
    test_varlen_with_paged_kv(seq_lens=seq_lens,
                              num_heads=(8, 2),
                              head_size=128,
                              window_size=(-1, -1),
                              dtype=dtype,
                              block_size=64,
                              soft_cap=None,
                              num_blocks=2048,
                              fa_version=2,
                              q_dtype=None,
                              is_sink=False,
                              is_casual=True,
                              is_paged=is_paged,
                              fp8_dtype=fp8_dtype,
                              stride_pad=0,
                              nonpaged_gqa=True)


@pytest.mark.parametrize("seq_lens", CAUSAL_TILES_HEAD128_SEQ_LENS)
@torch.inference_mode()
def test_varlen_paged_causal_tiles_head128_lse(
    seq_lens: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vllm_xpu_kernels.flash_attn_interface as fai

    def _no_fallback(*args, **kwargs):
        raise AssertionError("unexpected fallback to PyTorch reference")

    monkeypatch.setattr(fai, "_fallback_varlen_attn", _no_fallback)
    test_varlen_with_paged_kv_softmax_lse(seq_lens=seq_lens,
                                          head_size=128,
                                          block_size=64,
                                          extra=(True, (-1, -1), False))


@pytest.mark.parametrize("num_heads,seq_lens", GQA_FUSED_HEAD256_CASES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("stride_pad", [0, 32])
@pytest.mark.parametrize("is_paged", [True, False])
@torch.inference_mode()
def test_varlen_causal_gqa_fused_head256(
    num_heads: tuple[int, int],
    seq_lens: list[tuple[int, int]],
    dtype: torch.dtype,
    stride_pad: int,
    is_paged: bool,
) -> None:
    test_varlen_with_paged_kv(seq_lens=seq_lens,
                              num_heads=num_heads,
                              head_size=256,
                              window_size=(-1, -1),
                              dtype=dtype,
                              block_size=64,
                              soft_cap=None,
                              num_blocks=2048,
                              fa_version=2,
                              q_dtype=None,
                              is_sink=False,
                              is_casual=True,
                              is_paged=is_paged,
                              fp8_dtype=None,
                              stride_pad=stride_pad,
                              nonpaged_gqa=True)
