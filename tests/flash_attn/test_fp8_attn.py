# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for full FP8 attention (fp8 Q/K/V -> fp8 Q*K and P*V GEMMs).

Both the paged-decode kernel (query_len == 1) and the chunk-prefill kernel
(query_len > 1) share the same full-fp8 datapath. The reference is the
standalone FP8 attention model in ``fp8_attention_ref`` (defined below) which
quantizes Q/K/V through fp8 and rounds the softmax probabilities through fp8
before the P @ V matmul (matching the kernel's fp8 P packing).

Full FP8 attention is implemented for XE3 only (SYCL_INTEL_TARGET == 35),
dispatched through ``is_xe3p_arch() == is_cri() || is_nvl_p()``.
"""

import functools
import math
from typing import Optional

import pytest
import torch

import vllm_xpu_kernels._C  # noqa: F401
import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.utils import REF_DEVICE, format_tc
from vllm_xpu_kernels.flash_attn_interface import flash_attn_varlen_func

# ---------------------------------------------------------------------------
# Standalone FP8 attention reference (adapted from flash_attn.cute.testing).
#
# The FP8 path quantizes Q/K/V through torch.float8_e4m3fn, computes reference
# attention in bf16/fp32, and optionally rounds the softmax probabilities
# through FP8 before the P @ V matmul.
# ---------------------------------------------------------------------------
FP8_DTYPE = torch.float8_e4m3fn
FP8_REF_DTYPE = torch.bfloat16

#override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "fp8_dtype": [torch.float8_e4m3fn],
        "o_dtype": [torch.bfloat16],
    },
    "test_chunk_prefill_full_fp8": {
        "fp8_dtype": [torch.float8_e4m3fn],
        "o_dtype": [torch.bfloat16],
        "is_causal": [True],
    },
    "test_paged_decode_full_fp8_head256": {
        "fp8_dtype": [torch.float8_e4m3fn],
        "o_dtype": [torch.bfloat16],
        "num_heads": [(1, 1), (16, 1)],
        "block_size": [64],
    },
    "test_paged_decode_full_fp8_softmax_lse": {
        "fp8_dtype": [torch.float8_e4m3fn],
        "num_heads": [(8, 1), (16, 1)],
        "num_splits_kv": [1, 8],
        "window_left,use_sink": [(None, False), (None, True)],
    },
    "test_chunk_prefill_full_fp8_softmax_lse": {
        "fp8_dtype": [torch.float8_e4m3fn],
        "num_heads": [(8, 2)],
    },
    "test_chunk_prefill_full_fp8_causal_tail_first": {
        "head_size,query_lens,kv_lens": [
            (128, [300, 37, 700, 129, 513], [300, 1000, 1500, 129, 600]),
        ],
        "is_paged": [True],
    },
    "test_paged_decode_packed_kv_cache": {
        "head_size": [128, 256],
        "prec": ["bf16", "fp8kv", "fp8"],
        "heads": [(16, 1), (16, 2)],
        "cross_layer_gap": [False],
        "num_splits_kv": [2],
    },
    "test_paged_decode_head_major_lb2hnc_kv_cache": {
        "head_size": [128, 256],
        "prec": ["bf16", "fp8kv", "fp8"],
        "heads": [(16, 2), (64, 4)],
    },
    "test_paged_decode_head_major_lbhn2c_kv_cache": {
        "head_size": [128, 256],
        "prec": ["bf16", "fp8kv", "fp8"],
        "heads": [(16, 2), (64, 8)],
    },
    "test_paged_decode_sink_epilogue_edge_cases": {
        "case": [
            ("bf16", 128, 32, 4, 512, 120.0, 2, False),
            ("bf16", 256, 64, 4, 64, 5.0, 1, True),
            ("fp8", 128, 32, 4, 512, 20.0, 2, False),
        ],
    },
    "test_chunk_prefill_full_fp8_large_batch_offsets": {
        "head_size,is_paged,is_causal,return_lse": [
            (256, True, True, True),
        ],
    },
    "test_chunk_prefill_full_fp8_large_surface_height": {
        "case": [
            # head 128 lb2hnc causal (PreloadK DTiles=1, 2 sub-surfaces)
            (128, (16, 4), 64, "lb2hnc", True, None, False, [(384, 768),
                                                             (64, 512)]),
            # head 256 lb2hnc causal non-pow2 Hkv=3 (page_stride=384)
            (256, (12, 3), 64, "lb2hnc", True, None, False, [(320, 640),
                                                             (64, 384)]),
        ],
    },
}


def quantize_to_fp8_ref(x: torch.Tensor,
                        ref_dtype: torch.dtype = FP8_REF_DTYPE) -> torch.Tensor:
    """Round values through FP8 and return in reference compute dtype."""
    return x.to(FP8_DTYPE).to(ref_dtype)


def construct_local_mask(
    seqlen_q: int,
    seqlen_k: int,
    window_size: tuple[Optional[int], Optional[int]] = (None, None),
    sink_token_length: int = 0,
    query_padding_mask: Optional[torch.Tensor] = None,
    key_padding_mask: Optional[torch.Tensor] = None,
    key_leftpad: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    row_idx = torch.arange(seqlen_q, device=device,
                           dtype=torch.long).unsqueeze(1)
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        key_leftpad = key_leftpad[:, None, None, None]
        col_idx = col_idx[None, None, None, :].expand(key_leftpad.shape[0], -1,
                                                     -1, -1)
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad,
                              2**32)
    sk = (seqlen_k if key_padding_mask is None else
          key_padding_mask.sum(-1)[:, None, None, None])
    sq = (seqlen_q if query_padding_mask is None else
          query_padding_mask.sum(-1)[:, None, None, None])
    if window_size[0] is None:
        return col_idx > row_idx + sk - sq + window_size[1]
    sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
    if window_size[1] is None:
        local_mask_left = col_idx > sk
    else:
        local_mask_left = col_idx > torch.minimum(
            row_idx + sk - sq + window_size[1], sk)
    return torch.logical_or(
        local_mask_left,
        torch.logical_and(col_idx < row_idx + sk - sq - window_size[0],
                          col_idx >= sink_token_length),
    )


def construct_chunk_mask(
    seqlen_q: int,
    seqlen_k: int,
    attention_chunk: int,
    query_padding_mask: Optional[torch.Tensor] = None,
    key_padding_mask: Optional[torch.Tensor] = None,
    key_leftpad: Optional[torch.Tensor] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    row_idx = torch.arange(seqlen_q, device=device,
                           dtype=torch.long).unsqueeze(1)
    col_idx = torch.arange(seqlen_k, device=device, dtype=torch.long)
    if key_leftpad is not None:
        key_leftpad = key_leftpad[:, None, None, None]
        col_idx = col_idx[None, None, None, :].expand(key_leftpad.shape[0], -1,
                                                     -1, -1)
        col_idx = torch.where(col_idx >= key_leftpad, col_idx - key_leftpad,
                              2**32)
    sk = (seqlen_k if key_padding_mask is None else
          key_padding_mask.sum(-1)[:, None, None, None])
    sq = (seqlen_q if query_padding_mask is None else
          query_padding_mask.sum(-1)[:, None, None, None])
    sk = torch.full_like(col_idx, seqlen_k) if key_padding_mask is None else sk
    col_limit_left_chunk = row_idx + sk - sq - (row_idx + sk -
                                                sq) % attention_chunk
    return torch.logical_or(
        col_idx < col_limit_left_chunk,
        col_idx >= col_limit_left_chunk + attention_chunk)


def fp8_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_padding_mask: Optional[torch.Tensor] = None,
    key_padding_mask: Optional[torch.Tensor] = None,
    key_leftpad: Optional[torch.Tensor] = None,
    attn_bias: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    dropout_mask: Optional[torch.Tensor] = None,
    causal: bool = False,
    qv: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    window_size: tuple[Optional[int], Optional[int]] = (None, None),
    attention_chunk: int = 0,
    sink_token_length: int = 0,
    learnable_sink: Optional[torch.Tensor] = None,
    softcap: float = 0.0,
    upcast: bool = True,
    reorder_ops: bool = False,
    intermediate_dtype: Optional[torch.dtype] = FP8_DTYPE,
    return_lse: bool = False,
    gather_kv_indices: Optional[torch.Tensor] = None,
):
    """Reference attention with optional FP8 descale and FP8 softmax rounding.

    Inputs use shape (batch, seqlen, heads, dim). For an FP8 test reference,
    pass tensors that have already been rounded through FP8, e.g.
    ``q_ref = quantize_to_fp8_ref(q_bf16)``.
    """
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
        qv = qv.float() if qv is not None else None
    if q_descale is not None:
        q_descale = q_descale.repeat_interleave(q.shape[2] // k.shape[2],
                                                dim=1)[:, None, :, None]
        q = (q.float() * q_descale).to(q.dtype)
        qv = (qv.float() * q_descale).to(qv.dtype) if qv is not None else None
    if k_descale is not None:
        k = (k.float() * k_descale[:, None, :, None]).to(dtype=k.dtype)
    if v_descale is not None:
        v = (v.float() * v_descale[:, None, :, None]).to(dtype=v.dtype)

    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = k.repeat_interleave(q.shape[2] // k.shape[2], dim=2)
    v = v.repeat_interleave(q.shape[2] // v.shape[2], dim=2)
    d, dv = q.shape[-1], v.shape[-1]
    softmax_scale = 1.0 / math.sqrt(d if qv is None else d + dv)

    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q * softmax_scale, k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k * softmax_scale)
    if qv is not None:
        scores = scores + torch.einsum("bthd,bshd->bhts", qv * softmax_scale, v)
    if softcap > 0:
        scores = torch.tanh(scores / softcap) * softcap
    if key_padding_mask is not None:
        scores.masked_fill_(~key_padding_mask[:, None, None, :], float("-inf"))

    local_mask = None
    if window_size[0] is not None or window_size[1] is not None:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            sink_token_length,
            query_padding_mask,
            key_padding_mask,
            key_leftpad=key_leftpad,
            device=q.device,
        )
    if attention_chunk > 0:
        chunk_mask = construct_chunk_mask(
            seqlen_q,
            seqlen_k,
            attention_chunk,
            query_padding_mask,
            key_padding_mask,
            key_leftpad=key_leftpad,
            device=q.device,
        )
        local_mask = torch.logical_or(
            local_mask, chunk_mask) if local_mask is not None else chunk_mask
    if gather_kv_indices is not None:
        batch = q.shape[0]
        topk_len = gather_kv_indices.shape[2]
        if topk_len < seqlen_k:
            topk_index_mask = torch.full((batch, seqlen_q, seqlen_k),
                                         False,
                                         device=q.device).scatter_(
                                             -1, gather_kv_indices, True)
            scores.masked_fill_(~topk_index_mask[:, None, :, :], float("-inf"))
    if local_mask is not None:
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias

    lse = torch.logsumexp(scores, dim=-1)
    if learnable_sink is None:
        attention = torch.softmax(scores, dim=-1).to(v.dtype)
    else:
        scores_fp32 = scores.to(torch.float32)
        logits_max = torch.amax(scores_fp32, dim=-1, keepdim=True)
        learnable_sink = learnable_sink[:, None, None]
        logits_or_sinks_max = torch.maximum(learnable_sink, logits_max)
        unnormalized_scores = torch.exp(scores_fp32 - logits_or_sinks_max)
        normalizer = unnormalized_scores.sum(dim=-1, keepdim=True) + torch.exp(
            learnable_sink - logits_or_sinks_max)
        lse = (torch.log(normalizer.squeeze(-1)) +
               logits_or_sinks_max.squeeze(-1)).to(dtype_og)
        attention = (unnormalized_scores / normalizer).to(v.dtype)

    if query_padding_mask is not None:
        attention = attention.masked_fill(~query_padding_mask[:, None, :, None],
                                          0.0)
    if key_padding_mask is not None:
        attention = attention.masked_fill(~key_padding_mask[:, None, None, :],
                                          0.0)
    if local_mask is not None:
        attention = attention.masked_fill(
            torch.all(local_mask, dim=-1, keepdim=True), 0.0)

    attention_drop = attention.masked_fill(
        ~dropout_mask, 0.0) if dropout_mask is not None else attention
    if intermediate_dtype is not None:
        attention_drop = attention_drop.to(intermediate_dtype).to(
            attention_drop.dtype)

    output = torch.einsum("bhts,bshd->bthd", attention_drop,
                          v * (1.0 / (1.0 - dropout_p)))
    if query_padding_mask is not None:
        output.masked_fill_(~query_padding_mask[:, :, None, None], 0.0)
    if return_lse:
        return output.to(dtype_og), attention.to(dtype_og), lse.to(dtype_og)
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)

# Skip the whole module if the _xpu_C ops aren't registered (build not run).
try:
    torch.ops._xpu_C.is_cri(0)
except (AttributeError, RuntimeError):
    pytestmark = pytest.mark.skip(
        reason="torch.ops._xpu_C not registered - run build steps first")


def _is_xe3() -> bool:
    try:
        return bool(torch.ops._xpu_C.is_cri(0) or torch.ops._xpu_C.is_nvl_p(0))
    except (AttributeError, RuntimeError):
        return False


def _run_full_fp8_attention(
    query_len: int,
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    is_causal: bool,
    head_size: int = 128,
    num_query_heads: int = 1,
    num_kv_heads: int = 1,
    kv_len: int = 64,
    # The fp8 DPAS atom has a P*V contraction depth of 32, so the KV page size
    # (== PV contraction tile) must be a multiple of 32. Use 64.
    block_size: int = 128,
    num_blocks: int = 4,
    # Sliding window: window_size_left (right is -1 / unbounded, with causal
    # masking handling the upper triangle). ``None`` disables the local mask.
    window_left: Optional[int] = None,
    # Attention sink: add a per-query-head learnable-sink logit (s_aux).
    use_sink: bool = False,
    atol: float = 1.5e-1,
    rtol: float = 1.5e-1,
    # (query_len, kv_len) per sequence; overrides query_len and kv_len.
    seq_lens: Optional[list[tuple[int, int]]] = None,
    # False: contiguous varlen K/V holding the same tokens as the cache.
    is_paged: bool = True,
) -> None:
    """Drive one full-fp8 attention request and compare against the reference.

    ``query_len == 1`` routes to the paged-decode kernel; ``query_len > 1``
    routes to chunk_prefill (see ``is_prefill_only`` in flash_api.cpp).
    """
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("Full fp8 attention is XE3-only (CRI simulator / NVL-P).")
    torch.manual_seed(42)

    if seq_lens is None:
        seq_lens = [(query_len, kv_len)]
    num_seqs = len(seq_lens)
    query_lens = [q for q, _ in seq_lens]
    kv_lens = [k for _, k in seq_lens]
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = head_size**-0.5

    base_dtype = torch.float16
    query = torch.randn(sum(query_lens),
                        num_query_heads,
                        head_size,
                        dtype=base_dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=base_dtype)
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

    # Quantize Q/K/V to fp8 with per-tensor descales. The q/k descales are
    # passed straight to the API, which fuses them into softmax_scale for us
    # (no manual pre-folding by the caller). V descale rescales the output.
    q_descale = (torch.abs(query).max() / 200).to(torch.float32)
    k_descale = (torch.abs(key_cache).max() / 200).to(torch.float32)
    v_descale = (torch.abs(value_cache).max() / 200).to(torch.float32)
    q_fp8 = (query / q_descale).to(fp8_dtype)
    k_fp8 = (key_cache / k_descale).to(fp8_dtype)
    v_fp8 = (value_cache / v_descale).to(fp8_dtype)
    scale_shape = (num_seqs, num_kv_heads)
    kv_args = dict(seqused_k=seq_k, block_table=block_tables)
    k_in, v_in = k_fp8, v_fp8
    if not is_paged:

        def gather(cache):
            return torch.cat([
                cache[block_tables[i].tolist()].reshape(
                    -1, num_kv_heads, head_size)[:kv_lens[i]]
                for i in range(num_seqs)
            ])

        k_in = (gather(key_cache) / k_descale).to(fp8_dtype)
        v_in = (gather(value_cache) / v_descale).to(fp8_dtype)
        kv_args = dict(cu_seqlens_k=torch.tensor([0] + kv_lens,
                                                 dtype=torch.int32).cumsum(
                                                     0, dtype=torch.int32))

    out = torch.empty(sum(query_lens),
                      num_query_heads,
                      head_size,
                      dtype=o_dtype)

    # Sliding window: [left, right]. right=-1 (unbounded) lets the causal mask
    # handle the upper triangle; is_local is enabled when left != -1.
    window_size = None if window_left is None else [window_left, -1]

    # Attention sink: a per-query-head learnable-sink logit. For full fp8 the
    # kernel reads the sink as the query (fp8) element type, so quantize it to
    # fp8 here and use the fp8-rounded value as the reference learnable sink.
    s_aux = None
    if use_sink:
        s_aux = (torch.randn(num_query_heads) * 0.5).to(fp8_dtype)

    output = flash_attn_varlen_func(
        q_fp8,
        k_in,
        v_in,
        max_query_len,
        cu_query_lens,
        max_kv_len,
        softmax_scale=scale,
        causal=is_causal,
        q_descale=q_descale,
        k_descale=k_descale.expand(scale_shape),
        v_descale=v_descale.expand(scale_shape),
        window_size=window_size,
        s_aux=s_aux,
        out=out,
        is_mix_batch=False,
        **kv_args,
    )

    # Build the dense (batch, seqlen, heads, dim) tensors the reference expects
    # by gathering the paged KV cache for the single sequence. Run on
    # REF_DEVICE: set VLLM_XPU_TEST_REF_DEVICE=cpu to keep the heavy reference
    # einsum/softmax off the (very slow) XE3 simulator device.
    #
    # fp8_attention_ref expects inputs that are *already rounded through fp8*
    # and dequantized into a compute dtype (see its docstring), so we apply the
    # Q/K/V descales here and pass them in float32. intermediate_dtype rounds
    # the softmax probabilities through fp8 before P @ V, matching the kernel's
    # fp8 P packing.
    # The reference uses window_size=(left, right) where ``None`` means
    # unbounded; causal masking internally forces the right side to 0. The
    # learnable sink matches the fp8-rounded s_aux passed to the kernel.
    ref_window = (window_left, None)
    ref_sink = (s_aux.to(REF_DEVICE).to(torch.float32)
                if s_aux is not None else None)
    ref_dtype = torch.float32
    ref_outputs = []
    q_start = 0
    for i, (q_len_i, kv_len_i) in enumerate(seq_lens):
        block_indices = block_tables[i].cpu().tolist()
        k_gathered = k_fp8[block_indices].reshape(
            -1, num_kv_heads, head_size)[:kv_len_i].to(REF_DEVICE)
        v_gathered = v_fp8[block_indices].reshape(
            -1, num_kv_heads, head_size)[:kv_len_i].to(REF_DEVICE)
        # (1, q_len, h_q, d)
        q_i = q_fp8[q_start:q_start + q_len_i].to(REF_DEVICE)
        ref_q = (q_i.to(torch.float32) *
                 q_descale.to(REF_DEVICE)).to(ref_dtype).unsqueeze(0)
        ref_k = (k_gathered.to(torch.float32) *
                 k_descale.to(REF_DEVICE)).to(ref_dtype).unsqueeze(0)
        ref_v = (v_gathered.to(torch.float32) *
                 v_descale.to(REF_DEVICE)).to(ref_dtype).unsqueeze(0)
        ref_output_i, _ = fp8_attention_ref(
            ref_q,
            ref_k,
            ref_v,
            causal=is_causal,
            window_size=ref_window,
            learnable_sink=ref_sink,
            intermediate_dtype=fp8_dtype,
        )
        # Drop the batch dim back to (q_len, h_q, d). fp8_attention_ref uses
        # softmax_scale = 1/sqrt(d) internally, which matches the `scale`
        # passed to the kernel, so no extra rescaling is required.
        ref_outputs.append(ref_output_i[0])
        q_start += q_len_i
    ref_output = torch.cat(ref_outputs)

    output_res = output.to(torch.float32).to(REF_DEVICE)
    ref_output = ref_output.to(torch.float32)
    torch.testing.assert_close(output_res, ref_output, atol=atol, rtol=rtol), \
        f"{torch.max(torch.abs(output_res - ref_output))}"
    torch.xpu.empty_cache()


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@pytest.mark.parametrize("o_dtype", [torch.float16, torch.bfloat16],
                         ids=format_tc)
# (window_left, use_sink): None/False == plain, 16 == sliding window (local
# mask), use_sink == learnable attention sink (s_aux).
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("window_left,use_sink",
                         [(None, False), (16, False), (None, True)],
                         ids=format_tc)
@torch.inference_mode()
def test_paged_decode_full_fp8(
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    head_size: int,
    window_left: Optional[int],
    use_sink: bool,
) -> None:
    """Full fp8 attention through the paged-decode kernel (query_len == 1).

    Covers the plain path plus the sliding-window (local mask) and learnable
    attention-sink features via the window_left/use_sink parameters.
    """
    _run_full_fp8_attention(
        query_len=1,
        fp8_dtype=fp8_dtype,
        o_dtype=o_dtype,
        is_causal=False,
        head_size=head_size,
        window_left=window_left,
        use_sink=use_sink,
    )


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@pytest.mark.parametrize("o_dtype", [torch.float16, torch.bfloat16],
                         ids=format_tc)
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("head_size", [128, 256])
# (window_left, use_sink): None/False == plain, 16 == sliding window (local
# mask), use_sink == learnable attention sink (s_aux).
@pytest.mark.parametrize("window_left,use_sink",
                         [(None, False), (16, False), (None, True)],
                         ids=format_tc)
@torch.inference_mode()
def test_chunk_prefill_full_fp8(
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    is_causal: bool,
    head_size: int,
    window_left: Optional[int],
    use_sink: bool,
) -> None:
    """Full fp8 attention through the chunk-prefill kernel (query_len > 1).

    Covers the plain path plus the sliding-window (local mask) and learnable
    attention-sink features via the window_left/use_sink parameters.
    """
    if head_size == 256 and use_sink:
        pytest.skip("Attention sink is not covered for head_size=256.")
    _run_full_fp8_attention(
        query_len=64,
        fp8_dtype=fp8_dtype,
        o_dtype=o_dtype,
        is_causal=is_causal,
        head_size=head_size,
        window_left=window_left,
        use_sink=use_sink,
    )


# Head-256 causal batches: queries of up to 256 rows or short contexts take
# the 64-row tile (fp8_policy_dispatch_impl); the last batch keeps the
# 256-row tile.
FULL_FP8_CAUSAL_HEAD256_CASES = [
    ((16, 2), [(16, 16)] * 63 + [(9, 9)]),
    ((64, 4), [(5, 5), (64, 2048), (1, 300), (33, 33)]),
    ((16, 2), [(300, 300), (512, 1000)]),
    ((16, 2), [(130, 1100), (17, 17), (300, 300)]),
]


@pytest.mark.parametrize("num_heads,seq_lens", FULL_FP8_CAUSAL_HEAD256_CASES)
@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@pytest.mark.parametrize("o_dtype", [torch.float16, torch.bfloat16],
                         ids=format_tc)
@pytest.mark.parametrize("is_paged", [True, False])
@torch.inference_mode()
def test_chunk_prefill_full_fp8_causal_head256_varlen(
    num_heads: tuple[int, int],
    seq_lens: list[tuple[int, int]],
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    is_paged: bool,
) -> None:
    # e5m2 keeps 2 mantissa bits: P rounding can move an element past 0.15.
    tol = 2.5e-1 if fp8_dtype == torch.float8_e5m2 else 1.5e-1
    _run_full_fp8_attention(
        query_len=0,
        fp8_dtype=fp8_dtype,
        o_dtype=o_dtype,
        is_causal=True,
        head_size=256,
        num_query_heads=num_heads[0],
        num_kv_heads=num_heads[1],
        block_size=64,
        num_blocks=128,
        atol=tol,
        rtol=tol,
        seq_lens=seq_lens,
        is_paged=is_paged,
    )


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize(
    "head_size,block_size,seq_lens",
    [
        (128, 320, [(128, 1100)]),
        (128, 320, [(384, 1300), (600, 1100)]),
        (256, 32, [(512, 1100)]),
        (256, 320, [(600, 1300), (300, 1100)]),
    ],
)
@pytest.mark.parametrize("num_heads", [(4, 1), (24, 4)])
@torch.inference_mode()
def test_chunk_prefill_full_fp8_paged_shapes(
    monkeypatch: pytest.MonkeyPatch,
    is_causal: bool,
    head_size: int,
    block_size: int,
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
) -> None:
    """Paged full-fp8 prefill across head 128/256, non-pow2 pages and waves."""
    import vllm_xpu_kernels.flash_attn_interface as fa_iface

    def _no_fallback(*args, **kwargs):
        raise AssertionError("unexpected fallback to PyTorch reference")

    monkeypatch.setattr(fa_iface, "_fallback_varlen_attn", _no_fallback)
    _run_full_fp8_attention(
        query_len=0,
        fp8_dtype=torch.float8_e4m3fn,
        o_dtype=torch.bfloat16,
        is_causal=is_causal,
        head_size=head_size,
        num_query_heads=num_heads[0],
        num_kv_heads=num_heads[1],
        block_size=block_size,
        num_blocks=32,
        seq_lens=seq_lens,
        is_paged=True,
    )


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("head_size", [128, 256])
@torch.inference_mode()
def test_chunk_prefill_full_fp8_block_size_32(
    is_causal: bool,
    head_size: int,
) -> None:
    """Paged block_size 32 with full fp8 chunk-prefill.

    The head-256 fp8 KV tile is 32, so a 32-token page is addressable. The
    head-128 KV tile is 64, so it must be rejected before launch rather than
    dividing by tiles_per_page == 0 inside the kernel.
    """
    run = functools.partial(
        _run_full_fp8_attention,
        query_len=64,
        fp8_dtype=torch.float8_e4m3fn,
        o_dtype=torch.float16,
        is_causal=is_causal,
        head_size=head_size,
        block_size=32,
        num_blocks=8,
    )
    if head_size == 128:
        with pytest.raises(RuntimeError, match="multiple of 64"):
            run()
    else:
        run()


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@torch.inference_mode()
def test_paged_decode_full_fp8_sliding_window(
    fp8_dtype: torch.dtype,
) -> None:
    """Full fp8 paged-decode with a sliding window (local mask)."""
    _run_full_fp8_attention(
        query_len=1,
        fp8_dtype=fp8_dtype,
        o_dtype=torch.float16,
        is_causal=False,
        window_left=16,
    )


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@torch.inference_mode()
def test_paged_decode_full_fp8_sink(
    fp8_dtype: torch.dtype,
) -> None:
    """Full fp8 paged-decode with a learnable attention sink (s_aux)."""
    _run_full_fp8_attention(
        query_len=1,
        fp8_dtype=fp8_dtype,
        o_dtype=torch.float16,
        is_causal=False,
        use_sink=True,
    )


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@torch.inference_mode()
def test_chunk_prefill_full_fp8_sliding_window(
    fp8_dtype: torch.dtype,
) -> None:
    """Full fp8 chunk-prefill with a causal sliding window (local mask)."""
    _run_full_fp8_attention(
        query_len=64,
        fp8_dtype=fp8_dtype,
        o_dtype=torch.float16,
        is_causal=True,
        window_left=16,
    )


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@torch.inference_mode()
def test_chunk_prefill_full_fp8_sink(
    fp8_dtype: torch.dtype,
) -> None:
    """Full fp8 chunk-prefill with a causal learnable attention sink (s_aux)."""
    _run_full_fp8_attention(
        query_len=64,
        fp8_dtype=fp8_dtype,
        o_dtype=torch.float16,
        is_causal=True,
        use_sink=True,
    )


# Full fp8 head_dim 128/256 decode tuned for CRI (paged_decode_tuning.h:
# occupancy cap, split heuristic down to 4 KV tiles, per-subgroup split-K
# combine, page-table lookahead, and the 16-row head_dim-256 tile for GQA
# ratios > 8).
# Long sequences take the split-K path; ratios 9 and 12 leave rows of the
# 16-row tile unused, and ratio 18 takes two 16-row work-groups. Requires the
# 8,{128,256},64 and 16,{128,256},64 tuples of paged_decode_default.conf.
@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("num_heads", [(16, 2), (16, 1), (48, 4), (9, 1),
                                       (72, 4)],
                         ids=format_tc)
@pytest.mark.parametrize("kv_len", [1, 65, 700, 2011, 13000])
@pytest.mark.parametrize("block_size", [64, 128], ids=format_tc)
@torch.inference_mode()
def test_paged_decode_full_fp8_tuned(
    fp8_dtype: torch.dtype,
    head_size: int,
    num_heads: tuple[int, int],
    kv_len: int,
    block_size: int,
) -> None:
    num_query_heads, num_kv_heads = num_heads
    _run_full_fp8_attention(
        query_len=1,
        fp8_dtype=fp8_dtype,
        o_dtype=torch.bfloat16,
        is_causal=False,
        head_size=head_size,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        kv_len=kv_len,
        block_size=block_size,
        num_blocks=(kv_len + block_size - 1) // block_size + 2,
    )


# Split-K partials must stay within fp16 range: full fp8 scales P by 2^8, so
# uniform attention over one 64-token tile with V = 10 sums to 163840 before
# normalization. On CRI, kv_len 1024 and 4096 (and 256 at head_dim 128) split.
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("kv_len", [256, 1024, 4096])
@pytest.mark.parametrize("o_dtype", [torch.float16, torch.bfloat16],
                         ids=format_tc)
@torch.inference_mode()
def test_paged_decode_full_fp8_split_output_range(
        head_size: int, kv_len: int, o_dtype: torch.dtype) -> None:
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("Full fp8 attention is XE3-only (CRI simulator / NVL-P).")
    num_query_heads, num_kv_heads, block_size = 16, 2, 64
    num_blocks = kv_len // block_size
    fp8 = torch.float8_e4m3fn
    # Q = K = 0 gives uniform attention, so the output equals V.
    query = torch.zeros(1, num_query_heads, head_size).to(fp8)
    key_cache = torch.zeros(num_blocks, block_size, num_kv_heads,
                            head_size).to(fp8)
    value_cache = torch.full(key_cache.shape, 10.0).to(fp8)
    one = torch.tensor(1.0, dtype=torch.float32)
    out = torch.empty(1, num_query_heads, head_size, dtype=o_dtype)
    flash_attn_varlen_func(
        query,
        key_cache,
        value_cache,
        1,
        torch.tensor([0, 1], dtype=torch.int32),
        kv_len,
        seqused_k=torch.tensor([kv_len], dtype=torch.int32),
        softmax_scale=head_size**-0.5,
        causal=False,
        block_table=torch.arange(num_blocks, dtype=torch.int32).view(1, -1),
        q_descale=one,
        k_descale=one.expand(1, num_kv_heads),
        v_descale=one.expand(1, num_kv_heads),
        out=out,
        is_mix_batch=False,
    )
    torch.testing.assert_close(out.float(),
                               torch.full(out.shape, 10.0),
                               atol=1e-2,
                               rtol=1e-3)


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@pytest.mark.parametrize("o_dtype", [torch.float16, torch.bfloat16],
                         ids=format_tc)
@pytest.mark.parametrize("num_heads", [(1, 1), (8, 1), (16, 2), (16, 1)],
                         ids=format_tc)
@pytest.mark.parametrize("block_size", [64, 128], ids=format_tc)
@pytest.mark.parametrize("window_left,use_sink",
                         [(None, False), (100, False), (None, True)],
                         ids=format_tc)
@torch.inference_mode()
def test_paged_decode_full_fp8_head256(
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    num_heads: tuple[int, int],
    block_size: int,
    window_left: Optional[int],
    use_sink: bool,
) -> None:
    """Full fp8 paged-decode with head_size 256.

    kv_len spans several 64-wide KV tiles and pages and ends in a partial
    tile, so the mainloop iterates, follows the page table and masks the
    remainder. GQA packs several query heads per KV head; the 16:1 ratio
    exercises the head_size > 128 routing: the 16-row tile
    (decode_policy_q16_h256_p64) on CRI when its tuple is compiled, otherwise
    two q_packed=8 tiles.
    """
    num_query_heads, num_kv_heads = num_heads
    _run_full_fp8_attention(
        query_len=1,
        fp8_dtype=fp8_dtype,
        o_dtype=o_dtype,
        is_causal=False,
        head_size=256,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        kv_len=300,
        block_size=block_size,
        num_blocks=8,
        window_left=window_left,
        use_sink=use_sink,
    )


# Page size 64 decodes through the kv_tile=64 policy. The FMHA kernel only
# splits a sequence across KV splits once it spans >= 32 such tiles (see
# kMinBlocksForSplit in paged_decode_kernel.hpp); shorter sequences run as a
# single split even when num_splits_kv > 1.
#   2100 -> 33 tiles: true split-K (8 splits of 5 tiles, last split empty).
#   300  -> 5 tiles: single split inside a multi-split launch.
#   33   -> one partial tile, crossing the 32-wide fp8 P*V contraction step.
#           (Much shorter rows are not used: with e5m2, rounding P over a
#           handful of keys can exceed the 0.15 output tolerance, since the
#           kernel rounds biased unnormalized P and the reference rounds the
#           normalized P.)
_FP8_LSE_KV_LENS = [2100, 300, 33]


def _run_full_fp8_decode_lse(
    monkeypatch: pytest.MonkeyPatch,
    fp8_dtype: torch.dtype,
    head_size: int,
    num_query_heads: int,
    num_kv_heads: int,
    num_splits_kv: int,
    window_left: Optional[int],
    use_sink: bool,
    kv_lens: Optional[list[int]] = None,
    block_size: int = 64,
    o_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Run a full-fp8 paged decode batch and check out and softmax_lse.

    The full-fp8 decode mainloop adds +8 to the softmax exponent, so the
    kernel's row sums are 2^8 too large. This checks that the returned LSE
    has that bias removed, both when the FMHA epilogue writes it
    (num_splits_kv == 1) and when ReduceSplitK combines the per-split LSEs
    (num_splits_kv > 1).
    """
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("Full fp8 attention is XE3-only (CRI simulator / NVL-P).")
    torch.manual_seed(1234)

    # Fail instead of silently comparing the PyTorch fallback against the
    # reference when this build lacks the paged-decode tuple.
    import vllm_xpu_kernels.flash_attn_interface as fa_iface

    def _no_fallback(*args, **kwargs):
        raise AssertionError(
            "paged decode kernel not compiled for this config; the PyTorch "
            "fallback would hide the kernel's softmax_lse")

    monkeypatch.setattr(fa_iface, "_fallback_varlen_attn", _no_fallback)

    kv_lens = list(_FP8_LSE_KV_LENS if kv_lens is None else kv_lens)
    num_seqs = len(kv_lens)
    max_kv_len = max(kv_lens)
    max_blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    num_blocks = num_seqs * max_blocks_per_seq
    scale = head_size**-0.5

    base_dtype = torch.float16
    query = torch.randn(num_seqs, num_query_heads, head_size, dtype=base_dtype)
    key_cache = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=base_dtype)
    value_cache = torch.randn_like(key_cache)

    # One query token per sequence (decode).
    cu_query_lens = torch.arange(num_seqs + 1, dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)
    # Distinct pages per sequence, in shuffled order.
    block_tables = torch.randperm(num_blocks, device="cpu").to(
        torch.int32).view(num_seqs, max_blocks_per_seq).to("xpu")

    q_descale = (torch.abs(query).max() / 200).to(torch.float32)
    k_descale = (torch.abs(key_cache).max() / 200).to(torch.float32)
    v_descale = (torch.abs(value_cache).max() / 200).to(torch.float32)
    q_fp8 = (query / q_descale).to(fp8_dtype)
    k_fp8 = (key_cache / k_descale).to(fp8_dtype)
    v_fp8 = (value_cache / v_descale).to(fp8_dtype)
    scale_shape = (num_seqs, num_kv_heads)

    window_size = None if window_left is None else [window_left, -1]
    s_aux = None
    if use_sink:
        s_aux = (torch.randn(num_query_heads) * 0.5).to(fp8_dtype)

    out = torch.empty(num_seqs, num_query_heads, head_size, dtype=o_dtype)
    output, softmax_lse = flash_attn_varlen_func(
        q_fp8,
        k_fp8,
        v_fp8,
        1,
        cu_query_lens,
        max_kv_len,
        seqused_k=seq_k,
        softmax_scale=scale,
        causal=False,
        block_table=block_tables,
        q_descale=q_descale,
        k_descale=k_descale.expand(scale_shape),
        v_descale=v_descale.expand(scale_shape),
        window_size=window_size,
        s_aux=s_aux,
        out=out,
        num_splits_kv=num_splits_kv,
        is_mix_batch=False,
        return_softmax_lse=True,
    )

    assert softmax_lse.shape == (num_query_heads, num_seqs)
    assert softmax_lse.dtype == torch.float32
    softmax_lse = softmax_lse.to(REF_DEVICE)
    assert torch.isfinite(softmax_lse).all(), softmax_lse

    ref_sink = (s_aux.to(REF_DEVICE).to(torch.float32)
                if s_aux is not None else None)
    block_tables_cpu = block_tables.cpu()
    ref_outputs = []
    ref_lses = []
    for i, kv_len in enumerate(kv_lens):
        num_kv_blocks = (kv_len + block_size - 1) // block_size
        block_indices = block_tables_cpu[i, :num_kv_blocks].tolist()
        k_gathered = k_fp8[block_indices].reshape(
            -1, num_kv_heads, head_size)[:kv_len].to(REF_DEVICE)
        v_gathered = v_fp8[block_indices].reshape(
            -1, num_kv_heads, head_size)[:kv_len].to(REF_DEVICE)
        # (1, 1, h, d) inputs, already rounded through fp8 and dequantized.
        ref_q = (q_fp8[i:i + 1].to(REF_DEVICE).to(torch.float32) *
                 q_descale.to(REF_DEVICE)).unsqueeze(0)
        ref_k = (k_gathered.to(torch.float32) *
                 k_descale.to(REF_DEVICE)).unsqueeze(0)
        ref_v = (v_gathered.to(torch.float32) *
                 v_descale.to(REF_DEVICE)).unsqueeze(0)
        ref_out, _, ref_lse = fp8_attention_ref(
            ref_q,
            ref_k,
            ref_v,
            causal=False,
            window_size=(window_left, None),
            learnable_sink=ref_sink,
            intermediate_dtype=fp8_dtype,
            return_lse=True,
        )
        ref_outputs.append(ref_out[0, 0])  # (h, d)
        ref_lses.append(ref_lse[0, :, 0])  # (h,)
    ref_output = torch.stack(ref_outputs).to(torch.float32)
    ref_lse = torch.stack(ref_lses, dim=1).to(torch.float32)  # (h, num_seqs)

    # A leftover fp8 exponent bias would shift every LSE by 8 * ln(2) ~ 5.5.
    torch.testing.assert_close(softmax_lse, ref_lse, atol=5e-2, rtol=1e-2)
    torch.testing.assert_close(output.to(torch.float32).to(REF_DEVICE),
                               ref_output,
                               atol=1.5e-1,
                               rtol=1.5e-1)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("num_heads", [(1, 1), (8, 1), (16, 2), (16, 1)],
                         ids=format_tc)
@pytest.mark.parametrize("num_splits_kv", [1, 8])
@pytest.mark.parametrize("window_left,use_sink",
                         [(None, False), (100, False), (None, True)],
                         ids=format_tc)
@torch.inference_mode()
def test_paged_decode_full_fp8_softmax_lse(
    monkeypatch: pytest.MonkeyPatch,
    fp8_dtype: torch.dtype,
    head_size: int,
    num_heads: tuple[int, int],
    num_splits_kv: int,
    window_left: Optional[int],
    use_sink: bool,
) -> None:
    """softmax_lse from full-fp8 paged decode (XE3).

    num_splits_kv=1 covers the LSE written by the FMHA epilogue;
    num_splits_kv=8 covers ReduceSplitK, including a sequence that runs as a
    single split inside the multi-split launch and an empty trailing split.
    GQA packing checks the per-row LSE addressing; 16:1 at head_size=128 uses
    the q_packed=16 tile, and at head_size=256 splits the group over two
    q_packed=8 tiles.
    """
    num_query_heads, num_kv_heads = num_heads
    if (head_size == 128 and num_query_heads // num_kv_heads > 8
            and (window_left is not None or use_sink)):
        # paged_decode_default.conf only builds the plain qgroup=16,
        # head_size=128, page 64 tuple.
        pytest.skip("qgroup=16 head_size=128 local/sink decode not built.")
    _run_full_fp8_decode_lse(
        monkeypatch,
        fp8_dtype=fp8_dtype,
        head_size=head_size,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        num_splits_kv=num_splits_kv,
        window_left=window_left,
        use_sink=use_sink,
    )


# Varlen full-fp8 prefill batch. Each row owns a subgroup row in the kernel's
# q tile, so the lengths cover multiple lanes and registers per subgroup, a
# partial q tile, and query_len < kv_len (bottom-right causal alignment).
_FP8_PREFILL_LSE_QUERY_LENS = [64, 37, 100]
_FP8_PREFILL_LSE_KV_LENS = [64, 300, 190]


def _run_full_fp8_prefill_lse(
    monkeypatch: pytest.MonkeyPatch,
    fp8_dtype: torch.dtype,
    head_size: int,
    num_query_heads: int,
    num_kv_heads: int,
    is_causal: bool,
    is_paged: bool,
    block_size: int = 64,
    o_dtype: torch.dtype = torch.bfloat16,
    query_lens: Optional[list[int]] = None,
    kv_lens: Optional[list[int]] = None,
) -> None:
    """Run a full-fp8 chunk-prefill batch and check every softmax_lse row."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("Full fp8 attention is XE3-only (CRI simulator / NVL-P).")
    torch.manual_seed(4321)

    # Fail instead of silently comparing the PyTorch fallback against the
    # reference when this build lacks the chunk-prefill LSE tuple.
    import vllm_xpu_kernels.flash_attn_interface as fa_iface

    def _no_fallback(*args, **kwargs):
        raise AssertionError(
            "chunk prefill kernel not compiled for this config; the PyTorch "
            "fallback would hide the kernel's softmax_lse")

    monkeypatch.setattr(fa_iface, "_fallback_varlen_attn", _no_fallback)

    query_lens = list(query_lens or _FP8_PREFILL_LSE_QUERY_LENS)
    kv_lens = list(kv_lens or _FP8_PREFILL_LSE_KV_LENS)
    num_seqs = len(query_lens)
    total_q = sum(query_lens)
    scale = head_size**-0.5

    base_dtype = torch.float16
    query = torch.randn(total_q, num_query_heads, head_size, dtype=base_dtype)
    cu_query_lens = torch.tensor([0] + query_lens,
                                 dtype=torch.int32).cumsum(dim=0,
                                                           dtype=torch.int32)

    if is_paged:
        max_blocks_per_seq = (max(kv_lens) + block_size - 1) // block_size
        num_blocks = num_seqs * max_blocks_per_seq
        key = torch.randn(num_blocks,
                          block_size,
                          num_kv_heads,
                          head_size,
                          dtype=base_dtype)
        # Distinct pages per sequence, in shuffled order.
        block_tables = torch.randperm(num_blocks, device="cpu").to(
            torch.int32).view(num_seqs, max_blocks_per_seq).to("xpu")
    else:
        key = torch.randn(sum(kv_lens),
                          num_kv_heads,
                          head_size,
                          dtype=base_dtype)
        block_tables = None
    value = torch.randn_like(key)

    q_descale = (torch.abs(query).max() / 200).to(torch.float32)
    k_descale = (torch.abs(key).max() / 200).to(torch.float32)
    v_descale = (torch.abs(value).max() / 200).to(torch.float32)
    q_fp8 = (query / q_descale).to(fp8_dtype)
    k_fp8 = (key / k_descale).to(fp8_dtype)
    v_fp8 = (value / v_descale).to(fp8_dtype)
    scale_shape = (num_seqs, num_kv_heads)

    kv_kwargs = {}
    if is_paged:
        kv_kwargs["seqused_k"] = torch.tensor(kv_lens, dtype=torch.int32)
        kv_kwargs["block_table"] = block_tables
    else:
        kv_kwargs["cu_seqlens_k"] = torch.tensor(
            [0] + kv_lens, dtype=torch.int32).cumsum(dim=0, dtype=torch.int32)

    out = torch.empty(total_q, num_query_heads, head_size, dtype=o_dtype)
    output, softmax_lse = flash_attn_varlen_func(
        q_fp8,
        k_fp8,
        v_fp8,
        max(query_lens),
        cu_query_lens,
        max(kv_lens),
        softmax_scale=scale,
        causal=is_causal,
        q_descale=q_descale,
        k_descale=k_descale.expand(scale_shape),
        v_descale=v_descale.expand(scale_shape),
        out=out,
        is_mix_batch=False,
        return_softmax_lse=True,
        **kv_kwargs,
    )

    assert softmax_lse.shape == (num_query_heads, total_q)
    assert softmax_lse.dtype == torch.float32
    softmax_lse = softmax_lse.to(REF_DEVICE)
    assert torch.isfinite(softmax_lse).all(), softmax_lse

    ref_outputs = []
    ref_lses = []
    k_start = 0
    for i, (q_len, kv_len) in enumerate(zip(query_lens, kv_lens)):
        if is_paged:
            num_kv_blocks = (kv_len + block_size - 1) // block_size
            block_indices = block_tables[i, :num_kv_blocks].cpu().tolist()
            k_seq = k_fp8[block_indices].reshape(-1, num_kv_heads,
                                                 head_size)[:kv_len]
            v_seq = v_fp8[block_indices].reshape(-1, num_kv_heads,
                                                 head_size)[:kv_len]
        else:
            k_seq = k_fp8[k_start:k_start + kv_len]
            v_seq = v_fp8[k_start:k_start + kv_len]
            k_start += kv_len
        q_start = int(cu_query_lens[i])
        # (1, len, h, d) inputs, already rounded through fp8 and dequantized.
        ref_q = (q_fp8[q_start:q_start + q_len].to(REF_DEVICE).to(
            torch.float32) * q_descale.to(REF_DEVICE)).unsqueeze(0)
        ref_k = (k_seq.to(REF_DEVICE).to(torch.float32) *
                 k_descale.to(REF_DEVICE)).unsqueeze(0)
        ref_v = (v_seq.to(REF_DEVICE).to(torch.float32) *
                 v_descale.to(REF_DEVICE)).unsqueeze(0)
        ref_out, _, ref_lse = fp8_attention_ref(
            ref_q,
            ref_k,
            ref_v,
            causal=is_causal,
            intermediate_dtype=fp8_dtype,
            return_lse=True,
        )
        ref_outputs.append(ref_out[0])  # (q_len, h, d)
        ref_lses.append(ref_lse[0])  # (h, q_len)
    ref_output = torch.cat(ref_outputs).to(torch.float32)
    ref_lse = torch.cat(ref_lses, dim=1).to(torch.float32)  # (h, total_q)

    # Every row is compared: a writer that skips rows leaves garbage there.
    torch.testing.assert_close(softmax_lse, ref_lse, atol=5e-2, rtol=1e-2)
    # e5m2 keeps 2 mantissa bits, so on early causal rows (2-3 keys) the
    # kernel's and the reference's fp8 rounding of P can differ by a full
    # step and move an output element past 0.15. The LSE is unaffected.
    out_tol = 2.5e-1 if fp8_dtype == torch.float8_e5m2 else 1.5e-1
    torch.testing.assert_close(output.to(torch.float32).to(REF_DEVICE),
                               ref_output,
                               atol=out_tol,
                               rtol=out_tol)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("num_heads", [(1, 1), (8, 2)], ids=format_tc)
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("is_paged", [True, False])
@torch.inference_mode()
def test_chunk_prefill_full_fp8_softmax_lse(
    monkeypatch: pytest.MonkeyPatch,
    fp8_dtype: torch.dtype,
    head_size: int,
    num_heads: tuple[int, int],
    is_causal: bool,
    is_paged: bool,
) -> None:
    """softmax_lse from full-fp8 chunk prefill (XE3), paged and non-paged.

    Checks every returned LSE row, so a writer that only stores the rows held
    by lane 0 of each subgroup fails.
    """
    if not is_paged and head_size == 256:
        # chunk_prefill_default.conf builds no non-paged head_size=256 LSE
        # tuple.
        pytest.skip("Non-paged head_size=256 LSE prefill not built.")
    num_query_heads, num_kv_heads = num_heads
    _run_full_fp8_prefill_lse(
        monkeypatch,
        fp8_dtype=fp8_dtype,
        head_size=head_size,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
        is_causal=is_causal,
        is_paged=is_paged,
    )


# Causal varlen batches whose grids exceed one wave of resident work-groups on
# CRI (32 Xe cores), so a sequence's partial Q tile runs first and its full
# tiles move down by the tail rows (tail first, see
# chunk_prefill_fp8_scheduler.hpp). Tails of 1 row and of most of a tile,
# sequences of one partial tile, and query_len < kv_len.
FULL_FP8_CAUSAL_TAIL_FIRST_CASES = [
    # head 128: 128-row tile (paged), 256-row tile (non-paged)
    (128, [300, 37, 700, 129, 513], [300, 1000, 1500, 129, 600]),
    # head 256, queries <= 256: 64-row tile
    (256, [200, 100, 65, 256], [200, 1000, 65, 700]),
    # head 256: 256-row tile
    (256, [300, 37, 700, 513], [300, 1000, 1500, 513]),
]


@pytest.mark.parametrize("head_size,query_lens,kv_lens",
                         FULL_FP8_CAUSAL_TAIL_FIRST_CASES)
@pytest.mark.parametrize("is_paged", [True, False])
@torch.inference_mode()
def test_chunk_prefill_full_fp8_causal_tail_first(
    monkeypatch: pytest.MonkeyPatch,
    head_size: int,
    query_lens: list[int],
    kv_lens: list[int],
    is_paged: bool,
) -> None:
    """Output and softmax_lse rows of causal prefill with tail-first tiles."""
    if not is_paged and head_size == 256:
        pytest.skip("Non-paged head_size=256 LSE prefill not built.")
    _run_full_fp8_prefill_lse(
        monkeypatch,
        fp8_dtype=torch.float8_e4m3fn,
        head_size=head_size,
        num_query_heads=32,
        num_kv_heads=4,
        is_causal=True,
        is_paged=is_paged,
        query_lens=query_lens,
        kv_lens=kv_lens,
    )


@pytest.mark.parametrize("q_scale", [2.0**17, 2.0**-30, 2.0**-120])
@pytest.mark.parametrize(
    "shape",
    [(16, 1, 256), (8, 1, 128), (8, 1, 256)],
    ids=["q16_h256", "q8_h128", "q8_h256"],
)
@pytest.mark.parametrize("num_splits_kv", [1, 2])
@torch.inference_mode()
def test_paged_decode_bf16_q_fp8_kv_q_range(
    q_scale: float,
    shape: tuple[int, int, int],
    num_splits_kv: int,
) -> None:
    """bf16 Q + fp8 KV decode preserves accuracy outside fp16 normal range."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("XE3 bf16-Q + fp8-KV range guard test requires XE3.")
    torch.manual_seed(0)

    num_query_heads, num_kv_heads, head_size = shape
    block_size, kv_len = 64, 512
    num_blocks = kv_len // block_size
    fp8_dtype = torch.float8_e4m3fn

    # Power-of-two q_scale moves bf16 Q above fp16 max (2^16) or below fp16
    # subnormal min (2^-24) without mantissa rounding; inverse softmax_scale
    # keeps logits O(1) so underflow to zero fails against non-uniform weights.
    query = (torch.randn(1, num_query_heads, head_size, dtype=torch.float32) *
             q_scale).to(torch.bfloat16)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size,
        dtype=torch.bfloat16).to(fp8_dtype)
    value_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size,
        dtype=torch.bfloat16).to(fp8_dtype)
    scale_shape = (1, num_kv_heads)
    k_descale = torch.tensor(0.5, dtype=torch.float32).expand(scale_shape)
    v_descale = torch.tensor(0.75, dtype=torch.float32).expand(scale_shape)
    sm_scale = (head_size**-0.5) / q_scale

    out, lse = flash_attn_varlen_func(
        query,
        key_cache,
        value_cache,
        1,
        torch.tensor([0, 1], dtype=torch.int32),
        kv_len,
        seqused_k=torch.tensor([kv_len], dtype=torch.int32),
        softmax_scale=sm_scale,
        causal=False,
        block_table=torch.arange(num_blocks, dtype=torch.int32).view(1, -1),
        k_descale=k_descale,
        v_descale=v_descale,
        num_splits_kv=num_splits_kv,
        is_mix_batch=False,
        return_softmax_lse=True,
    )

    ref_q = (query.to(REF_DEVICE).float() / q_scale).unsqueeze(0)
    ref_k = (key_cache.reshape(1, kv_len, num_kv_heads,
                               head_size).to(REF_DEVICE).float() *
             k_descale.to(REF_DEVICE)[:, None, :, None])
    ref_v = (value_cache.reshape(1, kv_len, num_kv_heads,
                                 head_size).to(REF_DEVICE).float() *
             v_descale.to(REF_DEVICE)[:, None, :, None])
    ref_out, _, ref_lse = fp8_attention_ref(
        ref_q,
        ref_k,
        ref_v,
        causal=False,
        intermediate_dtype=torch.float16,
        return_lse=True,
    )

    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    torch.testing.assert_close(lse.to(REF_DEVICE),
                               ref_lse[0].float(),
                               atol=3e-2,
                               rtol=1e-2)
    torch.testing.assert_close(out.to(REF_DEVICE).float(),
                               ref_out[0].float(),
                               atol=3e-2,
                               rtol=3e-2)


@pytest.mark.parametrize("batch_size", [1, 72], ids=["small_2x2", "large_1x2"])
@pytest.mark.parametrize("block_size", [64, 128])
@torch.inference_mode()
def test_paged_decode_full_fp8_q16_h128_grid_regimes(
    batch_size: int,
    block_size: int,
) -> None:
    """Full-fp8 q16_h128_p64 matches reference in both 2x2 and 1x2 regimes."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("Full fp8 attention is XE3-only (CRI simulator / NVL-P).")
    torch.manual_seed(7)

    num_query_heads, num_kv_heads, head_size = 32, 2, 128
    kv_len = 256
    blocks_per_seq = kv_len // block_size
    num_blocks = batch_size * blocks_per_seq
    fp8_dtype = torch.float8_e4m3fn

    q_fp8 = torch.randn(
        batch_size, num_query_heads, head_size,
        dtype=torch.bfloat16).to(fp8_dtype)
    k_fp8 = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size,
        dtype=torch.bfloat16).to(fp8_dtype)
    v_fp8 = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size,
        dtype=torch.bfloat16).to(fp8_dtype)
    scale_shape = (batch_size, num_kv_heads)
    q_descale = torch.tensor(0.5, dtype=torch.float32)
    k_descale = torch.tensor(0.75, dtype=torch.float32).expand(scale_shape)
    v_descale = torch.tensor(0.25, dtype=torch.float32).expand(scale_shape)
    cu_q = torch.arange(batch_size + 1, dtype=torch.int32)
    seqused_k = torch.full((batch_size, ), kv_len, dtype=torch.int32)
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(
        batch_size, blocks_per_seq)
    out = torch.empty_like(q_fp8, dtype=torch.bfloat16)

    out, lse = flash_attn_varlen_func(
        q_fp8,
        k_fp8,
        v_fp8,
        1,
        cu_q,
        kv_len,
        seqused_k=seqused_k,
        softmax_scale=head_size**-0.5,
        causal=False,
        block_table=block_table,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        out=out,
        is_mix_batch=False,
        return_softmax_lse=True,
    )

    ref_q = (q_fp8.to(REF_DEVICE).float() *
             float(q_descale)).unsqueeze(1)
    ref_k = (k_fp8.view(batch_size, kv_len, num_kv_heads,
                        head_size).to(REF_DEVICE).float() *
             0.75)
    ref_v = (v_fp8.view(batch_size, kv_len, num_kv_heads,
                        head_size).to(REF_DEVICE).float() *
             0.25)
    ref_out, _, ref_lse = fp8_attention_ref(
        ref_q,
        ref_k,
        ref_v,
        causal=False,
        intermediate_dtype=fp8_dtype,
        return_lse=True,
    )

    torch.testing.assert_close(lse.to(REF_DEVICE),
                               ref_lse.squeeze(-1).permute(1, 0).float(),
                               atol=5e-2,
                               rtol=1e-2)
    torch.testing.assert_close(out.to(REF_DEVICE).float(),
                               ref_out.squeeze(1).float(),
                               atol=1.5e-1,
                               rtol=1.5e-1)


@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("prec", ["bf16", "fp8kv", "fp8"])
@pytest.mark.parametrize(
    "heads",
    [(16, 1), (16, 2), (24, 4)],
    ids=["gqa16_1", "gqa16_2", "gqa24_4"],
)
@pytest.mark.parametrize("cross_layer_gap", [False, True])
@pytest.mark.parametrize("num_splits_kv", [1, 2])
@torch.inference_mode()
def test_paged_decode_packed_kv_cache(
    head_size: int,
    prec: str,
    heads: tuple[int, int],
    cross_layer_gap: bool,
    num_splits_kv: int,
) -> None:
    """Packed [.., kv_heads, 2*head_size] KV cache matches separate NHD."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("XE3 packed KV decode test requires XE3.")
    torch.manual_seed(11)

    num_query_heads, num_kv_heads = heads
    batch_size, block_size, kv_len = 2, 64, 4096
    blocks_per_seq = kv_len // block_size
    num_blocks = batch_size * blocks_per_seq
    fp8_dtype = torch.float8_e4m3fn

    q_bf16 = torch.randn(batch_size,
                         num_query_heads,
                         head_size,
                         dtype=torch.bfloat16)
    k_bf16 = torch.randn(num_blocks,
                         block_size,
                         num_kv_heads,
                         head_size,
                         dtype=torch.bfloat16)
    v_bf16 = torch.randn(num_blocks,
                         block_size,
                         num_kv_heads,
                         head_size,
                         dtype=torch.bfloat16)

    scale_shape = (batch_size, num_kv_heads)
    q_descale = None
    k_descale = None
    v_descale = None
    if prec == "bf16":
        query = q_bf16
        k_sep = k_bf16.contiguous()
        v_sep = v_bf16.contiguous()
    elif prec == "fp8kv":
        query = q_bf16
        k_sep = k_bf16.to(fp8_dtype)
        v_sep = v_bf16.to(fp8_dtype)
        k_descale = torch.tensor(0.5, dtype=torch.float32).expand(scale_shape)
        v_descale = torch.tensor(0.75, dtype=torch.float32).expand(scale_shape)
    else:
        query = q_bf16.to(fp8_dtype)
        k_sep = k_bf16.to(fp8_dtype)
        v_sep = v_bf16.to(fp8_dtype)
        q_descale = torch.tensor(0.5, dtype=torch.float32)
        k_descale = torch.tensor(0.75, dtype=torch.float32).expand(scale_shape)
        v_descale = torch.tensor(0.25, dtype=torch.float32).expand(scale_shape)

    if cross_layer_gap:
        kv_alloc = torch.zeros(
            (num_blocks, 2, block_size, num_kv_heads, 2 * head_size),
            dtype=k_sep.dtype,
        )
        kv_packed = kv_alloc[:, 1]
    else:
        kv_packed = torch.empty(
            (num_blocks, block_size, num_kv_heads, 2 * head_size),
            dtype=k_sep.dtype,
        )
    kv_packed[..., :head_size].copy_(k_sep)
    kv_packed[..., head_size:].copy_(v_sep)
    k_packed = kv_packed[..., :head_size]
    v_packed = kv_packed[..., head_size:]
    if num_kv_heads == 1:
        # Match vLLM V1's canonicalize_singleton_dim_strides(): singleton
        # kv_heads dim gets stride == head_size while token stride is 2*D.
        canon_strides = (k_packed.stride(0), 2 * head_size, head_size, 1)
        k_packed = k_packed.as_strided(k_packed.shape, canon_strides)
        v_packed = v_packed.as_strided(v_packed.shape, canon_strides)

    cu_q = torch.arange(batch_size + 1, dtype=torch.int32)
    seqused_k = torch.full((batch_size, ), kv_len, dtype=torch.int32)
    perm = torch.randperm(num_blocks, dtype=torch.int32)
    block_table = perm.view(batch_size, blocks_per_seq)
    sm_scale = head_size**-0.5

    def _run(k_cache: torch.Tensor, v_cache: torch.Tensor):
        out_buf = torch.empty(batch_size,
                              num_query_heads,
                              head_size,
                              dtype=torch.bfloat16)
        return flash_attn_varlen_func(
            query,
            k_cache,
            v_cache,
            1,
            cu_q,
            kv_len,
            seqused_k=seqused_k,
            softmax_scale=sm_scale,
            causal=False,
            block_table=block_table,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            out=out_buf,
            num_splits_kv=num_splits_kv,
            is_mix_batch=False,
            return_softmax_lse=True,
        )

    out_sep, lse_sep = _run(k_sep, v_sep)
    out_packed, lse_packed = _run(k_packed, v_packed)
    assert torch.equal(out_packed, out_sep)
    assert torch.equal(lse_packed, lse_sep)

    k_lin = k_sep[perm.long()].reshape(batch_size, kv_len, num_kv_heads,
                                       head_size)
    v_lin = v_sep[perm.long()].reshape(batch_size, kv_len, num_kv_heads,
                                       head_size)
    ref_q = query.to(REF_DEVICE).float()
    if q_descale is not None:
        ref_q = ref_q * float(q_descale)
    ref_q = ref_q.unsqueeze(1)
    ref_k = k_lin.to(REF_DEVICE).float()
    ref_v = v_lin.to(REF_DEVICE).float()
    if k_descale is not None:
        ref_k = ref_k * k_descale.to(REF_DEVICE)[:, None, :, None]
    if v_descale is not None:
        ref_v = ref_v * v_descale.to(REF_DEVICE)[:, None, :, None]
    inter_dtype = (fp8_dtype if prec == "fp8" else
                   (torch.float16 if prec == "fp8kv" else torch.bfloat16))
    ref_out, _, ref_lse = fp8_attention_ref(
        ref_q,
        ref_k,
        ref_v,
        causal=False,
        intermediate_dtype=inter_dtype,
        return_lse=True,
    )
    atol = 1.5e-1 if prec == "fp8" else 3e-2
    rtol = 1.5e-1 if prec == "fp8" else 3e-2
    torch.testing.assert_close(lse_packed.to(REF_DEVICE),
                               ref_lse.squeeze(-1).permute(1, 0).float(),
                               atol=5e-2,
                               rtol=1e-2)
    torch.testing.assert_close(out_packed.to(REF_DEVICE).float(),
                               ref_out.squeeze(1).float(),
                               atol=atol,
                               rtol=rtol)


@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("prec", ["bf16", "fp8kv", "fp8"])
@pytest.mark.parametrize(
    "heads", [(16, 2), (64, 4)], ids=["gqa16_2", "gqa64_4"]
)
@torch.inference_mode()
def test_paged_decode_head_major_lb2hnc_kv_cache(
    head_size: int,
    prec: str,
    heads: tuple[int, int],
) -> None:
    """End-to-end reshape_and_cache_flash + paged decode on lb2hnc KV cache."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("XE3 head-major lb2hnc decode test requires XE3.")
    torch.manual_seed(23)

    num_query_heads, num_kv_heads = heads
    batch_size, block_size, kv_len = 4, 64, 1024
    blocks_per_seq = kv_len // block_size
    num_blocks = batch_size * blocks_per_seq
    total_tokens = num_blocks * block_size
    fp8_dtype = torch.float8_e4m3fn

    q_bf16 = torch.randn(batch_size,
                         num_query_heads,
                         head_size,
                         dtype=torch.bfloat16)
    k_tokens = torch.randn(total_tokens,
                           num_kv_heads,
                           head_size,
                           dtype=torch.bfloat16)
    v_tokens = torch.randn(total_tokens,
                           num_kv_heads,
                           head_size,
                           dtype=torch.bfloat16)
    slot_mapping = torch.arange(total_tokens, dtype=torch.int64)

    is_fp8_kv = prec in ("fp8kv", "fp8")
    kv_cache_dtype = "fp8" if is_fp8_kv else "auto"
    k_scale = torch.tensor(0.5, dtype=torch.float32)
    v_scale = torch.tensor(0.75, dtype=torch.float32)

    storage_dtype = torch.uint8 if is_fp8_kv else torch.bfloat16
    lb2_raw = torch.empty(
        (num_blocks, 2, num_kv_heads, block_size, head_size),
        dtype=storage_dtype,
    )
    k_lb2_w = lb2_raw[:, 0].permute(0, 2, 1, 3)
    v_lb2_w = lb2_raw[:, 1].permute(0, 2, 1, 3)
    k_nhd_w = torch.empty(
        (num_blocks, block_size, num_kv_heads, head_size),
        dtype=storage_dtype,
    )
    v_nhd_w = torch.empty_like(k_nhd_w)

    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k_tokens, v_tokens, k_lb2_w, v_lb2_w, slot_mapping, kv_cache_dtype,
        k_scale, v_scale)
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k_tokens, v_tokens, k_nhd_w, v_nhd_w, slot_mapping, kv_cache_dtype,
        k_scale, v_scale)

    k_lb2 = k_lb2_w.view(fp8_dtype) if is_fp8_kv else k_lb2_w
    v_lb2 = v_lb2_w.view(fp8_dtype) if is_fp8_kv else v_lb2_w
    k_nhd = k_nhd_w.view(fp8_dtype) if is_fp8_kv else k_nhd_w
    v_nhd = v_nhd_w.view(fp8_dtype) if is_fp8_kv else v_nhd_w

    q_descale = (torch.tensor(0.5, dtype=torch.float32)
                 if prec == "fp8" else None)
    query = q_bf16.to(fp8_dtype) if prec == "fp8" else q_bf16
    k_descale = (k_scale.expand(batch_size, num_kv_heads)
                 if is_fp8_kv else None)
    v_descale = (v_scale.expand(batch_size, num_kv_heads)
                 if is_fp8_kv else None)

    cu_q = torch.arange(batch_size + 1, dtype=torch.int32)
    seqused_k = torch.full((batch_size, ), kv_len, dtype=torch.int32)
    # Sequential block_table exercises per-seq cyclic K-page start offset too.
    block_table = torch.arange(num_blocks,
                               dtype=torch.int32).view(batch_size,
                                                       blocks_per_seq)
    sm_scale = head_size**-0.5

    def _run(kc, vc):
        return flash_attn_varlen_func(
            query,
            kc,
            vc,
            1,
            cu_q,
            kv_len,
            seqused_k=seqused_k,
            softmax_scale=sm_scale,
            causal=False,
            block_table=block_table,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            is_mix_batch=False,
            return_softmax_lse=True,
        )

    out_lb2, lse_lb2 = _run(k_lb2, v_lb2)
    out_nhd, lse_nhd = _run(k_nhd, v_nhd)
    atol = 3e-2 if prec == "fp8" else 1.5e-2
    torch.testing.assert_close(lse_lb2, lse_nhd, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out_lb2, out_nhd, atol=atol, rtol=atol)

    # Also exercise variable-length compact WorkList split-K through xe_3.
    var_kv_lens = [1024, 768, 512, 256]

    def _run_worklist(kc, vc):
        return flash_attn_varlen_func(
            query,
            kc,
            vc,
            1,
            cu_q,
            max(var_kv_lens),
            host_kv_lens=var_kv_lens,
            softmax_scale=sm_scale,
            causal=True,
            block_table=block_table,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            num_splits_kv=4,
            is_mix_batch=False,
            return_softmax_lse=True,
        )

    out_wl_lb2, lse_wl_lb2 = _run_worklist(k_lb2, v_lb2)
    out_wl_nhd, lse_wl_nhd = _run_worklist(k_nhd, v_nhd)
    torch.testing.assert_close(lse_wl_lb2, lse_wl_nhd, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out_wl_lb2, out_wl_nhd, atol=atol, rtol=atol)


@pytest.mark.parametrize("prec", ["fp8kv", "fp8"])
@pytest.mark.parametrize("block_size,kv_len,num_splits_kv", [
    (64, 1050, 1),
    (128, 1050, 1),
    # 34 tiles split across 2 WGs -> split 1 starts at odd blk_k0=17,
    # exercising unaligned rot_begin=18, rot_end=32, rot_pages=7 (stride=11).
    (128, 2130, 2),
])
@torch.inference_mode()
def test_paged_decode_cyclic_page_rotation(
    prec: str,
    block_size: int,
    kv_len: int,
    num_splits_kv: int,
) -> None:
    """Verify shift/mask cyclic K-page rotation with partial remainder tile."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("XE3 cyclic page rotation test requires XE3.")
    torch.manual_seed(37)

    head_size = 128
    num_query_heads, num_kv_heads = 16, 2
    batch_size = 4
    blocks_per_seq = (kv_len + block_size - 1) // block_size
    num_blocks = batch_size * blocks_per_seq
    fp8_dtype = torch.float8_e4m3fn

    q_bf16 = torch.randn(batch_size,
                         num_query_heads,
                         head_size,
                         dtype=torch.bfloat16)
    k_bf16 = torch.randn(num_blocks,
                         block_size,
                         num_kv_heads,
                         head_size,
                         dtype=torch.bfloat16)
    v_bf16 = torch.randn_like(k_bf16)

    q_scale = (torch.abs(q_bf16).max() / 200).to(torch.float32)
    k_scale = (torch.abs(k_bf16).max() / 200).to(torch.float32)
    v_scale = (torch.abs(v_bf16).max() / 200).to(torch.float32)

    q_in = (q_bf16 / q_scale).to(fp8_dtype) if prec == "fp8" else q_bf16
    k_fp8 = (k_bf16 / k_scale).to(fp8_dtype)
    v_fp8 = (v_bf16 / v_scale).to(fp8_dtype)

    # Poison unused padding slots beyond kv_len with max finite FP8 so any
    # mis-pinned remainder tile immediately corrupts the output.
    last_off = (kv_len - 1) % block_size
    if last_off + 1 < block_size:
        for i in range(batch_size):
            last_blk = i * blocks_per_seq + (kv_len - 1) // block_size
            k_fp8[last_blk, last_off + 1:] = 448.0
            v_fp8[last_blk, last_off + 1:] = -448.0

    cu_q = torch.arange(batch_size + 1, dtype=torch.int32)
    seqused_k = torch.full((batch_size, ), kv_len, dtype=torch.int32)
    block_table = torch.arange(num_blocks,
                               dtype=torch.int32).view(batch_size,
                                                       blocks_per_seq)
    out = torch.empty(batch_size,
                      num_query_heads,
                      head_size,
                      dtype=torch.bfloat16)

    out_got = flash_attn_varlen_func(
        q_in,
        k_fp8,
        v_fp8,
        1,
        cu_q,
        kv_len,
        seqused_k=seqused_k,
        softmax_scale=head_size**-0.5,
        causal=False,
        block_table=block_table,
        q_descale=q_scale if prec == "fp8" else None,
        k_descale=k_scale.expand(batch_size, num_kv_heads),
        v_descale=v_scale.expand(batch_size, num_kv_heads),
        num_splits_kv=num_splits_kv,
        out=out,
        is_mix_batch=False,
    )

    ref_outs = []
    for i in range(batch_size):
        blks = block_table[i].cpu().tolist()
        k_g = k_fp8[blks].reshape(-1, num_kv_heads, head_size)[:kv_len]
        v_g = v_fp8[blks].reshape(-1, num_kv_heads, head_size)[:kv_len]
        q_r = q_in[i:i + 1].to(REF_DEVICE).to(torch.float32)
        if prec == "fp8":
            q_r = q_r * q_scale.to(REF_DEVICE)
        k_r = k_g.to(REF_DEVICE).to(torch.float32) * k_scale.to(REF_DEVICE)
        v_r = v_g.to(REF_DEVICE).to(torch.float32) * v_scale.to(REF_DEVICE)
        inter_dt = fp8_dtype if prec == "fp8" else torch.bfloat16
        ref_i, _ = fp8_attention_ref(
            q_r.unsqueeze(0),
            k_r.unsqueeze(0),
            v_r.unsqueeze(0),
            causal=False,
            intermediate_dtype=inter_dt,
        )
        ref_outs.append(ref_i[0])
    ref_out = torch.cat(ref_outs)
    atol = 1.5e-1 if prec == "fp8" else 3e-2
    torch.testing.assert_close(out_got.to(REF_DEVICE).float(),
                               ref_out.float(),
                               atol=atol,
                               rtol=atol)


@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("prec", ["bf16", "fp8kv", "fp8"])
@pytest.mark.parametrize(
    "heads", [(16, 2), (32, 4), (64, 8)],
    ids=["gqa16_2", "gqa32_4", "gqa64_8"],
)
@torch.inference_mode()
def test_paged_decode_head_major_lbhn2c_kv_cache(
    head_size: int,
    prec: str,
    heads: tuple[int, int],
) -> None:
    """End-to-end reshape_and_cache_flash + paged decode on lbhn2c KV cache."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("XE3 head-major lbhn2c decode test requires XE3.")
    torch.manual_seed(29)

    num_query_heads, num_kv_heads = heads
    batch_size, block_size, kv_len = 4, 64, 1024
    blocks_per_seq = kv_len // block_size
    num_blocks = batch_size * blocks_per_seq
    total_tokens = num_blocks * block_size
    fp8_dtype = torch.float8_e4m3fn

    q_bf16 = torch.randn(batch_size,
                         num_query_heads,
                         head_size,
                         dtype=torch.bfloat16)
    k_tokens = torch.randn(total_tokens,
                           num_kv_heads,
                           head_size,
                           dtype=torch.bfloat16)
    v_tokens = torch.randn(total_tokens,
                           num_kv_heads,
                           head_size,
                           dtype=torch.bfloat16)
    slot_mapping = torch.arange(total_tokens, dtype=torch.int64)

    is_fp8_kv = prec in ("fp8kv", "fp8")
    kv_cache_dtype = "fp8" if is_fp8_kv else "auto"
    k_scale = torch.tensor(0.5, dtype=torch.float32)
    v_scale = torch.tensor(0.75, dtype=torch.float32)

    storage_dtype = torch.uint8 if is_fp8_kv else torch.bfloat16
    lbhn2c_raw = torch.empty(
        (num_blocks, num_kv_heads, block_size, 2, head_size),
        dtype=storage_dtype,
    )
    k_hn2_w = lbhn2c_raw[:, :, :, 0, :].permute(0, 2, 1, 3)
    v_hn2_w = lbhn2c_raw[:, :, :, 1, :].permute(0, 2, 1, 3)
    k_nhd_w = torch.empty(
        (num_blocks, block_size, num_kv_heads, head_size),
        dtype=storage_dtype,
    )
    v_nhd_w = torch.empty_like(k_nhd_w)

    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k_tokens, v_tokens, k_hn2_w, v_hn2_w, slot_mapping, kv_cache_dtype,
        k_scale, v_scale)
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k_tokens, v_tokens, k_nhd_w, v_nhd_w, slot_mapping, kv_cache_dtype,
        k_scale, v_scale)

    k_hn2 = k_hn2_w.view(fp8_dtype) if is_fp8_kv else k_hn2_w
    v_hn2 = v_hn2_w.view(fp8_dtype) if is_fp8_kv else v_hn2_w
    k_nhd = k_nhd_w.view(fp8_dtype) if is_fp8_kv else k_nhd_w
    v_nhd = v_nhd_w.view(fp8_dtype) if is_fp8_kv else v_nhd_w

    q_descale = (torch.tensor(0.5, dtype=torch.float32)
                 if prec == "fp8" else None)
    query = q_bf16.to(fp8_dtype) if prec == "fp8" else q_bf16
    k_descale = (k_scale.expand(batch_size, num_kv_heads)
                 if is_fp8_kv else None)
    v_descale = (v_scale.expand(batch_size, num_kv_heads)
                 if is_fp8_kv else None)

    cu_q = torch.arange(batch_size + 1, dtype=torch.int32)
    seqused_k = torch.full((batch_size, ), kv_len, dtype=torch.int32)
    block_table = torch.randperm(num_blocks,
                                 dtype=torch.int32).view(batch_size,
                                                         blocks_per_seq)
    sm_scale = head_size**-0.5

    def _run(kc, vc):
        return flash_attn_varlen_func(
            query,
            kc,
            vc,
            1,
            cu_q,
            kv_len,
            seqused_k=seqused_k,
            softmax_scale=sm_scale,
            causal=False,
            block_table=block_table,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            is_mix_batch=False,
            return_softmax_lse=True,
        )

    out_hn2, lse_hn2 = _run(k_hn2, v_hn2)
    out_nhd, lse_nhd = _run(k_nhd, v_nhd)
    atol = 3e-2 if prec == "fp8" else 1.5e-2
    torch.testing.assert_close(lse_hn2, lse_nhd, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out_hn2, out_nhd, atol=atol, rtol=atol)

    # Variable-length compact WorkList split-K path.
    var_kv_lens = [1024, 768, 512, 256]

    def _run_worklist(kc, vc):
        return flash_attn_varlen_func(
            query,
            kc,
            vc,
            1,
            cu_q,
            max(var_kv_lens),
            host_kv_lens=var_kv_lens,
            softmax_scale=sm_scale,
            causal=True,
            block_table=block_table,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            num_splits_kv=4,
            is_mix_batch=False,
            return_softmax_lse=True,
        )

    out_wl_hn2, lse_wl_hn2 = _run_worklist(k_hn2, v_hn2)
    out_wl_nhd, lse_wl_nhd = _run_worklist(k_nhd, v_nhd)
    torch.testing.assert_close(lse_wl_hn2, lse_wl_nhd, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(out_wl_hn2, out_wl_nhd, atol=atol, rtol=atol)


@pytest.mark.parametrize(
    "case",
    [
        # Large sink logit >> max(Q*K): exercises max(rA_max, sink_logit)
        # overflow-proof rescaling across single-split, multi-split, q8/q16/q32.
        ("bf16", 128, 32, 4, 512, 120.0, 1, False),
        ("bf16", 128, 32, 4, 1024, 120.0, 4, False),
        ("bf16", 256, 16, 2, 512, 120.0, 2, False),
        ("bf16", 256, 64, 4, 512, 120.0, 2, False),
        ("bf16", 256, 96, 4, 512, 120.0, 2, False),
        ("fp8kv", 128, 32, 4, 512, 120.0, 2, False),
        ("fp8kv", 256, 16, 2, 512, 120.0, 2, False),
        ("fp8", 128, 32, 4, 512, 20.0, 2, False),
        ("fp8", 256, 24, 4, 512, 20.0, 2, False),
        # Asymmetric k_blk=0 (-170..-240 logit) vs k_blk=1 (+5..+8 logit):
        # folding sink before reduce_A overflows exp2 -> 0 * inf = NaN.
        ("bf16", 128, 32, 4, 64, 5.0, 1, True),
        ("bf16", 256, 16, 2, 64, 5.0, 1, True),
        ("bf16", 256, 64, 4, 64, 5.0, 1, True),
        ("bf16", 256, 96, 4, 64, 5.0, 1, True),
        ("bf16", 128, 32, 4, 512, 5.0, 4, True),
        ("fp8kv", 128, 32, 4, 64, 5.0, 1, True),
        ("fp8kv", 256, 16, 2, 64, 5.0, 1, True),
        # Short kv_len=10: k_blk=1..3 have all keys masked (-FLT_MAX).
        ("bf16", 128, 32, 4, 10, 5.0, 1, False),
        ("bf16", 256, 64, 4, 10, 120.0, 1, False),
        ("fp8", 128, 32, 4, 10, 20.0, 1, False),
        # Partial-tail head_group_q (not divisible by out_rows / q_tile_rows),
        # fp16 precision, and -inf sink entries.
        ("bf16", 128, 5, 1, 512, 120.0, 4, False),
        ("bf16", 256, 19, 1, 512, 120.0, 2, False),
        ("bf16", 256, 35, 1, 512, 120.0, 2, False),
        ("fp16", 256, 19, 1, 512, 120.0, 2, False),
        ("bf16", 128, 8, 1, 512, float("-inf"), 4, False),
        ("bf16", 256, 32, 1, 512, float("-inf"), 2, False),
    ],
)
@torch.inference_mode()
def test_paged_decode_sink_epilogue_edge_cases(case) -> None:
    """Verify DecodeFwdEpilogue post-reduce_A Sink folding and SLM padding."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("XE3 sink epilogue edge-case test requires XE3.")
    torch.manual_seed(43)

    from vllm_xpu_kernels.flash_attn_interface import ref_paged_attn

    (prec, head_size, num_query_heads, num_kv_heads, kv_len, sink_val, splits,
     asym_k0) = case
    batch_size, block_size = 4, 64
    blocks_per_seq = (kv_len + block_size - 1) // block_size
    num_blocks = batch_size * blocks_per_seq
    fp8_dtype = torch.float8_e4m3fn
    if prec == "fp16":
        q_dtype = kv_dtype = out_dtype = torch.float16
    elif prec == "bf16":
        q_dtype = kv_dtype = out_dtype = torch.bfloat16
    elif prec == "fp8kv":
        q_dtype = out_dtype = torch.bfloat16
        kv_dtype = fp8_dtype
    else:
        q_dtype = kv_dtype = fp8_dtype
        out_dtype = torch.bfloat16

    q = (torch.randn(batch_size, num_query_heads, head_size,
                     dtype=torch.bfloat16) * 0.5).to(q_dtype)
    k = (torch.randn(num_blocks, block_size, num_kv_heads, head_size,
                     dtype=torch.bfloat16) * 0.5).to(kv_dtype)
    v = (torch.randn(num_blocks, block_size, num_kv_heads, head_size,
                     dtype=torch.bfloat16) * 0.5).to(kv_dtype)
    if asym_k0:
        q = torch.ones(batch_size, num_query_heads, head_size,
                       dtype=torch.bfloat16).to(q_dtype)
        k_f = torch.full((num_blocks, block_size, num_kv_heads, head_size),
                         0.5,
                         dtype=torch.bfloat16)
        k_f[:, :16] = -15.0
        k = k_f.to(kv_dtype)

    block_table = torch.randperm(num_blocks,
                                 dtype=torch.int32).view(batch_size,
                                                         blocks_per_seq)
    cu_q = torch.arange(batch_size + 1, dtype=torch.int32)
    seqused_k = torch.full((batch_size, ), kv_len, dtype=torch.int32)
    scale_1 = torch.ones((1, ), dtype=torch.float32)
    # Vary per-head sink values so any q_row / rblk_q / a_tile indexing error
    # is caught instead of masked by identical values across heads.
    if sink_val == float("-inf"):
        s_vals = [
            float("-inf") if i % 2 == 0 else float((i * 11) % 80 - 10)
            for i in range(num_query_heads)
        ]
    else:
        offsets = torch.arange(num_query_heads, dtype=torch.float32)
        if prec == "fp8":
            s_vals = (sink_val - (offsets % 7) * 2.0).tolist()
        else:
            s_vals = (sink_val - (offsets % 9) * 3.0).tolist()
    s_aux = torch.tensor(s_vals, dtype=torch.float32).to(q_dtype)
    out = torch.empty(batch_size,
                      num_query_heads,
                      head_size,
                      dtype=out_dtype)

    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        1,
        cu_q,
        kv_len,
        seqused_k=seqused_k,
        softmax_scale=head_size**-0.5,
        causal=False,
        block_table=block_table,
        out=out,
        q_descale=scale_1 if prec == "fp8" else None,
        k_descale=scale_1 if prec in ("fp8", "fp8kv") else None,
        v_descale=scale_1 if prec in ("fp8", "fp8kv") else None,
        s_aux=s_aux,
        num_splits_kv=splits,
        is_mix_batch=False,
        return_softmax_lse=True,
    )
    ref_out, ref_lse = ref_paged_attn(
        q.to(REF_DEVICE),
        k.to(REF_DEVICE),
        v.to(REF_DEVICE),
        [1] * batch_size,
        [kv_len] * batch_size,
        block_table.to(REF_DEVICE),
        head_size**-0.5,
        window_size_left=-1,
        window_size_right=-1,
        is_paged=True,
        casual=False,
        sink=s_aux.to(REF_DEVICE).float(),
        q_descale=scale_1.to(REF_DEVICE) if prec == "fp8" else None,
        k_descale=scale_1.to(REF_DEVICE) if prec in ("fp8", "fp8kv") else None,
        v_descale=scale_1.to(REF_DEVICE) if prec in ("fp8", "fp8kv") else None,
        is_fp8kv=(prec in ("fp8", "fp8kv")),
        is_fp8_query=(prec == "fp8"),
        dtype=out_dtype,
        return_softmax_lse=True,
    )
    assert not torch.isnan(out).any()
    assert not torch.isnan(lse).any()
    tol = 8e-2 if prec == "fp8" else 3e-2
    torch.testing.assert_close(out.to(REF_DEVICE).float(),
                               ref_out.float(),
                               atol=tol,
                               rtol=tol)
    torch.testing.assert_close(lse.to(REF_DEVICE).float(),
                               ref_lse.float(),
                               atol=1.5e-1,
                               rtol=2e-2)


@pytest.mark.parametrize("prec", ["bf16", "fp8kv", "fp8"], ids=format_tc)
@pytest.mark.parametrize(
    "heads_qlen",
    [
        (20, 2, 1),  # 10 rows -> q16_h128_p64 (2x2 fp16 MMA on fp8kv)
        (64, 8, 2),  # 16 rows -> q16_h128_p64
        (64, 8, 3),  # 24 rows -> q32_h128_p64
        (64, 8, 4),  # 32 rows -> q32_h128_p64
        (40, 4, 4),  # 40 rows -> q64_h128_p64
        (64, 8, 8),  # 64 rows -> q64_h128_p64
    ],
    ids=format_tc,
)
@torch.inference_mode()
def test_spec_decode_packed_hd128_q16_q32_q64(
    monkeypatch: pytest.MonkeyPatch,
    prec: str,
    heads_qlen: tuple[int, int, int],
) -> None:
    """Verify XE3 head_dim=128 q16/q32/q64 packed decode tiles against ref."""
    import vllm_xpu_kernels.flash_attn_interface as fa_iface
    ref_paged_attn = fa_iface.ref_paged_attn

    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("XE3 q32/q64 packed decode tiles require XE3.")
    torch.manual_seed(2026)

    def _no_fallback(*args, **kwargs):
        raise AssertionError("Unexpected fallback to reference attention")

    monkeypatch.setattr(fa_iface, "_fallback_varlen_attn", _no_fallback)

    num_query_heads, num_kv_heads, q_len = heads_qlen
    head_size, block_size = 128, 64
    # For full fp8 on q32/q64, exercise both latency-bound (<= 4 WGs/Xe core)
    # and throughput-bound (> 4 WGs/Xe core) subgroup layouts.
    kv_lens_cases = [[1024, 300]]
    if prec == "fp8" and (num_query_heads // num_kv_heads) * q_len > 16:
        kv_lens_cases.append([512 + (i % 7) * 37 for i in range(36)])

    packed_calls = {"n": 0}
    orig_packed = fa_iface._spec_decode_packed_varlen_fwd

    def _wrapped_packed(*args, **kwargs):
        res = orig_packed(*args, **kwargs)
        packed_calls["n"] += 1
        return res

    monkeypatch.setattr(fa_iface, "_spec_decode_packed_varlen_fwd",
                        _wrapped_packed)

    for kv_lens in kv_lens_cases:
        packed_calls["n"] = 0
        num_seqs = len(kv_lens)
        max_kv_len = max(kv_lens)
        blocks_per_seq = (max_kv_len + block_size - 1) // block_size
        num_blocks = num_seqs * blocks_per_seq
        fp8_dtype = torch.float8_e4m3fn
        scale = head_size**-0.5

        q_bf16 = torch.randn(num_seqs * q_len,
                             num_query_heads,
                             head_size,
                             dtype=torch.bfloat16)
        k_bf16 = torch.randn(num_blocks,
                             block_size,
                             num_kv_heads,
                             head_size,
                             dtype=torch.bfloat16)
        v_bf16 = torch.randn_like(k_bf16)

        q_descale = k_descale = v_descale = None
        scale_shape = (num_seqs, num_kv_heads)
        if prec == "bf16":
            q_in, k_in, v_in = q_bf16, k_bf16, v_bf16
        elif prec == "fp8kv":
            q_in = q_bf16
            k_descale = (k_bf16.abs().max() / 200).float()
            v_descale = (v_bf16.abs().max() / 200).float()
            k_in = (k_bf16 / k_descale).to(fp8_dtype)
            v_in = (v_bf16 / v_descale).to(fp8_dtype)
        else:
            q_descale = (q_bf16.abs().max() / 200).float()
            k_descale = (k_bf16.abs().max() / 200).float()
            v_descale = (v_bf16.abs().max() / 200).float()
            q_in = (q_bf16 / q_descale).to(fp8_dtype)
            k_in = (k_bf16 / k_descale).to(fp8_dtype)
            v_in = (v_bf16 / v_descale).to(fp8_dtype)

        cu_q = torch.arange(0, (num_seqs + 1) * q_len, q_len, dtype=torch.int32)
        seq_k = torch.tensor(kv_lens, dtype=torch.int32)
        block_table = torch.randperm(num_blocks, dtype=torch.int32).view(
            num_seqs, blocks_per_seq)
        out = torch.empty(num_seqs * q_len,
                          num_query_heads,
                          head_size,
                          dtype=torch.bfloat16)

        flash_attn_varlen_func(
            q_in,
            k_in,
            v_in,
            q_len,
            cu_q,
            max_kv_len,
            seqused_k=seq_k,
            softmax_scale=scale,
            causal=True,
            block_table=block_table,
            q_descale=q_descale,
            k_descale=(None if k_descale is None else k_descale.expand(
                scale_shape)),
            v_descale=(None if v_descale is None else v_descale.expand(
                scale_shape)),
            out=out,
        )
        if q_len > 1:
            assert packed_calls["n"] == 1

        ref_out = ref_paged_attn(
            query=q_in.to(REF_DEVICE),
            key_cache=k_in.to(REF_DEVICE),
            value_cache=v_in.to(REF_DEVICE),
            query_lens=[q_len] * num_seqs,
            kv_lens=kv_lens,
            block_tables=block_table.to(REF_DEVICE),
            scale=scale,
            casual=True,
            is_paged=True,
            q_descale=None if q_descale is None else q_descale.to(REF_DEVICE),
            k_descale=None if k_descale is None else k_descale.to(REF_DEVICE),
            v_descale=None if v_descale is None else v_descale.to(REF_DEVICE),
            window_size_left=-1,
            window_size_right=-1,
            is_fp8kv=(prec != "bf16"),
            is_fp8_query=(prec == "fp8"),
            dtype=torch.bfloat16,
        )
        atol = 1e-1 if prec == "fp8" else 2e-2
        rtol = 1e-1 if prec == "fp8" else 1.5e-2
        torch.testing.assert_close(out.to(REF_DEVICE),
                                   ref_out,
                                   atol=atol,
                                   rtol=rtol)


@pytest.mark.parametrize(
    "head_size,is_paged,is_causal,return_lse",
    [
        pytest.param(256, True, True, True, id="h256-paged-causal-lse"),
        pytest.param(256, True, False, True, id="h256-paged-global-lse"),
        pytest.param(256, False, True, False, id="h256-nonpaged-causal"),
        pytest.param(128, False, False, True, id="h128-nonpaged-global-lse"),
    ],
)
@torch.inference_mode()
def test_chunk_prefill_full_fp8_large_batch_offsets(
    monkeypatch: pytest.MonkeyPatch,
    head_size: int,
    is_paged: bool,
    is_causal: bool,
    return_lse: bool,
) -> None:
    """Verify 64-bit batch offsets in full-fp8 chunk prefill past 2^31."""
    import vllm_xpu_kernels.flash_attn_interface as fa_iface

    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("Full fp8 attention is XE3-only (CRI simulator / NVL-P).")

    def _no_fallback(*args, **kwargs):
        raise AssertionError("Unexpected fallback to reference attention")

    monkeypatch.setattr(fa_iface, "_fallback_varlen_attn", _no_fallback)

    seq_len = 64
    num_query_heads, num_kv_heads = (64 if head_size == 256 else 128), 4
    num_seqs = 2065
    total_q = num_seqs * seq_len
    assert (num_seqs - 1) * seq_len * num_query_heads * head_size > (1 << 31)

    needed_bytes = ((13 if is_paged else 21) << 30)
    free_mem, total_mem = torch.xpu.mem_get_info()
    if needed_bytes > 0.6 * total_mem or needed_bytes > free_mem:
        pytest.skip(f"needs ~{needed_bytes / 2**30:.1f} GiB, "
                    f"free {free_mem / 2**30:.1f} GiB")

    torch.manual_seed(2026)
    fp8_dtype = torch.float8_e4m3fn
    scale = head_size**-0.5
    one = torch.ones((1, ), dtype=torch.float32)

    # Pad the lower half so 32-bit wraps stay mapped instead of faulting.
    q_templates = (torch.randn(16,
                               seq_len,
                               num_query_heads,
                               head_size,
                               dtype=torch.bfloat16) * 0.5).to(fp8_dtype)
    seq_ids = torch.arange(num_seqs) % 16
    q_slab = torch.zeros((2 * total_q, num_query_heads, head_size),
                         dtype=fp8_dtype)
    q_fp8 = q_slab[total_q:]
    q_fp8.view(num_seqs, seq_len, num_query_heads,
               head_size).copy_(q_templates[seq_ids])

    out_slab = torch.full((2 * total_q, num_query_heads, head_size),
                          float("nan"),
                          dtype=torch.bfloat16)
    out = out_slab[total_q:]
    cu_q = torch.arange(0, (num_seqs + 1) * seq_len,
                        seq_len,
                        dtype=torch.int32)

    kv_kwargs = {}
    if is_paged:
        num_blocks = 16
        k_fp8 = (torch.randn(num_blocks,
                             seq_len,
                             num_kv_heads,
                             head_size,
                             dtype=torch.bfloat16) * 0.5).to(fp8_dtype)
        v_fp8 = (torch.randn(num_blocks,
                             seq_len,
                             num_kv_heads,
                             head_size,
                             dtype=torch.bfloat16) * 0.5).to(fp8_dtype)
        block_table = seq_ids.to(torch.int32).unsqueeze(1)
        kv_kwargs["seqused_k"] = torch.full((num_seqs, ),
                                            seq_len,
                                            dtype=torch.int32)
        kv_kwargs["block_table"] = block_table
    else:
        k_templates = (torch.randn(16,
                                   seq_len,
                                   num_kv_heads,
                                   head_size,
                                   dtype=torch.bfloat16) * 0.5).to(fp8_dtype)
        v_templates = (torch.randn(16,
                                   seq_len,
                                   num_kv_heads,
                                   head_size,
                                   dtype=torch.bfloat16) * 0.5).to(fp8_dtype)
        k_slab = torch.zeros((2 * total_q, num_query_heads, head_size),
                             dtype=fp8_dtype)
        v_slab = torch.zeros((2 * total_q, num_query_heads, head_size),
                             dtype=fp8_dtype)
        k_fp8 = k_slab[total_q:, :num_kv_heads, :]
        v_fp8 = v_slab[total_q:, :num_kv_heads, :]
        k_fp8.view(num_seqs, seq_len, num_kv_heads,
                   head_size).copy_(k_templates[seq_ids])
        v_fp8.view(num_seqs, seq_len, num_kv_heads,
                   head_size).copy_(v_templates[seq_ids])
        assert (num_seqs - 1) * seq_len * k_fp8.stride(0) > (1 << 31)
        kv_kwargs["cu_seqlens_k"] = cu_q

    res = flash_attn_varlen_func(
        q_fp8,
        k_fp8,
        v_fp8,
        seq_len,
        cu_q,
        seq_len,
        softmax_scale=scale,
        causal=is_causal,
        q_descale=one,
        k_descale=one.expand(num_seqs, num_kv_heads),
        v_descale=one.expand(num_seqs, num_kv_heads),
        out=out,
        is_mix_batch=False,
        return_softmax_lse=return_lse,
        **kv_kwargs,
    )
    lse = res[1] if return_lse else None

    assert torch.isfinite(out).all()
    if lse is not None:
        assert torch.isfinite(lse).all()

    for b in (0, 1, 2062, 2063, num_seqs - 1):
        s0, s1 = b * seq_len, (b + 1) * seq_len
        ref_q = q_fp8[s0:s1].to(REF_DEVICE).float().unsqueeze(0)
        if is_paged:
            blk = int(block_table[b, 0].item())
            ref_k = k_fp8[blk].to(REF_DEVICE).float().unsqueeze(0)
            ref_v = v_fp8[blk].to(REF_DEVICE).float().unsqueeze(0)
        else:
            ref_k = k_fp8[s0:s1].to(REF_DEVICE).float().unsqueeze(0)
            ref_v = v_fp8[s0:s1].to(REF_DEVICE).float().unsqueeze(0)
        if return_lse:
            ref_out, _, ref_lse = fp8_attention_ref(
                ref_q,
                ref_k,
                ref_v,
                causal=is_causal,
                intermediate_dtype=fp8_dtype,
                return_lse=True,
            )
            torch.testing.assert_close(lse[:, s0:s1].to(REF_DEVICE),
                                       ref_lse[0].float(),
                                       atol=5e-2,
                                       rtol=1e-2)
        else:
            ref_out, _ = fp8_attention_ref(
                ref_q,
                ref_k,
                ref_v,
                causal=is_causal,
                intermediate_dtype=fp8_dtype,
                return_lse=False,
            )
        torch.testing.assert_close(out[s0:s1].to(REF_DEVICE).float(),
                                   ref_out[0].float(),
                                   atol=1e-1,
                                   rtol=1e-1)

    del q_slab, out_slab, lse
    if not is_paged:
        del k_slab, v_slab
    torch.xpu.empty_cache()


# Regression for the Intel Xe 2D block-load 24-bit surface-height limit
# (kXeMaxSurfaceRows = 2**24 = 16,777,216 rows) in full-fp8 chunk prefill.
# Head-major KV caches (lb2hnc / lbhn2c) multiply page_stride_elements by
# 2*Hkv / Hkv, so realistic CRI pools easily exceed 2**24 rows (e.g. Hkv=4,
# block_size=64 in lb2hnc crosses 2**24 at 32,768 blocks). Without
# LargeSurfaceKernel in chunk_prefill_fp8, blocks above the wrapped height
# silently read zeros.
LARGE_SURFACE_FP8_PREFILL_CASES = [
    # head 128, lb2hnc, Hkv=4 (page_stride=512), causal multi-tile Q + low-wave
    (128, (16, 4), 64, "lb2hnc", True, None, False, [(384, 768), (64, 512)]),
    # head 128, lb2hnc, Hkv=8 (page_stride=1024, spans 3 sub-surfaces),
    # non-causal + softmax_lse
    (128, (32, 8), 64, "lb2hnc", False, None, True, [(256, 768), (128, 512)]),
    # head 128, lb2hnc, Hkv=4, causal sliding window (LocalMask -> !kPreloadV)
    (128, (16, 4), 64, "lb2hnc", True, 128, False, [(256, 768)]),
    # head 256, lb2hnc, non-pow2 Hkv=3 (page_stride=384, 2**24 % 384 != 0),
    # causal (PreloadK DTiles=2)
    (256, (12, 3), 64, "lb2hnc", True, None, False, [(320, 640), (64, 384)]),
    # head 256, lb2hnc, Hkv=4, non-causal + softmax_lse (PreloadK DTiles=2)
    (256, (16, 4), 64, "lb2hnc", False, None, True, [(320, 640), (96, 384)]),
    # head 256, lb2hnc, Hkv=4, causal sliding window (LocalMask -> !PreloadK)
    (256, (16, 4), 64, "lb2hnc", True, 128, False, [(192, 512)]),
    # head 256, lbhn2c, Hkv=8 (page_stride=512), causal
    (256, (32, 8), 64, "lbhn2c", True, None, False, [(320, 640)]),
    # head 128, lb2hnc, Hkv=2, block_size=320 (page_stride=1280): block 13107
    # starts at row 16,776,960 (sub-surface 0) and its 5th 64-token tile lands
    # at row 16,777,216 (sub-surface 1), exercising an intra-page crossing.
    (128, (16, 2), 320, "lb2hnc", True, None, False, [(384, 960), (64, 640)]),
]


@pytest.mark.parametrize("case", LARGE_SURFACE_FP8_PREFILL_CASES)
@torch.inference_mode()
def test_chunk_prefill_full_fp8_large_surface_height(
    monkeypatch: pytest.MonkeyPatch,
    case: tuple,
) -> None:
    """Full-fp8 chunk prefill on paged pools taller than 2**24 rows."""
    if not _is_xe3():
        pytest.skip("Full-fp8 chunk prefill is XE3-only")

    import vllm_xpu_kernels.flash_attn_interface as fa_iface

    def _no_fallback(*args, **kwargs):
        raise AssertionError("unexpected fallback to PyTorch reference")

    monkeypatch.setattr(fa_iface, "_fallback_varlen_attn", _no_fallback)

    (head_size, (num_query_heads, num_kv_heads), block_size, layout, is_causal,
     window_left, return_lse, seq_lens) = case
    fp8_dtype = torch.float8_e4m3fn
    o_dtype = torch.bfloat16
    surface_limit = 1 << 24

    page_stride = (2 * num_kv_heads *
                   block_size if layout == "lb2hnc" else num_kv_heads *
                   block_size)
    boundary_block = surface_limit // page_stride
    # Span past the first (or second for Hkv=8) 2**24 boundary.
    num_blocks = (boundary_block * 2 + 128
                  if layout == "lb2hnc" and num_kv_heads >= 8 else
                  boundary_block + 512)
    effective_total = (num_blocks - 1) * page_stride + block_size
    assert effective_total > surface_limit

    pool_bytes = num_blocks * 2 * num_kv_heads * block_size * head_size
    total_mem = torch.xpu.get_device_properties(0).total_memory
    if pool_bytes > 0.5 * total_mem:
        pytest.skip(f"needs ~{pool_bytes / 2**30:.1f} GiB, "
                    f"device has {total_mem / 2**30:.1f} GiB")

    with torch.device("xpu:0"):
        torch.manual_seed(4242)
        num_seqs = len(seq_lens)
        query_lens = [q for q, _ in seq_lens]
        kv_lens = [k for _, k in seq_lens]
        max_q = max(query_lens)
        max_k = max(kv_lens)
        scale = head_size**-0.5

        blocks_per_seq = [(k + block_size - 1) // block_size for k in kv_lens]
        max_blocks_per_seq = max(blocks_per_seq)
        total_used_blocks = sum(blocks_per_seq)

        # Allocate the tall head-major FP8 pool and scatter compact random K/V
        # blocks into positions spanning sub-surface 0, exact boundary blocks,
        # sub-surface 1, and (when present) sub-surface 2 in alternating order.
        if layout == "lb2hnc":
            raw = torch.zeros(
                (num_blocks, 2, num_kv_heads, block_size, head_size),
                dtype=fp8_dtype,
            )
            key_cache = raw[:, 0].permute(0, 2, 1, 3)
            value_cache = raw[:, 1].permute(0, 2, 1, 3)
        else:
            raw = torch.zeros(
                (num_blocks, num_kv_heads, block_size, 2, head_size),
                dtype=fp8_dtype,
            )
            key_cache = raw[:, :, :, 0, :].permute(0, 2, 1, 3)
            value_cache = raw[:, :, :, 1, :].permute(0, 2, 1, 3)

        # Build physical block IDs that exercise:
        #   - starting above the 2**24 boundary (kv_surf != 0 init)
        #   - crossing the exact boundary block (including intra-page crossing)
        #   - ping-ponging across sub-surfaces so kv_surf != pf_surf
        high_surf2 = num_blocks - 1
        candidate_ids = [
            boundary_block + 200,
            boundary_block,
            boundary_block - 1,
            boundary_block + 1,
            3,
            high_surf2,
            boundary_block + 50,
            boundary_block - 2,
            high_surf2 - 5,
            17,
        ]
        used_ids: list[int] = []
        seen: set[int] = set()
        for bid in candidate_ids:
            if len(used_ids) >= total_used_blocks:
                break
            if 0 <= bid < num_blocks and bid not in seen:
                used_ids.append(bid)
                seen.add(bid)
        cursor = boundary_block + 10
        while len(used_ids) < total_used_blocks:
            for bid in (cursor, cursor - boundary_block, num_blocks - 1 -
                        (cursor - boundary_block)):
                if len(used_ids) >= total_used_blocks:
                    break
                if 0 <= bid < num_blocks and bid not in seen:
                    used_ids.append(bid)
                    seen.add(bid)
            cursor += 1

        k_compact_bf16 = torch.randn(
            (total_used_blocks, block_size, num_kv_heads, head_size),
            dtype=torch.bfloat16,
        )
        v_compact_bf16 = torch.randn_like(k_compact_bf16)
        q_bf16 = torch.randn(
            (sum(query_lens), num_query_heads, head_size),
            dtype=torch.bfloat16,
        )
        q_descale = (q_bf16.abs().max() / 200).float()
        k_descale = (k_compact_bf16.abs().max() / 200).float()
        v_descale = (v_compact_bf16.abs().max() / 200).float()
        q_fp8 = (q_bf16 / q_descale).to(fp8_dtype)
        k_compact_fp8 = (k_compact_bf16 / k_descale).to(fp8_dtype)
        v_compact_fp8 = (v_compact_bf16 / v_descale).to(fp8_dtype)

        used_ids_t = torch.tensor(used_ids, dtype=torch.long)
        key_cache[used_ids_t] = k_compact_fp8
        value_cache[used_ids_t] = v_compact_fp8

        block_table = torch.zeros((num_seqs, max_blocks_per_seq),
                                  dtype=torch.int32)
        compact_block_table = torch.zeros_like(block_table)
        offset = 0
        for s_idx, n_blk in enumerate(blocks_per_seq):
            block_table[s_idx, :n_blk] = torch.tensor(
                used_ids[offset:offset + n_blk], dtype=torch.int32)
            compact_block_table[s_idx, :n_blk] = torch.arange(
                offset, offset + n_blk, dtype=torch.int32)
            offset += n_blk

        cu_q = torch.tensor([0] + list(torch.cumsum(
            torch.tensor(query_lens), dim=0).tolist()),
                            dtype=torch.int32)
        seq_k = torch.tensor(kv_lens, dtype=torch.int32)
        scale_shape = (num_seqs, num_kv_heads)
        out = torch.empty(sum(query_lens),
                          num_query_heads,
                          head_size,
                          dtype=o_dtype)
        window_size = ([window_left, 0]
                       if window_left is not None and is_causal else
                       [window_left, window_left]
                       if window_left is not None else [-1, -1])

        res = flash_attn_varlen_func(
            q_fp8,
            key_cache,
            value_cache,
            max_seqlen_q=max_q,
            cu_seqlens_q=cu_q,
            max_seqlen_k=max_k,
            seqused_k=seq_k,
            softmax_scale=scale,
            causal=is_causal,
            window_size=window_size,
            block_table=block_table,
            return_softmax_lse=return_lse,
            q_descale=q_descale,
            k_descale=k_descale.expand(scale_shape),
            v_descale=v_descale.expand(scale_shape),
            out=out,
        )
        if return_lse:
            out, lse = res

        ref_res = fa_iface.ref_paged_attn(
            query=q_fp8.to(REF_DEVICE),
            key_cache=k_compact_fp8.to(REF_DEVICE),
            value_cache=v_compact_fp8.to(REF_DEVICE),
            query_lens=query_lens,
            kv_lens=kv_lens,
            block_tables=compact_block_table.to(REF_DEVICE),
            scale=scale,
            casual=is_causal,
            is_paged=True,
            q_descale=q_descale.to(REF_DEVICE),
            k_descale=k_descale.to(REF_DEVICE),
            v_descale=v_descale.to(REF_DEVICE),
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            is_fp8kv=True,
            is_fp8_query=True,
            dtype=o_dtype,
            return_softmax_lse=return_lse,
        )
        if return_lse:
            ref_out, ref_lse = ref_res
            torch.testing.assert_close(lse.to(REF_DEVICE),
                                       ref_lse,
                                       atol=1e-1,
                                       rtol=1e-1)
        else:
            ref_out = ref_res

        torch.testing.assert_close(out.to(REF_DEVICE),
                                   ref_out,
                                   atol=1.5e-1,
                                   rtol=1.5e-1)
        del raw, key_cache, value_cache
        torch.xpu.empty_cache()


@pytest.mark.parametrize(
    "case",
    [
        # (B, Hq, Hkv, D, Q, kv_lens, prec, with_sink)
        (4, 64, 8, 128, 4, [256, 193, 256, 128], "fp8kv", False),  # sp=1 2D
        # Sinks with more than 8 rows per KV head use the 16-row sink tile
        # (the 32-/64-row tiles are plain-only).
        (4, 64, 8, 128, 4, [256, 193, 256, 128], "fp8kv", True),  # sp=1 sink
        (1, 64, 8, 128, 4, [1024], "fp8kv", True),  # sp>1 sink + FastDivmod
        (4, 16, 8, 128, 4, [256, 193, 256, 128], "fp8kv", True),  # 8-row sink
        (1, 16, 8, 128, 4, [1024], "bf16", True),  # 8-row sp>1 sink
        (1, 20, 2, 128, 4, [1024], "bf16", False),  # spec_hg=10 2-load 2D
        (4, 80, 8, 128, 4, [1024, 513, 768, 257], "fp8", False),  # 16-row 3-ld
        (4, 48, 8, 128, 4, [256, 256, 256, 256], "fp16", False),  # spec_hg=6
        (2, 4, 2, 128, 4, [256, 512], "bf16", False),  # spec_hg=2 fallback
        (4, 16, 1, 128, 4, [512, 257, 1024, 64], "fp8", False),  # Hkv=1 direct
        (2, 16, 2, 256, 4, [512, 1024], "fp8kv", False),  # D=256
        (2, 96, 8, 64, 4, [512, 257], "bf16", False),  # D=64
    ],
    ids=format_tc,
)
@pytest.mark.parametrize("route", ["native", "auto"])
@torch.inference_mode()
def test_spec_decode_native_unpacked_micro_shapes(
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[int, int, int, int, int, list[int], str, bool],
    route: str,
) -> None:
    """Verify native unpacked spec decode (no Python pack/unpack/arange):
    hardware 2D Q/O paths, straddling spec_hg, scalar fallback, sink, strided
    output, XPUGraph replay, and legacy pre-packed op backward compatibility.
    ``route="native"`` forces the native kernel paths; ``"auto"`` lets
    varlen_fwd pack Q where native decode is slower.
    """
    import vllm_xpu_kernels.flash_attn_interface as fa_iface

    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("Native unpacked XE3 paged decode requires XE3.")
    torch.manual_seed(3804)
    if route == "native":
        monkeypatch.setenv("VLLM_XPU_SPEC_DECODE_NATIVE", "1")
    else:
        monkeypatch.delenv("VLLM_XPU_SPEC_DECODE_NATIVE", raising=False)

    def _no_fallback(*args, **kwargs):
        raise AssertionError("Unexpected fallback to reference attention")

    monkeypatch.setattr(fa_iface, "_fallback_varlen_attn", _no_fallback)

    # A failing native launch would otherwise fall through to the expanded
    # spec-decode variant and still match the reference.
    packed_calls = {"n": 0, "err": None}
    orig_packed = fa_iface._spec_decode_packed_varlen_fwd

    def _wrapped_packed(*args, **kwargs):
        try:
            res = orig_packed(*args, **kwargs)
        except RuntimeError as e:
            packed_calls["err"] = e
            raise
        packed_calls["n"] += 1
        return res

    monkeypatch.setattr(fa_iface, "_spec_decode_packed_varlen_fwd",
                        _wrapped_packed)

    batch, num_q_heads, num_kv_heads, head_size, q_len, kv_lens, prec, sink = (
        case)
    block_size = 64
    max_kv_len = max(kv_lens)
    blocks_per_seq = (max_kv_len + block_size - 1) // block_size
    num_blocks = batch * blocks_per_seq + 4
    scale = head_size**-0.5

    base_dtype = torch.float16 if prec == "fp16" else torch.bfloat16
    q_fp = torch.randn(batch * q_len,
                       num_q_heads,
                       head_size,
                       dtype=base_dtype) * 0.5
    kv_fp = torch.randn(num_blocks,
                        block_size,
                        num_kv_heads,
                        2,
                        head_size,
                        dtype=base_dtype) * 0.5
    fp8_dtype = torch.float8_e4m3fn
    q_descale = k_descale = v_descale = None
    scale_shape = (batch, num_kv_heads)
    if prec == "fp8":
        q_descale = (q_fp.abs().max() / 200).float().clamp(min=1e-4)
        q_in = (q_fp.float() / q_descale).to(fp8_dtype)
    else:
        q_in = q_fp
    if prec in ("fp8kv", "fp8"):
        k_descale = (kv_fp[..., 0, :].abs().max() / 200).float().clamp(
            min=1e-4)
        v_descale = (kv_fp[..., 1, :].abs().max() / 200).float().clamp(
            min=1e-4)
        kv_in = torch.empty_like(kv_fp, dtype=fp8_dtype)
        kv_in[..., 0, :] = (kv_fp[..., 0, :].float() / k_descale).to(fp8_dtype)
        kv_in[..., 1, :] = (kv_fp[..., 1, :].float() / v_descale).to(fp8_dtype)
    else:
        kv_in = kv_fp
    k_in, v_in = kv_in[:, :, :, 0, :], kv_in[:, :, :, 1, :]

    cu_q = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)
    block_table = torch.randperm(num_blocks, dtype=torch.int32)[
        :batch * blocks_per_seq].view(batch, blocks_per_seq).contiguous()
    s_aux = (torch.randn(num_q_heads, dtype=base_dtype) *
             0.5 if sink else None)

    out_dtype = torch.bfloat16 if prec == "fp8" else base_dtype
    out = torch.empty(batch * q_len, num_q_heads, head_size, dtype=out_dtype)

    def _run(out_buf):
        packed_calls["n"], packed_calls["err"] = 0, None
        res = flash_attn_varlen_func(
            q_in,
            k_in,
            v_in,
            max_seqlen_q=q_len,
            cu_seqlens_q=cu_q,
            max_seqlen_k=max_kv_len,
            seqused_k=seq_k,
            block_table=block_table,
            softmax_scale=scale,
            causal=True,
            q_descale=(None if q_descale is None else q_descale.expand(
                scale_shape)),
            k_descale=(None if k_descale is None else k_descale.expand(
                scale_shape)),
            v_descale=(None if v_descale is None else v_descale.expand(
                scale_shape)),
            s_aux=s_aux,
            out=out_buf,
        )
        if (packed_calls["n"] == 0
                and "not compiled" in str(packed_calls["err"])):
            pytest.skip("Native spec-decode tuple not compiled in this build")
        assert packed_calls["n"] == 1, "native spec decode did not run"
        return res

    _run(out)
    ref_out = fa_iface.ref_paged_attn(
        query=q_in.to(REF_DEVICE),
        key_cache=k_in.contiguous().to(REF_DEVICE),
        value_cache=v_in.contiguous().to(REF_DEVICE),
        query_lens=[q_len] * batch,
        kv_lens=kv_lens,
        block_tables=block_table.to(REF_DEVICE),
        scale=scale,
        window_size_left=-1,
        window_size_right=-1,
        casual=True,
        is_paged=True,
        sink=None if s_aux is None else s_aux.to(REF_DEVICE),
        q_descale=None if q_descale is None else q_descale.to(REF_DEVICE),
        k_descale=None if k_descale is None else k_descale.to(REF_DEVICE),
        v_descale=None if v_descale is None else v_descale.to(REF_DEVICE),
        is_fp8kv=(prec in ("fp8kv", "fp8")),
        is_fp8_query=(prec == "fp8"),
        dtype=out_dtype,
    )
    tol = 8e-2 if prec == "fp8" else 2e-2
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.to(REF_DEVICE).float(),
                               ref_out.float(),
                               atol=tol,
                               rtol=tol)

    # Strided output (contiguous last dim, non-contiguous token/head strides)
    # and XPUGraph capture/replay on representative case.
    if (batch, num_q_heads, num_kv_heads, head_size, prec, sink) == (
            4, 64, 8, 128, "fp8kv", False):
        wide_out = torch.empty(batch * q_len,
                               num_q_heads + 4,
                               head_size,
                               dtype=out_dtype)
        strided_out = wide_out[:, :num_q_heads, :]
        _run(strided_out)
        torch.testing.assert_close(strided_out.to(REF_DEVICE).float(),
                                   ref_out.float(),
                                   atol=tol,
                                   rtol=tol)

        # XPUGraph capture + replay.
        graph_out = torch.zeros_like(out)
        g = torch.xpu.XPUGraph()
        with torch.xpu.graph(g):
            _run(graph_out)
        graph_out.zero_()
        g.replay()
        torch.testing.assert_close(graph_out.to(REF_DEVICE).float(),
                                   ref_out.float(),
                                   atol=tol,
                                   rtol=tol)

        # Legacy pre-packed direct varlen_fwd(max_seqlen_q=1, spec_q_len=4).
        hg = num_q_heads // num_kv_heads
        q_packed = q_in.view(batch, q_len, num_kv_heads, hg,
                             head_size).permute(0, 2, 1, 3, 4).reshape(
                                 batch, num_q_heads * q_len, head_size)
        out_packed = torch.empty(batch,
                                 num_q_heads * q_len,
                                 head_size,
                                 dtype=out_dtype)
        cu_legacy = torch.arange(batch + 1, dtype=torch.int32)
        torch.ops._vllm_fa2_C.varlen_fwd(
            q_packed,
            k_in,
            v_in,
            out_packed,
            cu_legacy,
            cu_legacy,
            seq_k,
            None,
            block_table,
            None,
            1,
            max_kv_len,
            0.0,
            None,
            k_descale.expand(scale_shape),
            v_descale.expand(scale_shape),
            scale,
            None,
            False,
            False,
            -1,
            -1,
            0.0,
            False,
            None,
            None,
            False,
            None,
            None,
            spec_q_len=q_len,
        )
        legacy_unpacked = out_packed.view(batch, num_kv_heads, q_len, hg,
                                          head_size).permute(
                                              0, 2, 1, 3, 4).reshape(
                                                  batch * q_len, num_q_heads,
                                                  head_size)
        torch.testing.assert_close(legacy_unpacked.to(REF_DEVICE).float(),
                                   ref_out.float(),
                                   atol=tol,
                                   rtol=tol)

    torch.xpu.empty_cache()


@pytest.mark.parametrize("route", ["native", "packed"])
@torch.inference_mode()
def test_spec_decode_straddled_o_stores_stay_in_rows(
        monkeypatch: pytest.MonkeyPatch, route: str) -> None:
    """Output atoms that straddle query positions are written with one 2D
    block store per position; rows outside each store must be clipped. With
    one KV head, any leaked row would land in the spare heads of a wider
    output buffer, which must keep their sentinel."""
    import vllm_xpu_kernels.flash_attn_interface as fa_iface

    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not _is_xe3():
        pytest.skip("Native unpacked XE3 paged decode requires XE3.")
    monkeypatch.setenv("VLLM_XPU_SPEC_DECODE_NATIVE",
                       "1" if route == "native" else "0")

    def _no_fallback(*args, **kwargs):
        raise AssertionError("Unexpected fallback to reference attention")

    monkeypatch.setattr(fa_iface, "_fallback_varlen_attn", _no_fallback)
    torch.manual_seed(3805)

    batch, num_q_heads, num_kv_heads, head_size, q_len = 2, 20, 1, 128, 3
    kv_lens, block_size, spare = [256, 193], 64, 4
    blocks_per_seq = (max(kv_lens) + block_size - 1) // block_size
    num_blocks = batch * blocks_per_seq + 4
    q = torch.randn(batch * q_len, num_q_heads, head_size,
                    dtype=torch.bfloat16) * 0.5
    kv = torch.randn(num_blocks, block_size, num_kv_heads, 2, head_size,
                     dtype=torch.bfloat16) * 0.5
    k, v = kv[:, :, :, 0, :], kv[:, :, :, 1, :]
    cu_q = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32)
    seq_k = torch.tensor(kv_lens, dtype=torch.int32)
    bt = torch.randperm(num_blocks, dtype=torch.int32)[
        :batch * blocks_per_seq].view(batch, blocks_per_seq).contiguous()
    wide = torch.full((batch * q_len, num_q_heads + spare, head_size), 7.5,
                      dtype=torch.bfloat16)
    out = wide[:, :num_q_heads, :]

    flash_attn_varlen_func(q, k, v, max_seqlen_q=q_len, cu_seqlens_q=cu_q,
                           max_seqlen_k=max(kv_lens), seqused_k=seq_k,
                           block_table=bt, softmax_scale=head_size**-0.5,
                           causal=True, out=out)

    assert torch.equal(wide[:, num_q_heads:],
                       torch.full_like(wide[:, num_q_heads:], 7.5))
    ref_out = fa_iface.ref_paged_attn(
        query=q.to(REF_DEVICE),
        key_cache=k.contiguous().to(REF_DEVICE),
        value_cache=v.contiguous().to(REF_DEVICE),
        query_lens=[q_len] * batch,
        kv_lens=kv_lens,
        block_tables=bt.to(REF_DEVICE),
        scale=head_size**-0.5,
        window_size_left=-1,
        window_size_right=-1,
        casual=True,
        is_paged=True,
        dtype=torch.bfloat16,
    )
    torch.testing.assert_close(out.to(REF_DEVICE).float(),
                               ref_out.float(),
                               atol=2e-2,
                               rtol=2e-2)
