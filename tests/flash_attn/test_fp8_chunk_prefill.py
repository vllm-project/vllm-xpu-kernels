# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for XE3 full-FP8 chunk_prefill (fp8 Q/K/V -> fp8 DPAS GEMMs)."""

import contextlib
import math
import os
from typing import Optional

import pytest
import torch

import vllm_xpu_kernels.flash_attn_interface as fa_iface
from tests.flash_attn.test_flash_attn_varlen_func import run_with_xpu_graph
from tests.utils import REF_DEVICE, format_tc
from vllm_xpu_kernels.flash_attn_interface import flash_attn_varlen_func


def _is_xe3p_available() -> bool:
    if not torch.xpu.is_available():
        return False
    if os.environ.get("FORCE_XE3P_KERNEL", "").strip().lower() in (
            "1",
            "true",
            "yes",
    ):
        return True
    try:
        return bool(
            torch.ops._xpu_C.is_cri(0) or torch.ops._xpu_C.is_nvl_p(0))
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _is_xe3p_available(),
    reason="Full-FP8 chunk_prefill requires XE3P (CRI/NVL_P) or "
    "FORCE_XE3P_KERNEL=1.",
)


def _expect_block_size_check(head_size: int, block_size: int):
    """CRI's 512-GRF head-128 tiles read 64 keys per step, so they reject
    paged block sizes that are not a multiple of 64 before launch."""
    if head_size == 128 and block_size % 64 and torch.ops._xpu_C.is_cri(0):
        return pytest.raises(RuntimeError, match="multiple of 64")
    return contextlib.nullcontext()


MINI_PYTEST_PARAMS = {
    "default": {
        "fp8_dtype": [torch.float8_e4m3fn],
        "o_dtype": [torch.bfloat16],
    },
}


def _fp8_chunk_prefill_ref(
    q_fp8: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    block_table: Optional[torch.Tensor],
    q_descale: float,
    k_descale: float,
    v_descale: float,
    scale: float,
    fp8_dtype: torch.dtype,
    is_causal: bool,
    window_left: Optional[int] = None,
    sink: Optional[torch.Tensor] = None,
    return_lse: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Reference attention matching full-FP8 DPAS (fp8 Q/K/V and fp8 P)."""
    q_ref = q_fp8.to(REF_DEVICE).float() * q_descale
    k_ref = k_fp8.to(REF_DEVICE).float() * k_descale
    v_ref = v_fp8.to(REF_DEVICE).float() * v_descale
    bt_cpu = block_table.cpu().tolist() if block_table is not None else None
    sink_ref = sink.to(REF_DEVICE).float() if sink is not None else None

    is_paged = bt_cpu is not None
    if is_paged:
        block_size = k_ref.shape[1]
        num_kv_heads = k_ref.shape[2]
        head_size = k_ref.shape[3]
    else:
        num_kv_heads = k_ref.shape[1]
        head_size = k_ref.shape[2]
    num_q_heads = q_ref.shape[1]
    gqa = num_q_heads // num_kv_heads

    out_chunks = []
    lse_chunks = []
    q_off = 0
    k_off = 0
    for idx, (ql, kl) in enumerate(zip(query_lens, kv_lens)):
        qs = q_ref[q_off:q_off + ql]  # [ql, hq, d]
        q_off += ql
        if is_paged:
            n_blks = (kl + block_size - 1) // block_size
            ks = k_ref[bt_cpu[idx][:n_blks]].reshape(-1, num_kv_heads,
                                                     head_size)[:kl]
            vs = v_ref[bt_cpu[idx][:n_blks]].reshape(-1, num_kv_heads,
                                                     head_size)[:kl]
        else:
            ks = k_ref[k_off:k_off + kl]
            vs = v_ref[k_off:k_off + kl]
            k_off += kl
        if gqa > 1:
            ks = ks.repeat_interleave(gqa, dim=1)
            vs = vs.repeat_interleave(gqa, dim=1)

        scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        row_idx = torch.arange(ql, device=REF_DEVICE).unsqueeze(1)
        col_idx = torch.arange(kl, device=REF_DEVICE).unsqueeze(0)
        offset = kl - ql
        mask = torch.zeros((ql, kl), dtype=torch.bool, device=REF_DEVICE)
        if is_causal:
            mask |= col_idx > row_idx + offset
        if window_left is not None:
            mask |= col_idx < row_idx + offset - window_left
            if not is_causal:
                mask |= col_idx > row_idx + offset + window_left
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))

        if sink_ref is not None:
            sink_col = sink_ref.view(num_q_heads, 1, 1).expand(
                num_q_heads, ql, 1)
            scores_with_sink = torch.cat([scores, sink_col], dim=-1)
            row_max = scores_with_sink.max(dim=-1, keepdim=True).values
            lse = torch.logsumexp(scores_with_sink, dim=-1)
        else:
            row_max = scores.max(dim=-1, keepdim=True).values
            lse = torch.logsumexp(scores, dim=-1)

        p_unnorm = torch.exp(scores - row_max)
        row_sum = p_unnorm.sum(dim=-1, keepdim=True)
        if sink_ref is not None:
            row_sum = row_sum + torch.exp(sink_col - row_max)
        # Round unnormalized softmax weights P through fp8 to match kernel.
        p_fp8 = p_unnorm.to(fp8_dtype).float()
        o = torch.einsum("hqk,khd->qhd", p_fp8, vs) / row_sum.permute(1, 0, 2)
        out_chunks.append(o)
        lse_chunks.append(lse)

    out_ref = torch.cat(out_chunks, dim=0)
    lse_ref = torch.cat(lse_chunks, dim=1) if return_lse else None
    return out_ref, lse_ref


def _run_full_fp8_case(
    monkeypatch: pytest.MonkeyPatch,
    *,
    seq_lens: list[tuple[int, int]],
    num_heads: tuple[int, int],
    head_size: int,
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    is_paged: bool,
    is_causal: bool,
    block_size: int = 64,
    window_left: Optional[int] = None,
    use_sink: bool = False,
    return_softmax_lse: bool = False,
    is_mix_batch: bool = False,
    use_graph: bool = False,
    seed: int = 42,
) -> None:
    def _no_fallback(*args, **kwargs):
        raise AssertionError("unexpected fallback to PyTorch reference")

    monkeypatch.setattr(fa_iface, "_fallback_varlen_attn", _no_fallback)

    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    torch.manual_seed(seed)

    num_q_heads, num_kv_heads = num_heads
    query_lens = [ql for ql, _ in seq_lens]
    kv_lens = [kl for _, kl in seq_lens]
    num_seqs = len(seq_lens)
    total_q = sum(query_lens)
    total_k = sum(kv_lens)
    max_q = max(query_lens)
    max_k = max(kv_lens)
    scale = 1.0 / math.sqrt(head_size)

    q_raw = torch.randn(total_q, num_q_heads, head_size, dtype=torch.float32)
    q_scale_val = float(q_raw.abs().max().item()) / 8.0 + 1e-3
    q_fp8 = (q_raw / q_scale_val).to(fp8_dtype)

    if is_paged:
        max_blocks = (max_k + block_size - 1) // block_size
        num_blocks = num_seqs * max_blocks + 4
        k_raw = torch.randn(num_blocks,
                            block_size,
                            num_kv_heads,
                            head_size,
                            dtype=torch.float32)
        v_raw = torch.randn_like(k_raw)
        perm = torch.randperm(num_blocks, dtype=torch.int32)
        block_table = perm[:num_seqs * max_blocks].reshape(
            num_seqs, max_blocks).contiguous()
    else:
        k_raw = torch.randn(total_k,
                            num_kv_heads,
                            head_size,
                            dtype=torch.float32)
        v_raw = torch.randn_like(k_raw)
        block_table = None

    k_scale_val = float(k_raw.abs().max().item()) / 8.0 + 1e-3
    v_scale_val = float(v_raw.abs().max().item()) / 8.0 + 1e-3
    k_fp8 = (k_raw / k_scale_val).to(fp8_dtype)
    v_fp8 = (v_raw / v_scale_val).to(fp8_dtype)

    scale_shape = (num_seqs, num_kv_heads)
    q_descale = torch.tensor(q_scale_val,
                             dtype=torch.float32).expand(scale_shape)
    k_descale = torch.tensor(k_scale_val,
                             dtype=torch.float32).expand(scale_shape)
    v_descale = torch.tensor(v_scale_val,
                             dtype=torch.float32).expand(scale_shape)

    cu_q = torch.tensor([0] + query_lens,
                        dtype=torch.int32).cumsum(dim=0, dtype=torch.int32)
    cu_k = (None if is_paged else torch.tensor(
        [0] + kv_lens, dtype=torch.int32).cumsum(dim=0, dtype=torch.int32))
    seqused_k = (torch.tensor(kv_lens, dtype=torch.int32)
                 if is_paged else None)

    window_size = (-1, -1)
    if window_left is not None:
        window_size = (window_left, 0 if is_causal else window_left)

    sink = None
    if use_sink:
        sink = (torch.randn(num_q_heads) * 0.5).to(fp8_dtype)

    out_buf = torch.empty((total_q, num_q_heads, head_size), dtype=o_dtype)

    def _call(q_in):
        return flash_attn_varlen_func(
            q_in,
            k_fp8,
            v_fp8,
            max_q,
            cu_q,
            max_k,
            cu_seqlens_k=cu_k,
            seqused_k=seqused_k,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            softmax_scale=scale,
            causal=is_causal,
            block_table=block_table,
            window_size=window_size,
            s_aux=sink,
            out=out_buf,
            return_softmax_lse=return_softmax_lse,
            is_mix_batch=is_mix_batch,
        )

    res = run_with_xpu_graph(_call, [q_fp8]) if use_graph else _call(q_fp8)
    if return_softmax_lse:
        out, lse = res
    else:
        out, lse = res, None

    assert out.dtype == o_dtype
    assert not torch.isnan(out).any(), "output contains NaN"
    assert not torch.isinf(out).any(), "output contains Inf"

    ref_out, ref_lse = _fp8_chunk_prefill_ref(
        q_fp8=q_fp8,
        k_fp8=k_fp8,
        v_fp8=v_fp8,
        query_lens=query_lens,
        kv_lens=kv_lens,
        block_table=block_table,
        q_descale=q_scale_val,
        k_descale=k_scale_val,
        v_descale=v_scale_val,
        scale=scale,
        fp8_dtype=fp8_dtype,
        is_causal=is_causal,
        window_left=window_left,
        sink=sink,
        return_lse=return_softmax_lse,
    )

    tol = 2.0e-1 if fp8_dtype == torch.float8_e5m2 else 1.2e-1
    torch.testing.assert_close(out.to(REF_DEVICE).float(),
                               ref_out.float(),
                               atol=tol,
                               rtol=tol)
    if return_softmax_lse:
        assert lse is not None
        assert not torch.isnan(lse).any()
        torch.testing.assert_close(lse.to(REF_DEVICE).float(),
                                   ref_lse.float(),
                                   atol=5e-2,
                                   rtol=2e-2)
    torch.xpu.empty_cache()


@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@pytest.mark.parametrize("o_dtype", [torch.bfloat16, torch.float16],
                         ids=format_tc)
@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("is_paged", [True, False])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize(
    "window_left,use_sink",
    [(None, False), (32, False), (None, True)],
    ids=["plain", "local", "sink"],
)
@torch.inference_mode()
def test_chunk_prefill_full_fp8(
    monkeypatch: pytest.MonkeyPatch,
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    head_size: int,
    is_paged: bool,
    is_causal: bool,
    window_left: Optional[int],
    use_sink: bool,
) -> None:
    if use_sink and (head_size == 256 or not is_paged):
        pytest.skip("sink tuple not included in default chunk_prefill config")
    if window_left is not None and not is_paged and head_size == 128:
        pytest.skip("non-paged local head128 not in default config")
    _run_full_fp8_case(
        monkeypatch,
        seq_lens=[(64, 192), (37, 133)],
        num_heads=(16, 2),
        head_size=head_size,
        fp8_dtype=fp8_dtype,
        o_dtype=o_dtype,
        is_paged=is_paged,
        is_causal=is_causal,
        window_left=window_left,
        use_sink=use_sink,
    )


@pytest.mark.parametrize(
    "num_heads,seq_lens,block_size,is_mix_batch,use_graph",
    [
        # Qwen3-30B-A3B head config (32 Q / 4 KV, D=128)
        pytest.param((32, 4), [(128, 256), (65, 193)],
                     64,
                     False,
                     False,
                     id="qwen3-30b-prefill"),
        pytest.param((32, 4), [(128, 256), (1, 300), (33, 129)],
                     64,
                     True,
                     False,
                     id="qwen3-30b-mix"),
        pytest.param((32, 4), [(64, 192)],
                     64,
                     False,
                     True,
                     id="qwen3-30b-graph"),
        # Qwen3-32B head config (64 Q / 8 KV, D=128)
        pytest.param((64, 8), [(256, 512), (45, 317)],
                     64,
                     False,
                     False,
                     id="qwen3-32b-prefill"),
        pytest.param((64, 8), [(192, 384), (1, 512)],
                     64,
                     True,
                     False,
                     id="qwen3-32b-mix"),
        # block_size=32 and non-power-of-two block_size=320
        pytest.param((16, 2), [(96, 224), (35, 163)],
                     32,
                     False,
                     False,
                     id="h128-bs32"),
        pytest.param((16, 2), [(300, 700), (130, 500)],
                     320,
                     False,
                     False,
                     id="h128-bs320"),
    ],
)
@torch.inference_mode()
def test_chunk_prefill_full_fp8_qwen3_shapes(
    monkeypatch: pytest.MonkeyPatch,
    num_heads: tuple[int, int],
    seq_lens: list[tuple[int, int]],
    block_size: int,
    is_mix_batch: bool,
    use_graph: bool,
) -> None:
    """Covers Qwen3-30B-A3B / Qwen3-32B MXFP8-FP8ATTN prefill & mix batches."""
    with _expect_block_size_check(128, block_size):
        _run_full_fp8_case(
            monkeypatch,
            seq_lens=seq_lens,
            num_heads=num_heads,
            head_size=128,
            fp8_dtype=torch.float8_e4m3fn,
            o_dtype=torch.bfloat16,
            is_paged=True,
            is_causal=True,
            block_size=block_size,
            is_mix_batch=is_mix_batch,
            use_graph=use_graph,
        )


@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize("is_paged", [True, False])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=format_tc)
@torch.inference_mode()
def test_chunk_prefill_full_fp8_softmax_lse(
    monkeypatch: pytest.MonkeyPatch,
    head_size: int,
    is_paged: bool,
    is_causal: bool,
    fp8_dtype: torch.dtype,
) -> None:
    _run_full_fp8_case(
        monkeypatch,
        seq_lens=[(48, 128), (19, 97)],
        num_heads=(8, 2),
        head_size=head_size,
        fp8_dtype=fp8_dtype,
        o_dtype=torch.bfloat16,
        is_paged=is_paged,
        is_causal=is_causal,
        return_softmax_lse=True,
    )


@pytest.mark.parametrize("head_size", [128, 256])
@pytest.mark.parametrize(
    "seq_lens,block_size",
    [
        ([(300, 600), (17, 17)], 64),
        ([(512, 1024)], 32),
    ],
)
@torch.inference_mode()
def test_chunk_prefill_full_fp8_large_q_tiles(
    monkeypatch: pytest.MonkeyPatch,
    head_size: int,
    seq_lens: list[tuple[int, int]],
    block_size: int,
) -> None:
    """Exercises both main and small-Q / low-wave tile dispatch paths."""
    with _expect_block_size_check(head_size, block_size):
        _run_full_fp8_case(
            monkeypatch,
            seq_lens=seq_lens,
            num_heads=(16, 2),
            head_size=head_size,
            fp8_dtype=torch.float8_e4m3fn,
            o_dtype=torch.bfloat16,
            is_paged=True,
            is_causal=True,
            block_size=block_size,
        )


@torch.inference_mode()
def test_chunk_prefill_full_fp8_validation() -> None:
    """Unsupported head dim, dtype mismatch, and block_size=16 fail cleanly."""
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")

    def _call(head_size: int, q_dt: torch.dtype, kv_dt: torch.dtype,
              block_size: int):
        q = torch.randn(32, 8, head_size, dtype=torch.bfloat16).to(q_dt)
        k = torch.randn(4, block_size, 2, head_size,
                        dtype=torch.bfloat16).to(kv_dt)
        v = k.clone()
        cu_q = torch.tensor([0, 32], dtype=torch.int32)
        seq_k = torch.tensor([block_size * 2], dtype=torch.int32)
        bt = torch.tensor([[0, 1]], dtype=torch.int32)
        s = torch.tensor(1.0, dtype=torch.float32).expand(1, 2)
        out = torch.empty((32, 8, head_size), dtype=torch.bfloat16)
        flash_attn_varlen_func(
            q,
            k,
            v,
            32,
            cu_q,
            block_size * 2,
            seqused_k=seq_k,
            q_descale=s,
            k_descale=s,
            v_descale=s,
            softmax_scale=head_size**-0.5,
            causal=True,
            block_table=bt,
            out=out,
        )

    with pytest.raises(RuntimeError, match="head dimension 128 or 256"):
        _call(64, torch.float8_e4m3fn, torch.float8_e4m3fn, 64)
    with pytest.raises(RuntimeError, match="same fp8 type"):
        _call(128, torch.float8_e4m3fn, torch.float8_e5m2, 64)
    with pytest.raises(RuntimeError, match="block_size >= 32"):
        _call(128, torch.float8_e4m3fn, torch.float8_e4m3fn, 16)
    torch.xpu.empty_cache()
