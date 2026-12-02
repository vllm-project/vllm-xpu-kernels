# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math

import pytest
import torch
import torch.nn.functional as F

import vllm_xpu_kernels._xpu_C  # noqa: F401

XPU_DEVICES = [
    f"xpu:{i}" for i in range(1 if torch.xpu.device_count() == 1 else 2)
]

STATE_WEIGHT_DTYPES = [
    (torch.float32, torch.float32),
    (torch.float32, torch.bfloat16),
    (torch.float32, torch.float16),
    (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float16),
]

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "k": [4],
        "b,c": [(1, 131)],
        "state_ch_last": [True],
    },
}


def _ref_conv1d_step(
    x,
    state,
    w,
    cache_indices,
    state_ch_last,
    add_residual,
    out_scale,
    init_out,
):
    b, c = x.shape
    w2 = w.squeeze(1) if w.ndim == 3 else w
    out = init_out.clone()
    new_state = state.clone()
    num_slots = state.shape[0]
    slots = (
        cache_indices.tolist() if cache_indices is not None else list(range(b))
    )
    for i, slot in enumerate(slots):
        if slot < 0 or slot >= num_slots:
            continue
        prev = (
            state[slot].float().transpose(0, 1)
            if state_ch_last
            else state[slot].float()
        )
        xi = x[i].float().unsqueeze(-1)
        ctx = torch.cat([prev, xi], dim=-1)
        y = (ctx * w2.float()).sum(dim=-1)
        if add_residual:
            y = y + x[i].float()
        out[i] = (y * out_scale).to(x.dtype)
        shifted = ctx[:, 1:].to(state.dtype)
        new_state[slot] = shifted.transpose(0, 1) if state_ch_last else shifted
    return out, new_state


def _tol_for_dtype(dtype):
    if dtype == torch.float32:
        return dict(rtol=1e-5, atol=1e-5)
    if dtype == torch.float16:
        return dict(rtol=2e-3, atol=2e-3)
    return dict(rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("x_dtype",
                         [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("state_dtype,weight_dtype", STATE_WEIGHT_DTYPES)
@pytest.mark.parametrize("k", [2, 4, 8])
@pytest.mark.parametrize("b,c", [(1, 131), (8, 2304)])
@pytest.mark.parametrize("state_ch_last", [True, False])
@pytest.mark.parametrize("idx_dtype", [None, torch.int32, torch.int64])
@pytest.mark.parametrize("device", XPU_DEVICES)
def test_short_conv1d_decode_parity(
    x_dtype,
    state_dtype,
    weight_dtype,
    k,
    b,
    c,
    state_ch_last,
    idx_dtype,
    device,
):
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    torch.manual_seed(7)
    num_slots = b + 4
    x = torch.randn((b, c), dtype=x_dtype, device=device)
    st_shape = (num_slots, k - 1, c) if state_ch_last else (num_slots, c,
                                                            k - 1)
    state = torch.randn(st_shape, dtype=state_dtype, device=device)
    w = torch.randn((c, 1, k), dtype=weight_dtype, device=device)
    if idx_dtype is not None:
        # Row 0 is always valid (even for b=1); include -1 and out-of-range
        idx_vals = []
        for i in range(b):
            if i % 4 == 2:
                idx_vals.append(-1)
            elif i % 4 == 3:
                idx_vals.append(num_slots + 2)
            else:
                idx_vals.append(num_slots - 1 - i)
        cache_indices = torch.tensor(idx_vals, dtype=idx_dtype, device=device)
    else:
        cache_indices = None

    scale = 1.0 / math.sqrt(k + 1)
    init_out = torch.full_like(x, 7.25)
    out = init_out.clone()
    state_copy = state.clone()

    torch.ops._xpu_C.short_conv1d_decode(
        out,
        x,
        state_copy,
        w,
        cache_indices,
        state_ch_last,
        True,
        scale,
    )
    ref_out, ref_state = _ref_conv1d_step(
        x,
        state,
        w,
        cache_indices,
        state_ch_last,
        True,
        scale,
        init_out,
    )

    torch.testing.assert_close(out, ref_out, **_tol_for_dtype(x_dtype))
    assert torch.equal(state_copy, ref_state)


@pytest.mark.parametrize("k", [2, 4, 8])
@pytest.mark.parametrize("state_ch_last", [True, False])
@pytest.mark.parametrize("add_residual", [True, False])
def test_short_conv1d_decode_multistep_vs_f_conv1d(
    k,
    state_ch_last,
    add_residual,
):
    """Independent multi-step verification against F.conv1d."""
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    device = "xpu:0"
    torch.manual_seed(19)
    b, c, steps = 3, 64, 10
    xs = torch.randn((steps, b, c), dtype=torch.float32, device=device)
    w = torch.randn((c, 1, k), dtype=torch.float32, device=device)
    st_shape = (b, k - 1, c) if state_ch_last else (b, c, k - 1)
    state = torch.zeros(st_shape, dtype=torch.float32, device=device)
    scale = 0.5

    outs = []
    for t in range(steps):
        o = torch.empty((b, c), dtype=torch.float32, device=device)
        torch.ops._xpu_C.short_conv1d_decode(
            o,
            xs[t],
            state,
            w,
            None,
            state_ch_last,
            add_residual,
            scale,
        )
        outs.append(o)
    got = torch.stack(outs, dim=0)  # [steps, b, c]

    # Reference via F.conv1d over full causal sequence [b, c, k - 1 + steps]
    seq = xs.permute(1, 2, 0).contiguous()  # [b, c, steps]
    padded = F.pad(seq, (k - 1, 0))
    ref_conv = F.conv1d(padded, w, groups=c)
    if add_residual:
        ref_conv = ref_conv + seq
    ref = (ref_conv * scale).permute(2, 0, 1).contiguous()
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)

    # Verify in-place aliasing (out is x)
    x_in = xs[0].clone()
    st_a = torch.zeros(st_shape, dtype=torch.float32, device=device)
    st_b = torch.zeros(st_shape, dtype=torch.float32, device=device)
    out_sep = torch.empty_like(x_in)
    torch.ops._xpu_C.short_conv1d_decode(
        out_sep, x_in, st_a, w, None, state_ch_last, add_residual, scale
    )
    torch.ops._xpu_C.short_conv1d_decode(
        x_in, x_in, st_b, w, None, state_ch_last, add_residual, scale
    )
    assert torch.equal(x_in, out_sep)
    assert torch.equal(st_a, st_b)


def test_short_conv1d_decode_validation():
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    device = "xpu:0"
    b, c, k = 4, 32, 4
    x = torch.randn((b, c), dtype=torch.bfloat16, device=device)
    out = torch.empty_like(x)
    st = torch.randn((b, k - 1, c), dtype=torch.float32, device=device)
    w = torch.randn((c, 1, k), dtype=torch.float32, device=device)

    # K out of range
    with pytest.raises(RuntimeError, match="K must be in"):
        torch.ops._xpu_C.short_conv1d_decode(
            out,
            x,
            torch.empty((b, 0, c), dtype=torch.float32, device=device),
            torch.randn((c, 1, 1), dtype=torch.float32, device=device),
            None,
            True,
            True,
            1.0,
        )
    with pytest.raises(RuntimeError, match="K must be in"):
        torch.ops._xpu_C.short_conv1d_decode(
            out,
            x,
            torch.empty((b, 8, c), dtype=torch.float32, device=device),
            torch.randn((c, 1, 9), dtype=torch.float32, device=device),
            None,
            True,
            True,
            1.0,
        )
    # Unsupported (state, weight) pair even when B=0
    with pytest.raises(RuntimeError, match="unsupported"):
        torch.ops._xpu_C.short_conv1d_decode(
            torch.empty((0, c), dtype=torch.bfloat16, device=device),
            torch.empty((0, c), dtype=torch.bfloat16, device=device),
            torch.empty((0, k - 1, c), dtype=torch.bfloat16, device=device),
            w,
            None,
            True,
            True,
            1.0,
        )
    # Non-finite out_scale
    with pytest.raises(RuntimeError, match="out_scale"):
        torch.ops._xpu_C.short_conv1d_decode(
            out, x, st, w, None, True, True, float("inf")
        )
    # CPU tensor
    with pytest.raises(RuntimeError, match="must be on XPU"):
        torch.ops._xpu_C.short_conv1d_decode(
            out, x.cpu(), st, w, None, True, True, 1.0
        )
    # Partial overlap between out and x
    buf = torch.randn((b + 1, c), dtype=torch.bfloat16, device=device)
    with pytest.raises(RuntimeError, match="unsupported operation"):
        torch.ops._xpu_C.short_conv1d_decode(
            buf[1:], buf[:-1], st, w, None, True, True, 1.0
        )


def test_short_conv1d_decode_xpu_graph_replay():
    if not torch.xpu.is_available() or not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("XPU Graph required")
    device = "xpu:0"
    torch.manual_seed(11)
    b, c, k, slots = 8, 2304, 4, 16
    x = torch.randn((b, c), dtype=torch.bfloat16, device=device)
    st_g = torch.randn((slots, k - 1, c), dtype=torch.float32, device=device)
    st_e = st_g.clone()
    w = torch.randn((c, 1, k), dtype=torch.float32, device=device)
    idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7],
                       dtype=torch.int32,
                       device=device)
    out_g = torch.empty_like(x)
    out_e = torch.empty_like(x)
    scale = 1.0 / math.sqrt(k + 1)

    torch.ops._xpu_C.short_conv1d_decode(
        out_g, x, st_g, w, idx, True, True, scale
    )
    torch.ops._xpu_C.short_conv1d_decode(
        out_e, x, st_e, w, idx, True, True, scale
    )
    torch.xpu.synchronize()

    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        torch.ops._xpu_C.short_conv1d_decode(
            out_g, x, st_g, w, idx, True, True, scale
        )

    # Mutate both x and cache_indices between capture and replay
    x.copy_(torch.randn((b, c), dtype=torch.bfloat16, device=device))
    idx.copy_(
        torch.tensor([15, 14, -1, 12, 11, 10, 9, 8],
                     dtype=torch.int32,
                     device=device))
    st_e.copy_(st_g)
    out_e.copy_(out_g)
    g.replay()
    torch.xpu.synchronize()
    torch.ops._xpu_C.short_conv1d_decode(
        out_e, x, st_e, w, idx, True, True, scale
    )
    torch.xpu.synchronize()

    assert torch.equal(out_g, out_e)
    assert torch.equal(st_g, st_e)
