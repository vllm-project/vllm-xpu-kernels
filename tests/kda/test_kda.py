# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi Delta Attention ops against a PyTorch reference.

``kda_prefill`` and ``kda_recurrent`` mirror vLLM's Triton
``chunk_kda_with_fused_gate`` and ``fused_recurrent_kda``; the reference below
re-implements those functions' semantics token by token in fp32.
"""

import math

import pytest
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from tests.utils import run_with_xpu_graph

DEVICE = "xpu"
CHUNK = 64


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------


def _ref_gate(raw_g, A_log, dt_bias, lower_bound):
    """Log-domain decay for ``[tokens, heads, dim]`` raw gates."""
    H, D = raw_g.shape[-2:]
    x = raw_g.float()
    if dt_bias is not None:
        x = x + dt_bias.float().view(H, D)
    a = A_log.float().exp().view(H, 1)
    if lower_bound is None:
        return -a * torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
    return lower_bound * torch.sigmoid(a * x)


def _ref_step(state, q, k, v, g, beta, scale, use_qk_l2norm):
    """One token for all heads; ``state`` is ``[heads, V, K]`` fp32."""
    q, k, v = q.float(), k.float(), v.float()
    if use_qk_l2norm:
        q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    q = q * scale
    state = state * g.exp().unsqueeze(1)
    v = (v - (state * k.unsqueeze(1)).sum(-1)) * beta.unsqueeze(-1)
    state = state + v.unsqueeze(-1) * k.unsqueeze(1)
    return state, (state * q.unsqueeze(1)).sum(-1)


def ref_prefill(q, k, v, raw_g, raw_beta, A_log, dt_bias, scale, lower_bound,
                use_qk_l2norm, cu_seqlens, initial_state, checkpoint_offsets):
    """``chunk_kda_with_fused_gate``: returns out, final states, checkpoints."""
    _, T, H, D = q.shape
    out = torch.zeros(T, H, D, device=q.device)
    g = _ref_gate(raw_g[0], A_log, dt_bias, lower_bound)
    beta = raw_beta[0].float().sigmoid()
    finals, checkpoints = [], {}
    cu = cu_seqlens.tolist()
    for n in range(len(cu) - 1):
        state = (initial_state[n].float().clone()
                 if initial_state is not None else torch.zeros(
                     H, D, D, device=q.device))
        start, end = cu[n], cu[n + 1]
        offset = (int(checkpoint_offsets[n])
                  if checkpoint_offsets is not None else 0)
        for t in range(start, end):
            state, out[t] = _ref_step(state, q[0, t], k[0, t], v[0, t], g[t],
                                      beta[t], scale, use_qk_l2norm)
            # Triton stores only chunk-aligned offsets strictly inside the
            # sequence.
            if (t - start + 1 == offset and offset % CHUNK == 0
                    and offset < end - start):
                checkpoints[n] = state.clone()
        finals.append(state)
    return out, torch.stack(finals), checkpoints


def ref_recurrent(out, q, k, v, raw_g, raw_beta, A_log, dt_bias, scale,
                  lower_bound, use_qk_l2norm, state, cu_seqlens, indices,
                  num_accepted_tokens):
    """``fused_recurrent_kda``, updating ``out`` and the ``state`` pool."""
    g = _ref_gate(raw_g[0], A_log, dt_bias, lower_bound)
    beta = raw_beta[0].float().sigmoid()
    cu = cu_seqlens.tolist()
    spec = indices.dim() == 2
    for n in range(len(cu) - 1):
        start, end = cu[n], cu[n + 1]
        if end <= start:
            continue
        column = 0
        if num_accepted_tokens is not None:
            accepted = int(num_accepted_tokens[n])
            # Negative counts are padding; 0 resumes from column 0.
            column = max(accepted - 1, 0) if accepted >= 0 else None
        slot = (0 if column is None else
                int(indices[n, column] if spec else indices[n]))
        if slot <= 0:
            out[0, start] = 0
            continue
        s = state[slot].float()
        for t in range(start, end):
            s, o = _ref_step(s, q[0, t], k[0, t], v[0, t], g[t], beta[t],
                             scale, use_qk_l2norm)
            out[0, t] = o.to(out.dtype)
            if spec:
                target = int(indices[n, t - start])
                if target > 0:
                    state[target] = s.to(state.dtype)
        if not spec:
            state[slot] = s.to(state.dtype)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _make(num_tokens, H, D, dtype, *, layout="dense", beta_dtype=None,
          gate_shift=0.0, seed=0):
    """q/k/v/raw_g/raw_beta/A_log/dt_bias for ``num_tokens`` tokens.

    ``layout="packed"`` slices q/k/v out of one wider projection row, like
    vLLM's ``mixed_qkv``; ``"odd"`` also gives that row an odd pitch, which
    rules out vector messages. ``raw_beta`` is always a token-strided view.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(DEVICE)

    hidden = H * D
    if layout == "dense":
        q, k, v = (rand(1, num_tokens, H, D, scale=0.5).to(dtype)
                   for _ in range(3))
    else:
        pitch = 3 * hidden + (3 if layout == "odd" else 24)
        packed = rand(num_tokens, pitch, scale=0.5).to(dtype)
        q, k, v = (packed[:, i * hidden:(i + 1) * hidden].view(
            1, num_tokens, H, D) for i in range(3))
    raw_g = (rand(1, num_tokens, H, D, scale=0.5) + gate_shift).to(dtype)
    beta_rows = rand(num_tokens, H + 5).to(beta_dtype or dtype)
    raw_beta = beta_rows[:, 2:2 + H].unsqueeze(0)
    A_log = rand(H, scale=0.1)
    dt_bias = rand(hidden, scale=0.1)
    return q, k, v, raw_g, raw_beta, A_log, dt_bias


def _cu(lens):
    return torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()],
                        dtype=torch.int32,
                        device=DEVICE)


def _tol(dtype):
    return {
        torch.bfloat16: 6e-2,
        torch.float16: 2e-2,
        torch.float32: 2e-3
    }[dtype]


# ---------------------------------------------------------------------------
# kda_prefill
# ---------------------------------------------------------------------------

# name: (sequence lengths, checkpoint offsets). Offsets cover 0 ("none"), an
# unaligned value, an offset equal to the sequence length (not stored) and
# aligned ones strictly inside a sequence. Long bf16 batches with head_dim 64
# take the 16-token FlashKDA pipeline on BMG, the rest the token-serial
# kernel.
PREFILL_CASES = {
    "short": ((5, 0, 37, 1), (0, 0, 0, 0)),
    "long": ((256, 1, 0, 320, 128), (128, 0, 0, 192, 128)),
    "long_unaligned": ((192, 160), (100, 64)),
}


@pytest.mark.parametrize("case", list(PREFILL_CASES))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("head_dim", [32, 64])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_kda_prefill(case, dtype, head_dim, lower_bound, state_dtype):
    lens, offsets = PREFILL_CASES[case]
    H, D = 4, head_dim
    T, N = sum(lens), len(lens)
    # A retention-regime logit, as trained sigmoid-gate models have;
    # test_kda_flash.py covers saturated gates.
    shift = -2.5 if lower_bound is not None else 0.0
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(
        T, H, D, dtype, layout="packed", beta_dtype=torch.bfloat16,
        gate_shift=shift, seed=len(case))
    cu = _cu(lens)
    initial = (torch.randn(N, H, D, D, device=DEVICE) * 0.1).to(state_dtype)
    final = torch.full((N, H, D, D), 7.0, dtype=state_dtype, device=DEVICE)
    checkpoint_offsets = torch.tensor(offsets, dtype=torch.int32,
                                      device=DEVICE)
    checkpoint_state = torch.full((N, H, D, D), 7.0, dtype=state_dtype,
                                  device=DEVICE)
    out = torch.empty(1, T, H, D, dtype=dtype, device=DEVICE)
    scale = D**-0.5

    torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                                 scale, lower_bound, True, cu, initial, final,
                                 checkpoint_state, checkpoint_offsets)

    ref_out, ref_final, ref_ckpt = ref_prefill(q, k, v, raw_g, raw_beta, A_log,
                                               dt_bias, scale, lower_bound,
                                               True, cu, initial,
                                               checkpoint_offsets)
    tol = max(_tol(dtype), _tol(state_dtype))
    torch.testing.assert_close(out[0].float(), ref_out, atol=tol, rtol=tol)
    torch.testing.assert_close(final.float(), ref_final, atol=tol, rtol=tol)
    for n in range(N):
        if n in ref_ckpt:
            torch.testing.assert_close(checkpoint_state[n].float(),
                                       ref_ckpt[n],
                                       atol=tol,
                                       rtol=tol)
        else:
            assert (checkpoint_state[n] == 7.0).all(), n


@pytest.mark.parametrize("lower_bound", [None, -5.0])
@torch.inference_mode()
def test_kda_prefill_head_dim_256(lower_bound):
    """head_dim 256 (the token-serial kernel's large-register-file
    instantiation) with varlen sequences, initial and final states and a
    checkpoint."""
    lens, offsets = (130, 200), (64, 0)
    H, D, dtype = 2, 256, torch.bfloat16
    T, N = sum(lens), len(lens)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(
        T, H, D, dtype, layout="packed",
        gate_shift=-2.5 if lower_bound is not None else 0.0, seed=256)
    cu = _cu(lens)
    initial = torch.randn(N, H, D, D, device=DEVICE) * 0.1
    final = torch.full((N, H, D, D), 7.0, device=DEVICE)
    checkpoint_offsets = torch.tensor(offsets, dtype=torch.int32,
                                      device=DEVICE)
    checkpoint_state = torch.full((N, H, D, D), 7.0, device=DEVICE)
    out = torch.empty(1, T, H, D, dtype=dtype, device=DEVICE)
    torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                                 D**-0.5, lower_bound, True, cu, initial,
                                 final, checkpoint_state, checkpoint_offsets)
    ref_out, ref_final, ref_ckpt = ref_prefill(q, k, v, raw_g, raw_beta, A_log,
                                               dt_bias, D**-0.5, lower_bound,
                                               True, cu, initial,
                                               checkpoint_offsets)
    torch.testing.assert_close(out[0].float(), ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(final, ref_final, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(checkpoint_state[0], ref_ckpt[0], atol=6e-2,
                               rtol=6e-2)
    assert (checkpoint_state[1] == 7.0).all()


@pytest.mark.parametrize("case", ["short", "long"])
@torch.inference_mode()
def test_kda_prefill_optional_arguments(case):
    """No initial or final state, no dt_bias, no L2 norm and a custom scale,
    with q/k/v and out all strided."""
    lens = PREFILL_CASES[case][0]
    H, D, dtype = 2, 128, torch.bfloat16
    T = sum(lens)
    q, k, v, raw_g, raw_beta, A_log, _ = _make(T, H, D, dtype,
                                               layout="packed",
                                               beta_dtype=torch.float32)
    q, k = q * 0.2, k * 0.2
    cu = _cu(lens)
    out_rows = torch.full((T, H * D + 16), 5.0, dtype=dtype, device=DEVICE)
    out = out_rows[:, :H * D].view(1, T, H, D)
    torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta, A_log, None,
                                 0.3, None, False, cu, None, None)
    ref_out, _, _ = ref_prefill(q, k, v, raw_g, raw_beta, A_log, None, 0.3,
                                None, False, cu, None, None)
    torch.testing.assert_close(out[0].float(), ref_out, atol=6e-2, rtol=6e-2)
    assert (out_rows[:, H * D:] == 5.0).all()


@torch.inference_mode()
def test_kda_prefill_final_state_of_empty_sequences():
    """An empty sequence reports its initial (or zero) state as final."""
    H, D = 2, 32
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(3, H, D, torch.float16)
    cu = _cu((0, 3, 0))
    out = torch.empty_like(q)
    initial = torch.randn(3, H, D, D, device=DEVICE)
    for init in (initial, None):
        final = torch.full_like(initial, 7.0)
        torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta, A_log,
                                     dt_bias, D**-0.5, None, True, cu, init,
                                     final)
        for n in (0, 2):
            expected = initial[n] if init is not None else torch.zeros_like(
                initial[n])
            torch.testing.assert_close(final[n], expected)


@torch.inference_mode()
def test_kda_prefill_saturated_gate_runs_in_a_graph():
    """A sequence whose softplus gate saturates (FlashKDA's exact intra-tile
    kernel on BMG) next to a mild one. A host synchronization could not be
    captured, and the replay has to match the reference."""
    H, D, dtype = 2, 64, torch.bfloat16
    lens = (192, 160)
    T = sum(lens)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D, dtype,
                                                     gate_shift=-1.0)
    # Saturate the gate of the second sequence only.
    raw_g[:, lens[0]:] += 7.0
    cu = _cu(lens)
    initial = torch.randn(2, H, D, D, device=DEVICE) * 0.1

    def run(q, k, v, raw_g, raw_beta, cu, initial):
        out = torch.empty(1, T, H, D, dtype=dtype, device=DEVICE)
        final = torch.empty(2, H, D, D, device=DEVICE)
        torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta, A_log,
                                     dt_bias, D**-0.5, None, True, cu, initial,
                                     final)
        return out, final

    out, final = run_with_xpu_graph(run,
                                    [q, k, v, raw_g, raw_beta, cu, initial])
    ref_out, ref_final, _ = ref_prefill(q, k, v, raw_g, raw_beta, A_log,
                                        dt_bias, D**-0.5, None, True, cu,
                                        initial, None)
    torch.testing.assert_close(out[0].float(), ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(final, ref_final, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("with_initial", [True, False])
@torch.inference_mode()
def test_kda_prefill_mixed_saturation_in_place(with_initial):
    """Only the middle sequence saturates its gate, with ``final_state``
    updated in place (the same tensor as ``initial_state``) and checkpoints
    in every sequence: every sequence has to start from its own initial state
    and be advanced exactly once."""
    H, D, dtype = 2, 64, torch.bfloat16
    lens = (256, 192, 130)
    T, N = sum(lens), len(lens)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D, dtype,
                                                     layout="packed",
                                                     gate_shift=-1.0,
                                                     seed=11)
    raw_g[:, lens[0]:lens[0] + lens[1]] += 7.0
    cu = _cu(lens)
    offsets = torch.tensor([128, 64, 64], dtype=torch.int32, device=DEVICE)
    initial = torch.randn(N, H, D, D, device=DEVICE) * 0.1
    state = initial.clone() if with_initial else torch.full_like(initial, 7.0)
    ckpt = torch.full_like(initial, 7.0)
    out = torch.empty(1, T, H, D, dtype=dtype, device=DEVICE)
    torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                                 D**-0.5, None, True, cu,
                                 state if with_initial else None, state, ckpt,
                                 offsets)
    ref_out, ref_final, ref_ckpt = ref_prefill(
        q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5, None, True, cu,
        initial if with_initial else None, offsets)
    torch.testing.assert_close(out[0].float(), ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(state, ref_final, atol=6e-2, rtol=6e-2)
    for n in range(N):
        torch.testing.assert_close(ckpt[n], ref_ckpt[n], atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("with_initial", [True, False])
@torch.inference_mode()
def test_kda_prefill_unaligned_final_state(with_initial):
    """A dense fp32 `final_state` whose base is not 64-byte aligned cannot be
    the prefill's working buffer; the result has to match the
    reference and an aligned `final_state` exactly."""
    H, D, dtype = 2, 64, torch.bfloat16
    lens = (256, 192)
    T, N = sum(lens), len(lens)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D, dtype,
                                                     layout="packed",
                                                     gate_shift=-2.5,
                                                     seed=5)
    cu = _cu(lens)
    initial = torch.randn(N, H, D, D, device=DEVICE) * 0.1 \
        if with_initial else None
    buf = torch.full((N * H * D * D + 1, ), 7.0, device=DEVICE)
    final = buf[1:].view(N, H, D, D)
    assert final.is_contiguous() and final.data_ptr() % 64 != 0
    aligned = torch.full((N, H, D, D), 7.0, device=DEVICE)
    out = torch.empty(1, T, H, D, dtype=dtype, device=DEVICE)
    aligned_out = torch.empty_like(out)
    for o, f in ((out, final), (aligned_out, aligned)):
        torch.ops._xpu_C.kda_prefill(o, q, k, v, raw_g, raw_beta, A_log,
                                     dt_bias, D**-0.5, -0.9, True, cu,
                                     initial, f)
    ref_out, ref_final, _ = ref_prefill(q, k, v, raw_g, raw_beta, A_log,
                                        dt_bias, D**-0.5, -0.9, True, cu,
                                        initial, None)
    torch.testing.assert_close(out[0].float(), ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(final, ref_final, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(final, aligned, atol=0, rtol=0)
    torch.testing.assert_close(out, aligned_out, atol=0, rtol=0)
    assert buf[0] == 7.0


# ---------------------------------------------------------------------------
# kda_recurrent
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["decode", "spec", "spec_no_accepted"])
@pytest.mark.parametrize("layout", ["dense", "packed", "odd"])
@pytest.mark.parametrize("head_dim", [32, 128, 256])
@pytest.mark.parametrize("dtype,state_dtype", [
    (torch.bfloat16, torch.float32),
    (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float32),
    (torch.float32, torch.float32),
])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@torch.inference_mode()
def test_kda_recurrent(mode, layout, head_dim, dtype, state_dtype,
                       lower_bound):
    H, D, num_slots = 4, head_dim, 16
    if mode == "decode":
        lens = (1, 1, 1, 1)
        # Slot 0 (vLLM's null block) and -1 are padding.
        indices = torch.tensor([3, 0, 7, -1], dtype=torch.int32,
                               device=DEVICE)
        accepted = None
    else:
        lens = (3, 3, 0, 3)
        indices = torch.tensor(
            [[1, 2, 3], [4, 0, 6], [8, 9, 10], [0, 12, 13]],
            dtype=torch.int32,
            device=DEVICE)
        accepted = (torch.tensor([3, 1, 2, 2], dtype=torch.int32,
                                 device=DEVICE)
                    if mode == "spec" else None)
    T = sum(lens)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(
        T, H, D, dtype, layout=layout, beta_dtype=torch.bfloat16)
    cu = _cu(lens)
    state = (torch.randn(num_slots, H, D, D, device=DEVICE) * 0.1).to(
        state_dtype)
    out = torch.full((1, T, H, D), 7.0, dtype=dtype, device=DEVICE)
    ref_state, ref_out = state.clone(), out.clone()

    torch.ops._xpu_C.kda_recurrent(out, q, k, v, raw_g, raw_beta, A_log,
                                   dt_bias, D**-0.5, lower_bound, True, state,
                                   cu, indices, accepted)
    ref_recurrent(ref_out, q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5,
                  lower_bound, True, ref_state, cu, indices, accepted)

    tol = max(_tol(dtype), _tol(state_dtype))
    torch.testing.assert_close(out, ref_out, atol=tol, rtol=tol)
    torch.testing.assert_close(state, ref_state, atol=tol, rtol=tol)


@torch.inference_mode()
def test_kda_recurrent_packed_decode_view():
    """``fused_recurrent_kda_packed_decode`` is the decode call on q/k/v views
    of the packed post-conv ``mixed_qkv``: one token per sequence, a 1D slot
    per sequence and ``cu_seqlens = arange``."""
    H, D, B, dtype = 8, 128, 5, torch.bfloat16
    gen = torch.Generator(device="cpu").manual_seed(3)
    mixed = (torch.randn(B, 4 * H * D, generator=gen) * 0.5).to(DEVICE, dtype)
    q, k, v = (mixed[:, i * H * D:(i + 1) * H * D].view(1, B, H, D)
               for i in range(3))
    _, _, _, raw_g, raw_beta, A_log, dt_bias = _make(B, H, D, dtype)
    state = torch.randn(9, H, D, D, device=DEVICE) * 0.1
    indices = torch.tensor([2, 4, 0, 6, 8], dtype=torch.int32, device=DEVICE)
    cu = torch.arange(B + 1, dtype=torch.int32, device=DEVICE)
    out = torch.empty(1, B, H, D, dtype=dtype, device=DEVICE)
    ref_state, ref_out = state.clone(), torch.empty_like(out)
    torch.ops._xpu_C.kda_recurrent(out, q, k, v, raw_g, raw_beta, A_log,
                                   dt_bias, D**-0.5, -5.0, True, state, cu,
                                   indices)
    ref_recurrent(ref_out, q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5,
                  -5.0, True, ref_state, cu, indices, None)
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(state, ref_state, atol=6e-2, rtol=6e-2)


@torch.inference_mode()
def test_kda_recurrent_rejects_accepted_tokens_with_1d_indices():
    H, D = 2, 32
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(2, H, D, torch.float16)
    state = torch.zeros(4, H, D, D, device=DEVICE)
    with pytest.raises(RuntimeError, match="2D ssm_state_indices"):
        torch.ops._xpu_C.kda_recurrent(
            torch.empty_like(q), q, k, v, raw_g, raw_beta, A_log, dt_bias,
            D**-0.5, None, True, state,
            torch.arange(3, dtype=torch.int32, device=DEVICE),
            torch.tensor([1, 2], dtype=torch.int32, device=DEVICE),
            torch.ones(2, dtype=torch.int32, device=DEVICE))



# ---------------------------------------------------------------------------
# Malformed metadata and overlapping outputs
# ---------------------------------------------------------------------------


@torch.inference_mode()
def test_kda_recurrent_ignores_out_of_range_metadata():
    """Bad spec columns, slots past the pool and sequence bounds past the
    activations are handled on the device instead of touching memory outside
    the tensors; well-formed sequences in the same batch are unaffected."""
    H, D, num_slots = 2, 64, 8
    T = 12
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D,
                                                     torch.bfloat16)
    # The last sequence claims tokens past the end of the activations.
    cu = torch.tensor([0, 3, 6, 9, 40], dtype=torch.int32, device=DEVICE)
    indices = torch.tensor(
        [[1, 2, 3], [4, 9, 5], [6, -7, 7], [0, 0, 0]],
        dtype=torch.int32,
        device=DEVICE)
    # Sequence 2 reads its state from a column past the end of its row.
    accepted = torch.tensor([3, 1, 9, 1], dtype=torch.int32, device=DEVICE)
    # The pool is a view of a larger buffer, so stray writes past it (slot 9)
    # would be visible.
    buffer = torch.randn(num_slots + 4, H, D, D, device=DEVICE) * 0.1
    pool = buffer[:num_slots]
    beyond = buffer[num_slots:].clone()
    out = torch.full((1, T, H, D), 7.0, dtype=torch.bfloat16, device=DEVICE)
    ref_state, ref_out = pool.clone(), out.clone()
    torch.ops._xpu_C.kda_recurrent(out, q, k, v, raw_g, raw_beta, A_log,
                                   dt_bias, D**-0.5, -5.0, True, pool, cu,
                                   indices, accepted)
    # Expected: bounds clamped to T, the out-of-pool slot skipped and the
    # out-of-row read column treated as a padding slot.
    ref_recurrent(ref_out, q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5,
                  -5.0, True, ref_state, torch.tensor([0, 3, 6, 9, 12]),
                  torch.tensor([[1, 2, 3], [4, 0, 5], [0, 0, 0], [0, 0, 0]]),
                  torch.tensor([3, 1, 1, 1]))
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(pool, ref_state, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(buffer[num_slots:], beyond, atol=0, rtol=0)


@torch.inference_mode()
def test_kda_recurrent_negative_accepted_tokens_are_padding():
    """A negative `num_accepted_tokens` marks a padding sequence: its slots
    are neither read nor written and its first output token is zero, like a
    padding slot. 0 resumes from column 0, as 1 does."""
    H, D, num_slots = 2, 64, 10
    T = 9
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D,
                                                     torch.bfloat16)
    cu = torch.tensor([0, 3, 6, 9], dtype=torch.int32, device=DEVICE)
    indices = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]],
                           dtype=torch.int32,
                           device=DEVICE)
    accepted = torch.tensor([2, -1, 0], dtype=torch.int32, device=DEVICE)
    pool = torch.randn(num_slots, H, D, D, device=DEVICE) * 0.1
    out = torch.full((1, T, H, D), 7.0, dtype=torch.bfloat16, device=DEVICE)
    ref_state, ref_out = pool.clone(), out.clone()
    torch.ops._xpu_C.kda_recurrent(out, q, k, v, raw_g, raw_beta, A_log,
                                   dt_bias, D**-0.5, -5.0, True, pool, cu,
                                   indices, accepted)
    ref_recurrent(ref_out, q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5,
                  -5.0, True, ref_state, cu.cpu(), indices.cpu(),
                  accepted.cpu())
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(pool, ref_state, atol=6e-2, rtol=6e-2)
    # The padding sequence left its slots alone and wrote only a zero row.
    assert torch.equal(pool[4:7], ref_state[4:7])
    assert (out[0, 3] == 0).all() and (out[0, 4:6] == 7.0).all()


@pytest.mark.parametrize("cu", [
    (0, 200, 400),
    (0, 300, 180),
    (-5, 128, 384),
    (0, 3, 1, 4),
    (200, 200, 0, 384),
    tuple(((i * 37) % 431) - 20 for i in range(601)),
])
@torch.inference_mode()
def test_kda_prefill_sanitizes_sequence_bounds(cu):
    """Sequence bounds are clamped to the activations and made monotonic, so
    malformed `cu_seqlens` cannot index past `T` in either backend."""
    H, D, T = 2, 64, 384
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D, torch.bfloat16)
    cu = torch.tensor(cu, dtype=torch.int32, device=DEVICE)
    clean = cu.clamp(0, T).cummax(0).values
    out = torch.zeros(1, T, H, D, dtype=torch.bfloat16, device=DEVICE)
    final = torch.empty(cu.numel() - 1, H, D, D, device=DEVICE)
    torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                                 D**-0.5, None, True, cu, None, final)
    ref_out, ref_final, _ = ref_prefill(q, k, v, raw_g, raw_beta, A_log,
                                        dt_bias, D**-0.5, None, True, clean,
                                        None, None)
    covered = int(clean[-1]) - int(clean[0])
    lo = int(clean[0])
    torch.testing.assert_close(out[0, lo:lo + covered].float(),
                               ref_out[lo:lo + covered],
                               atol=6e-2,
                               rtol=6e-2)
    torch.testing.assert_close(final, ref_final, atol=6e-2, rtol=6e-2)


# T = 6 except for the long case, which spans several scan blocks of the
# work-group.
RECURRENT_BAD_BOUNDS = {
    "decreasing": (0, 3, 1, 4),
    "repeated": (2, 2, 0, 4),
    "out_of_range": (-3, 5, 2, 9),
    "long": tuple(((i * 37) % 431) - 20 for i in range(601)),
}


@pytest.mark.parametrize("case,spec",
                         [(case, False) for case in RECURRENT_BAD_BOUNDS] +
                         [(case, True) for case in RECURRENT_BAD_BOUNDS
                          if case != "long"])
@torch.inference_mode()
def test_kda_recurrent_sanitizes_sequence_bounds(case, spec):
    """Recurrent bounds follow the prefill rule (clamped to the activations,
    then a running maximum), so malformed `cu_seqlens` never let two
    sequences write the same tokens or state."""
    H, D = 2, 64
    T = 384 if case == "long" else 6
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D, torch.bfloat16)
    cu = torch.tensor(RECURRENT_BAD_BOUNDS[case], dtype=torch.int32,
                      device=DEVICE)
    N = cu.numel() - 1
    clean = cu.clamp(0, T).cummax(0).values
    if spec:
        cols = T
        indices = torch.arange(1, N * cols + 1, dtype=torch.int32,
                               device=DEVICE).view(N, cols)
        accepted = torch.ones(N, dtype=torch.int32, device=DEVICE)
    else:
        indices = torch.arange(1, N + 1, dtype=torch.int32, device=DEVICE)
        accepted = None
    state = torch.randn(indices.numel() + 1, H, D, D, device=DEVICE) * 0.1
    out = torch.full((1, T, H, D), 7.0, dtype=torch.bfloat16, device=DEVICE)
    ref_state, ref_out = state.clone(), out.clone()
    torch.ops._xpu_C.kda_recurrent(out, q, k, v, raw_g, raw_beta, A_log,
                                   dt_bias, D**-0.5, -5.0, True, state, cu,
                                   indices, accepted)
    ref_recurrent(ref_out, q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5,
                  -5.0, True, ref_state, clean, indices, accepted)
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(state, ref_state, atol=6e-2, rtol=6e-2)


@pytest.mark.parametrize("bad", [
    "out_stride0", "state_rows_overlap", "out_overlaps_q", "final_is_ckpt",
    "final_overlaps_out", "final_alias_initial_diff_dtype"
])
@torch.inference_mode()
def test_kda_rejects_overlapping_outputs(bad):
    H, D, T = 2, 32, 4
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D, torch.float16)
    cu = _cu((T, ))
    out = torch.empty(1, T, H, D, dtype=torch.float16, device=DEVICE)
    state = torch.zeros(4, H, D, D, device=DEVICE)
    final = torch.zeros(1, H, D, D, device=DEVICE)
    if bad in ("out_stride0", "state_rows_overlap", "out_overlaps_q"):
        if bad == "out_stride0":
            out = out[:, :1].expand(1, T, H, D)
        elif bad == "state_rows_overlap":
            state = torch.zeros(H * D * D + 32, device=DEVICE).as_strided(
                (4, H, D, D), (8, D * D, D, 1))
        else:
            out = q
        with pytest.raises(RuntimeError, match="overlap"):
            torch.ops._xpu_C.kda_recurrent(
                out, q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5, None,
                True, state, cu,
                torch.ones(1, dtype=torch.int32, device=DEVICE))
        return
    if bad == "final_alias_initial_diff_dtype":
        # Same base pointer, shape and strides, different dtype -> must reject.
        buf = torch.zeros(1, H, D, D, dtype=torch.float32, device=DEVICE)
        init_bf16 = buf.view(torch.bfloat16).view(-1)[:H * D * D].view(
            1, H, D, D)
        with pytest.raises(RuntimeError, match="alias"):
            torch.ops._xpu_C.kda_prefill(
                out, q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5, None,
                True, cu, init_bf16, buf)
        return
    ckpt = final if bad == "final_is_ckpt" else None
    if bad == "final_overlaps_out":
        final = torch.zeros(1, H, D, D, dtype=torch.float16,
                            device=DEVICE).view(1, H, D, D)
        out = final.view(-1)[:T * H * D].view(1, T, H, D)
    with pytest.raises(RuntimeError, match="overlap"):
        torch.ops._xpu_C.kda_prefill(
            out, q, k, v, raw_g, raw_beta, A_log, dt_bias, D**-0.5, None, True,
            cu, None, final, ckpt,
            None if ckpt is None else torch.zeros(
                1, dtype=torch.int32, device=DEVICE))


@pytest.mark.parametrize("bad_lb", [-1e-50, float("-inf"), float("nan"), 0.0])
@pytest.mark.parametrize("empty", [False, True])
@torch.inference_mode()
def test_kda_rejects_invalid_lower_bound(bad_lb, empty):
    H, D, T = 2, 32, 0 if empty else 2
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D, torch.bfloat16)
    cu = torch.zeros(1 if empty else 2, dtype=torch.int32, device=DEVICE)
    if not empty:
        cu[1] = T
    out = torch.empty_like(q)
    # The op itself must reject the bound, not argument binding (whose error
    # quotes the schema, which names lower_bound too).
    with pytest.raises(RuntimeError, match="lower_bound must be"):
        torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta, A_log,
                                     dt_bias, D**-0.5, bad_lb, True, cu, None,
                                     None)
    state = torch.zeros(2, H, D, D, device=DEVICE)
    indices = torch.zeros(0 if empty else 1, dtype=torch.int32, device=DEVICE)
    with pytest.raises(RuntimeError, match="lower_bound must be"):
        torch.ops._xpu_C.kda_recurrent(out, q, k, v, raw_g, raw_beta, A_log,
                                       dt_bias, D**-0.5, bad_lb, True, state,
                                       cu, indices)


def _prefill_call(H, D, T, **overrides):
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D, torch.float32,
                                                     layout="dense")
    args = dict(out=torch.zeros(1, T, H, D, device=DEVICE), q=q, k=k, v=v,
                raw_g=raw_g, raw_beta=raw_beta, A_log=A_log, dt_bias=dt_bias,
                scale=D**-0.5, lower_bound=None, use_qk_l2norm=True,
                cu_seqlens=_cu((T, )),
                initial_state=torch.randn(1, H, D, D, device=DEVICE),
                final_state=torch.zeros(1, H, D, D, device=DEVICE),
                checkpoint_state=None, checkpoint_offsets=None)
    args.update(overrides)
    return args


@torch.inference_mode()
def test_checkpoint_pair_checked_before_overlap():
    args = _prefill_call(2, 32, 4)
    args["checkpoint_offsets"] = args["out"].view(torch.int32).flatten()[:1]
    with pytest.raises(RuntimeError, match="must be given together"):
        torch.ops._xpu_C.kda_prefill(**args)


def _alias_case(bad):
    """Arguments for a call whose written tensor overlaps another argument,
    and the name of the tensor the error must mention."""
    H, D, T = 2, 32, 4
    if bad == "out_overlaps_initial":
        initial = torch.randn(1, H, D, D, device=DEVICE)
        out = initial.view(-1)[:T * H * D].view(1, T, H, D)
        return "prefill", _prefill_call(H, D, T, out=out,
                                        initial_state=initial,
                                        final_state=None), "initial_state"
    if bad == "out_overlaps_dt_bias":
        out = torch.zeros(1, T, H, D, device=DEVICE)
        return "prefill", _prefill_call(H, D, T, out=out,
                                        dt_bias=out.view(-1)[:H * D]), \
            "dt_bias"
    if bad == "final_overlaps_a_log":
        final = torch.zeros(1, H, D, D, device=DEVICE)
        return "prefill", _prefill_call(H, D, T, final_state=final,
                                        A_log=final.view(-1)[:H]), "A_log"
    if bad == "final_overlaps_cu_seqlens":
        final = torch.zeros(1, H, D, D, device=DEVICE)
        cu = final.view(torch.int32).view(-1)[:2]
        cu[1] = T
        return "prefill", _prefill_call(H, D, T, final_state=final,
                                        cu_seqlens=cu), "cu_seqlens"
    if bad == "checkpoint_overlaps_offsets":
        ckpt = torch.zeros(1, H, D, D, device=DEVICE)
        offsets = ckpt.view(torch.int32).view(-1)[:1]
        return "prefill", _prefill_call(H, D, T, checkpoint_state=ckpt,
                                        checkpoint_offsets=offsets), \
            "checkpoint_offsets"
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(2, H, D, torch.float32,
                                                     layout="dense")
    state = torch.randn(4, H, D, D, device=DEVICE)
    args = dict(out=torch.zeros(1, 2, H, D, device=DEVICE), q=q, k=k, v=v,
                raw_g=raw_g, raw_beta=raw_beta, A_log=A_log, dt_bias=dt_bias,
                scale=D**-0.5, lower_bound=None, use_qk_l2norm=True,
                state=state, cu_seqlens=_cu((1, 1)),
                ssm_state_indices=torch.tensor([1, 2], dtype=torch.int32,
                                               device=DEVICE),
                num_accepted_tokens=None)
    if bad == "state_overlaps_indices":
        indices = state.view(torch.int32).view(-1)[-2:]
        indices.copy_(args["ssm_state_indices"])
        args["ssm_state_indices"] = indices
        return "recurrent", args, "ssm_state_indices"
    if bad == "state_overlaps_dt_bias":
        args["dt_bias"] = state.view(-1)[:H * D]
        return "recurrent", args, "dt_bias"
    assert bad == "out_overlaps_accepted_tokens"
    accepted = args["out"].view(torch.int32).view(-1)[:2]
    accepted.fill_(1)
    args.update(ssm_state_indices=torch.tensor([[1], [2]], dtype=torch.int32,
                                               device=DEVICE),
                num_accepted_tokens=accepted)
    return "recurrent", args, "num_accepted_tokens"


@pytest.mark.parametrize("bad", [
    "out_overlaps_initial", "out_overlaps_dt_bias", "final_overlaps_a_log",
    "final_overlaps_cu_seqlens", "checkpoint_overlaps_offsets",
    "state_overlaps_indices", "state_overlaps_dt_bias",
    "out_overlaps_accepted_tokens"
])
@torch.inference_mode()
def test_kda_rejects_writes_over_other_arguments(bad):
    """A written tensor may not overlap the initial state, the gate parameters
    or the index tensors; the call is rejected before anything is written."""
    op, args, other = _alias_case(bad)
    before = {
        name: t.clone()
        for name, t in args.items() if isinstance(t, torch.Tensor)
    }
    with pytest.raises(RuntimeError, match=f"must not overlap {other}"):
        getattr(torch.ops._xpu_C, f"kda_{op}")(**args)
    for name, t in before.items():
        assert torch.equal(args[name], t), name


@pytest.mark.parametrize("case", ["short", "long", "recurrent"])
@torch.inference_mode()
def test_kda_out_may_be_packed_v(case):
    """`out` may be `v` itself when q/k/v are rows of one packed projection;
    a view straddling v and k is still rejected."""
    H, D, dtype = 2, 64, torch.bfloat16
    lens = (3, 1, 2) if case == "recurrent" else PREFILL_CASES[case][0]
    T = sum(lens)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = _make(T, H, D, dtype,
                                                     layout="packed")
    q0, k0, v0 = q.clone(), k.clone(), v.clone()
    cu = _cu(lens)
    scale = D**-0.5
    if case == "recurrent":
        N = len(lens)
        state = (torch.randn(N + 1, H, D, D, device=DEVICE) * 0.1)
        indices = torch.arange(1, N + 1, dtype=torch.int32, device=DEVICE)
        ref_state = state.clone()
        ref_out = torch.empty_like(v0)
        ref_recurrent(ref_out, q0, k0, v0, raw_g, raw_beta, A_log, dt_bias,
                      scale, None, True, ref_state, cu, indices, None)
        run = lambda out: torch.ops._xpu_C.kda_recurrent(  # noqa: E731
            out, q, k, v, raw_g, raw_beta, A_log, dt_bias, scale, None, True,
            state, cu, indices, None)
    else:
        ref_out, _, _ = ref_prefill(q0, k0, v0, raw_g, raw_beta, A_log,
                                    dt_bias, scale, None, True, cu, None,
                                    None)
        ref_out = ref_out.unsqueeze(0)
        run = lambda out: torch.ops._xpu_C.kda_prefill(  # noqa: E731
            out, q, k, v, raw_g, raw_beta, A_log, dt_bias, scale, None, True,
            cu, None, None)

    straddle = torch.as_strided(v, v.shape, v.stride(),
                                v.storage_offset() - H * D // 2)
    with pytest.raises(RuntimeError, match="out must not overlap"):
        run(straddle)
    assert torch.equal(v, v0) and torch.equal(k, k0)

    run(v)
    tol = _tol(dtype)
    torch.testing.assert_close(v.float(), ref_out.float(), atol=tol, rtol=tol)
    assert torch.equal(q, q0) and torch.equal(k, k0)
    if case == "recurrent":
        torch.testing.assert_close(state, ref_state, atol=tol, rtol=tol)


@pytest.mark.parametrize("op", ["prefill", "recurrent"])
@torch.inference_mode()
def test_kda_out_may_be_v_with_beta_in_the_same_rows(op):
    """With `[q | k | v | beta]` rows of one projection and `out=v`, `out`
    and `raw_beta` interleave but never share an element, so the call is
    accepted; a `raw_beta` inside the `v` columns is still rejected."""
    H, D, dtype = 2, 64, torch.bfloat16
    lens = (3, 1, 2)
    T, N = sum(lens), len(lens)
    _, _, _, raw_g, _, A_log, dt_bias = _make(T, H, D, dtype)
    gen = torch.Generator(device="cpu").manual_seed(9)
    rows = (torch.randn(T, 3 * H * D + H + 8, generator=gen) * 0.5).to(
        DEVICE, dtype)
    q, k, v = (rows[:, i * H * D:(i + 1) * H * D].view(1, T, H, D)
               for i in range(3))
    raw_beta = rows[:, 3 * H * D:3 * H * D + H].unsqueeze(0)
    rows0 = rows.clone()
    q0, k0, v0, beta0 = (t.clone() for t in (q, k, v, raw_beta))
    cu = _cu(lens)
    scale = D**-0.5
    state = torch.randn(N + 1, H, D, D, device=DEVICE) * 0.1
    indices = torch.arange(1, N + 1, dtype=torch.int32, device=DEVICE)
    ref_state = state.clone()

    def run(beta):
        if op == "prefill":
            torch.ops._xpu_C.kda_prefill(v, q, k, v, raw_g, beta, A_log,
                                         dt_bias, scale, None, True, cu, None,
                                         None)
        else:
            torch.ops._xpu_C.kda_recurrent(v, q, k, v, raw_g, beta, A_log,
                                           dt_bias, scale, None, True, state,
                                           cu, indices, None)

    with pytest.raises(RuntimeError, match="out must not overlap"):
        run(rows[:, 2 * H * D:2 * H * D + H].unsqueeze(0))
    assert torch.equal(rows, rows0)

    run(raw_beta)
    if op == "prefill":
        ref_out, _, _ = ref_prefill(q0, k0, v0, raw_g, beta0, A_log, dt_bias,
                                    scale, None, True, cu, None, None)
        ref_out = ref_out.unsqueeze(0)
    else:
        ref_out = torch.empty_like(v0)
        ref_recurrent(ref_out, q0, k0, v0, raw_g, beta0, A_log, dt_bias,
                      scale, None, True, ref_state, cu, indices, None)
        torch.testing.assert_close(state, ref_state, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(v.float(), ref_out.float(), atol=6e-2,
                               rtol=6e-2)
    assert torch.equal(q, q0) and torch.equal(k, k0)
    assert torch.equal(raw_beta, beta0)


@pytest.mark.parametrize(
    "case", ["recurrent", "prefill_serial", "prefill_flash"])
@torch.inference_mode()
def test_kda_softplus_small_tail(case):
    """Preserve small negative-logit softplus tails where 1 + exp(x) == 1.0f."""
    H, D, dtype = 2, 64, torch.bfloat16
    T = 128 if case == "prefill_flash" else 1
    q = torch.ones((1, T, H, D), device=DEVICE, dtype=dtype)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    raw_g = torch.full((1, T, H, D), -20.0, device=DEVICE, dtype=dtype)
    raw_beta = torch.zeros((1, T, H), device=DEVICE, dtype=dtype)
    a_val = 15.0 if case == "prefill_flash" else 20.0
    A_log = torch.full((H, ), a_val, device=DEVICE, dtype=torch.float32)
    initial_state = torch.ones((1, H, D, D),
                               device=DEVICE,
                               dtype=torch.float32)
    cu = _cu([T])
    scale = D**-0.5

    if case == "recurrent":
        state = torch.cat([torch.zeros_like(initial_state), initial_state],
                          dim=0)
        indices = torch.tensor([1], dtype=torch.int32, device=DEVICE)
        out = torch.empty_like(v)
        torch.ops._xpu_C.kda_recurrent(out, q, k, v, raw_g, raw_beta, A_log,
                                       None, scale, None, True, state, cu,
                                       indices, None)
        final_state = state[1:2]
    else:
        out = torch.empty_like(v)
        final_state = torch.empty_like(initial_state)
        torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta, A_log,
                                     None, scale, None, True, cu,
                                     initial_state, final_state, None, None)

    expected_val = math.exp(-T * math.exp(a_val) * math.log1p(math.exp(-20.0)))
    expected_state = torch.full_like(final_state, expected_val)
    tol = 2e-2 if case == "prefill_flash" else 1e-2
    torch.testing.assert_close(final_state, expected_state, atol=tol, rtol=tol)
