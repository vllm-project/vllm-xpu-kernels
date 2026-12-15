# SPDX-License-Identifier: Apache-2.0
"""Kimi Delta Attention (KDA) entry points.

Drop-in counterparts of vLLM's Triton ``chunk_kda_with_fused_gate``,
``fused_recurrent_kda`` and ``fused_recurrent_kda_packed_decode``, with the
same signatures and return values, running ``torch.ops._xpu_C.kda_prefill``
and ``kda_recurrent``.

Inputs those functions accept but the SYCL ops do not cover raise
``KDAUnsupportedError`` before anything is allocated, written or launched, so a
caller can hand the unchanged arguments to another implementation. Malformed
arguments raise ``ValueError`` or ``TypeError``. These checks are a capability
filter only: the ops themselves validate shapes, devices, strides and aliasing
before writing. Nothing here synchronizes with the host.
"""

import functools
import importlib
from typing import Optional

import torch

_XPU_C_MISSING: Optional[str] = None
try:
    importlib.import_module(f"{__package__}._xpu_C")
except ModuleNotFoundError as e:
    # Only a build without the extension counts as "unavailable"; a broken
    # extension raises here.
    if e.name != f"{__package__}._xpu_C":
        raise
    _XPU_C_MISSING = str(e)

__all__ = [
    "KDAUnsupportedError",
    "chunk_kda_with_fused_gate",
    "fused_recurrent_kda",
    "fused_recurrent_kda_packed_decode",
    "is_prefill_available",
    "is_recurrent_available",
    "prefill_unavailable_reason",
    "recurrent_unavailable_reason",
]

HEAD_DIMS = (32, 64, 128, 256)
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INDEX_DTYPES = (torch.int32, torch.int64)

# (name, type, written) of every argument of the schemas these wrappers call.
_ACTIVATION_ARGS = (
    ("out", "Tensor", True),
    ("q", "Tensor", False),
    ("k", "Tensor", False),
    ("v", "Tensor", False),
    ("raw_g", "Tensor", False),
    ("raw_beta", "Tensor", False),
    ("A_log", "Tensor", False),
    ("dt_bias", "Optional[Tensor]", False),
    ("scale", "float", False),
    ("lower_bound", "Optional[float]", False),
    ("use_qk_l2norm", "bool", False),
)
_SCHEMAS = {
    "kda_prefill":
    _ACTIVATION_ARGS + (
        ("cu_seqlens", "Tensor", False),
        ("initial_state", "Optional[Tensor]", False),
        ("final_state", "Optional[Tensor]", True),
        ("checkpoint_state", "Optional[Tensor]", True),
        ("checkpoint_offsets", "Optional[Tensor]", False),
    ),
    "kda_recurrent":
    _ACTIVATION_ARGS + (
        ("state", "Tensor", True),
        ("cu_seqlens", "Tensor", False),
        ("ssm_state_indices", "Tensor", False),
        ("num_accepted_tokens", "Optional[Tensor]", False),
    ),
}


class KDAUnsupportedError(NotImplementedError):
    """Valid inputs that the SYCL KDA ops do not cover.

    Raised before any allocation, write or kernel launch, so the caller may
    run the same arguments elsewhere.
    """

    def __init__(self, op: str, reason: str):
        super().__init__(f"{op}: {reason}")
        self.op = op
        self.reason = reason


@functools.cache
def _op_unavailable_reason(name: str) -> Optional[str]:
    # The extension import above has already run, so this never caches the
    # state before the ops were registered.
    if _XPU_C_MISSING is not None:
        return f"vllm_xpu_kernels._xpu_C is not built ({_XPU_C_MISSING})"
    try:
        schema = getattr(torch.ops._xpu_C, name).default._schema
    except AttributeError:
        return (f"torch.ops._xpu_C.{name} is not registered (vllm-xpu-kernels "
                "built without KDA_KERNELS_ENABLED)")
    found = tuple((arg.name, str(arg.type),
                   arg.alias_info is not None and arg.alias_info.is_write)
                  for arg in schema.arguments)
    if found != _SCHEMAS[name] or schema.returns:
        return (f"torch.ops._xpu_C.{name} has an incompatible schema: "
                f"{schema}")
    return None


def prefill_unavailable_reason() -> Optional[str]:
    """Why ``chunk_kda_with_fused_gate`` cannot run, or None if it can."""
    return _op_unavailable_reason("kda_prefill")


def recurrent_unavailable_reason() -> Optional[str]:
    """Why the recurrent entry points cannot run, or None if they can."""
    return _op_unavailable_reason("kda_recurrent")


def is_prefill_available() -> bool:
    return prefill_unavailable_reason() is None


def is_recurrent_available() -> bool:
    return recurrent_unavailable_reason() is None


# ---------------------------------------------------------------------------
# Capability checks. They only read metadata and raise before any work.
# ---------------------------------------------------------------------------


def _require_available(op: str, reason: Optional[str]) -> None:
    if reason is not None:
        raise KDAUnsupportedError(op, reason)


def _check_tensor(name: str, t, device: torch.device) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a tensor, got {type(t).__name__}")
    if t.device != device:
        raise ValueError(f"{name} is on {t.device}, expected {device}")


def _check_index(name: str, t, device: torch.device) -> None:
    _check_tensor(name, t, device)
    if t.dtype not in _INDEX_DTYPES:
        raise TypeError(f"{name} must be int32 or int64, got {t.dtype}")


def _check_cu_seqlens(op: str, cu_seqlens, device: torch.device) -> int:
    if cu_seqlens is None:
        raise KDAUnsupportedError(op, "needs varlen cu_seqlens")
    _check_index("cu_seqlens", cu_seqlens, device)
    if cu_seqlens.ndim != 1 or cu_seqlens.numel() < 1:
        raise ValueError("cu_seqlens must be a [num_seqs + 1] tensor, got "
                         f"shape {tuple(cu_seqlens.shape)}")
    return cu_seqlens.shape[0] - 1


def _has_dense_heads(x: torch.Tensor) -> bool:
    return x.stride(-1) == 1 and x.stride(-2) == x.shape[-1]


def _check_activations(
    op: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    lower_bound: Optional[float],
    out: Optional[torch.Tensor],
) -> None:
    """``[1, T, H, D]`` square heads, one activation dtype and a softplus or
    negative-bounded gate."""
    if not isinstance(q, torch.Tensor):
        raise TypeError(f"q must be a tensor, got {type(q).__name__}")
    device = q.device
    tensors = {"k": k, "v": v, "raw_g": raw_g, "raw_beta": raw_beta}
    tensors.update(A_log=A_log, dt_bias=dt_bias, out=out)
    for name, t in tensors.items():
        if t is not None or name not in ("dt_bias", "out"):
            _check_tensor(name, t, device)
    if q.ndim != 4:
        raise ValueError(f"q must be [B, T, H, K], got {tuple(q.shape)}")
    B, T, H, K = q.shape
    if k.shape != q.shape or raw_g.shape != q.shape:
        raise ValueError(
            f"k {tuple(k.shape)} and raw_g {tuple(raw_g.shape)} must match "
            f"q {tuple(q.shape)}")
    if v.ndim != 4 or v.shape[:3] != q.shape[:3]:
        raise ValueError(f"v must be [B, T, H, V], got {tuple(v.shape)}")
    if raw_beta.shape != (B, T, H):
        raise ValueError(f"raw_beta must be {(B, T, H)}, got "
                         f"{tuple(raw_beta.shape)}")
    if A_log.numel() != H:
        raise ValueError(f"A_log needs {H} values, got {A_log.numel()}")
    if dt_bias is not None and dt_bias.numel() != H * K:
        raise ValueError(f"dt_bias needs {H * K} values, got "
                         f"{dt_bias.numel()}")
    if out is not None and out.shape != v.shape:
        raise ValueError(f"out must be {tuple(v.shape)}, got "
                         f"{tuple(out.shape)}")

    V = v.shape[-1]
    if B != 1:
        raise KDAUnsupportedError(op, f"batch {B} != 1 (use cu_seqlens)")
    if K != V:
        raise KDAUnsupportedError(op, f"non-square heads K={K}, V={V}")
    if K not in HEAD_DIMS:
        raise KDAUnsupportedError(op, f"head dim {K} not in {HEAD_DIMS}")
    if q.dtype not in _FLOAT_DTYPES:
        raise KDAUnsupportedError(op, f"activation dtype {q.dtype}")
    if not k.dtype == v.dtype == raw_g.dtype == q.dtype:
        raise KDAUnsupportedError(
            op, f"mixed activation dtypes q={q.dtype}, k={k.dtype}, "
            f"v={v.dtype}, raw_g={raw_g.dtype}")
    if raw_beta.dtype not in _FLOAT_DTYPES:
        raise KDAUnsupportedError(op, f"raw_beta dtype {raw_beta.dtype}")
    if lower_bound is not None and not lower_bound < 0:
        raise KDAUnsupportedError(
            op, f"lower_bound={lower_bound} (must be negative or None)")
    if out is not None and not (out.dtype == q.dtype and _has_dense_heads(out)
                                and (T <= 1 or out.stride(1) >= H * K)):
        raise KDAUnsupportedError(
            op, f"out must have dtype {q.dtype}, dense heads and "
            f"non-overlapping tokens; got {out.dtype} strides {out.stride()}")


def _check_xpu(op: str, q: torch.Tensor) -> None:
    # Last check, so the others report their reason on any device.
    if q.device.type != "xpu":
        raise KDAUnsupportedError(op, f"tensors are on {q.device}, not XPU")


def _check_state(op: str, name: str, t, q: torch.Tensor, *,
                 dtypes: tuple[torch.dtype, ...], writable: bool) -> bool:
    """Validates a ``[rows, H, V, K]`` state; returns whether its rows are
    dense. Only read-only states may be densified."""
    _check_tensor(name, t, q.device)
    _, _, H, K = q.shape
    if t.ndim != 4 or t.shape[1:] != (H, K, K):
        raise ValueError(f"{name} must be [rows, {H}, {K}, {K}], got "
                         f"{tuple(t.shape)}")
    if t.dtype not in dtypes:
        raise KDAUnsupportedError(
            op, f"{name} dtype {t.dtype} (supported: {dtypes})")
    dense = t.stride()[1:] == (K * K, K, 1)
    if writable and not (dense and
                         (t.shape[0] <= 1 or t.stride(0) >= H * K * K)):
        raise KDAUnsupportedError(
            op, f"{name} strides {t.stride()} are not dense, non-overlapping "
            "rows")
    return dense


# ---------------------------------------------------------------------------
# Argument normalization, only after every check has passed.
# ---------------------------------------------------------------------------


def _dense_heads(x: torch.Tensor) -> torch.Tensor:
    """Keep token-strided views; densify anything else."""
    return x if _has_dense_heads(x) else x.contiguous()


def _gate_args(
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    return (
        _dense_heads(raw_g),
        raw_beta if raw_beta.stride(-1) == 1 else raw_beta.contiguous(),
        A_log.to(torch.float32).contiguous(),
        None if dt_bias is None else dt_bias.to(torch.float32).contiguous(),
    )


def _int32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.int32).contiguous()


def _packed_qkv_views(
        mixed_qkv: torch.Tensor, H: int, K: int,
        V: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Row-strided ``[1, B, H, D]`` Q/K/V views into packed post-conv QKV."""
    q, k, v = (x.unflatten(-1, (H, -1)).unsqueeze(0)
               for x in mixed_qkv.split([H * K, H * K, H * V], dim=-1))
    return q, k, v


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def chunk_kda_with_fused_gate(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    g_bias: Optional[torch.Tensor],
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    lower_bound: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    checkpoint_state: Optional[torch.Tensor] = None,
    checkpoint_offsets: Optional[torch.Tensor] = None,
    **kwargs,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Varlen chunk KDA from raw gate and beta projections.

    Returns ``(out, final_state)``; ``final_state`` is a new float32
    ``[num_seqs, H, V, K]`` tensor when ``output_final_state``, else None.
    ``checkpoint_state`` rows are written at ``checkpoint_offsets``.
    """
    op = "chunk_kda_with_fused_gate"
    if kwargs:
        raise KDAUnsupportedError(op,
                                  f"unsupported arguments {sorted(kwargs)}")
    _require_available(op, prefill_unavailable_reason())
    _check_activations(op, q, k, v, raw_g, raw_beta, A_log, g_bias,
                       lower_bound, out)
    num_seqs = _check_cu_seqlens(op, cu_seqlens, q.device)
    initial_dense = True
    if initial_state is not None:
        initial_dense = _check_state(op,
                                     "initial_state",
                                     initial_state,
                                     q,
                                     dtypes=_FLOAT_DTYPES,
                                     writable=False)
        if initial_state.shape[0] != num_seqs:
            raise ValueError(f"initial_state needs {num_seqs} rows, got "
                             f"{initial_state.shape[0]}")
    if (checkpoint_state is None) != (checkpoint_offsets is None):
        raise ValueError(
            "checkpoint_state and checkpoint_offsets must be given together")
    if checkpoint_state is not None:
        _check_state(op,
                     "checkpoint_state",
                     checkpoint_state,
                     q,
                     dtypes=_FLOAT_DTYPES,
                     writable=True)
        _check_index("checkpoint_offsets", checkpoint_offsets, q.device)
        if (checkpoint_state.shape[0] < num_seqs
                or checkpoint_offsets.ndim != 1
                or checkpoint_offsets.numel() < num_seqs):
            raise ValueError(
                f"checkpoint_state and checkpoint_offsets need {num_seqs} "
                f"rows, got {tuple(checkpoint_state.shape)} and "
                f"{tuple(checkpoint_offsets.shape)}")
    _check_xpu(op, q)

    _, _, H, K = q.shape
    if scale is None:
        scale = K**-0.5
    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    if not initial_dense:
        initial_state = initial_state.contiguous()
    final_state = (q.new_empty(num_seqs, H, K, K, dtype=torch.float32)
                   if output_final_state else None)
    raw_g, raw_beta, A_log, g_bias = _gate_args(raw_g, raw_beta, A_log, g_bias)
    torch.ops._xpu_C.kda_prefill(
        out,
        _dense_heads(q),
        _dense_heads(k),
        _dense_heads(v),
        raw_g,
        raw_beta,
        A_log,
        g_bias,
        scale,
        lower_bound,
        use_qk_l2norm_in_kernel,
        _int32(cu_seqlens),
        initial_state,
        final_state,
        checkpoint_state,
        None if checkpoint_offsets is None else _int32(checkpoint_offsets),
    )
    return out, final_state


def _check_recurrent_state(op: str, state, q: torch.Tensor) -> None:
    _check_state(op,
                 "initial_state",
                 state,
                 q,
                 dtypes=(torch.float32, q.dtype),
                 writable=True)


def _launch_recurrent(
    out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    scale: float,
    lower_bound: Optional[float],
    state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: Optional[torch.Tensor],
) -> None:
    raw_g, raw_beta, A_log, dt_bias = _gate_args(raw_g, raw_beta, A_log,
                                                 dt_bias)
    torch.ops._xpu_C.kda_recurrent(
        out,
        _dense_heads(q),
        _dense_heads(k),
        _dense_heads(v),
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        scale,
        lower_bound,
        True,
        state,
        _int32(cu_seqlens),
        _int32(state_indices),
        None if num_accepted_tokens is None else _int32(num_accepted_tokens),
    )


def fused_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    lower_bound: Optional[float],
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    fuse_gate: Optional[bool] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recurrent (decode / spec decode) KDA, updating the ``initial_state``
    pool in place. 1D ``ssm_state_indices`` select one slot per sequence; 2D
    ones one slot per spec token, resumed from ``num_accepted_tokens``.

    Returns ``(out, initial_state)``.
    """
    op = "fused_recurrent_kda"
    if fuse_gate is False:
        raise KDAUnsupportedError(
            op, "fuse_gate=False (the op always fuses "
            "the gate)")
    _require_available(op, recurrent_unavailable_reason())
    _check_activations(op, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                       lower_bound, out)
    num_seqs = _check_cu_seqlens(op, cu_seqlens, q.device)
    _check_recurrent_state(op, initial_state, q)
    _check_index("ssm_state_indices", ssm_state_indices, q.device)
    if (ssm_state_indices.ndim not in (1, 2)
            or ssm_state_indices.shape[0] < num_seqs):
        raise ValueError(
            f"ssm_state_indices must be [>= {num_seqs}] or "
            f"[>= {num_seqs}, spec], got {tuple(ssm_state_indices.shape)}")
    if num_accepted_tokens is not None:
        _check_index("num_accepted_tokens", num_accepted_tokens, q.device)
        if ssm_state_indices.ndim != 2:
            raise ValueError(
                "num_accepted_tokens requires 2D ssm_state_indices")
        if (num_accepted_tokens.ndim != 1
                or num_accepted_tokens.numel() < num_seqs):
            raise ValueError(
                f"num_accepted_tokens needs {num_seqs} values, got "
                f"{tuple(num_accepted_tokens.shape)}")
    _check_xpu(op, q)

    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    _launch_recurrent(out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                      q.shape[-1]**-0.5, lower_bound, initial_state,
                      cu_seqlens, ssm_state_indices, num_accepted_tokens)
    return out, initial_state


def fused_recurrent_kda_packed_decode(
    mixed_qkv: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: Optional[float],
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One-token decode straight from packed post-conv ``[B, 2*H*K + H*V]``
    QKV, updating the ``initial_state`` pool in place at ``state_indices``.

    Returns ``(out [1, B, H, V], initial_state)``.
    """
    op = "fused_recurrent_kda_packed_decode"
    _require_available(op, recurrent_unavailable_reason())
    for name, t in (("mixed_qkv", mixed_qkv), ("initial_state",
                                               initial_state)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(t).__name__}")
    if initial_state.ndim != 4:
        raise ValueError("initial_state must be [slots, H, V, K], got "
                         f"{tuple(initial_state.shape)}")
    _, H, V, K = initial_state.shape
    if (mixed_qkv.ndim != 2 or mixed_qkv.stride(-1) != 1
            or mixed_qkv.shape[1] != 2 * H * K + H * V):
        raise ValueError(
            f"mixed_qkv must be [B, {2 * H * K + H * V}] and dense in its "
            f"last dim, got shape {tuple(mixed_qkv.shape)} strides "
            f"{mixed_qkv.stride()}")
    num_tokens = mixed_qkv.shape[0]
    q, k, v = _packed_qkv_views(mixed_qkv, H, K, V)
    _check_activations(op, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                       lower_bound, out)
    _check_recurrent_state(op, initial_state, q)
    _check_index("state_indices", state_indices, q.device)
    if state_indices.ndim != 1 or state_indices.shape[0] != num_tokens:
        raise ValueError(f"state_indices must be [{num_tokens}], got "
                         f"{tuple(state_indices.shape)}")
    _check_xpu(op, q)

    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    cu_seqlens = torch.arange(num_tokens + 1,
                              dtype=torch.int32,
                              device=mixed_qkv.device)
    _launch_recurrent(out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                      K**-0.5 if scale is None else scale, lower_bound,
                      initial_state, cu_seqlens, state_indices, None)
    return out, initial_state
