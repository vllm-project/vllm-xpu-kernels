# SPDX-License-Identifier: Apache-2.0
"""Kimi Delta Attention (KDA) entry points.

Drop-in counterparts of vLLM's Triton ``chunk_kda_with_fused_gate``,
``fused_recurrent_kda`` and ``fused_recurrent_kda_packed_decode``, with the
same signatures and return values, running ``torch.ops._xpu_C.kda_prefill``
and ``kda_recurrent``.

Inputs those functions accept but the SYCL ops do not cover raise
``KDAUnsupportedError`` before anything is allocated, written or launched, so a
caller can hand the unchanged arguments to another implementation. These
checks only classify inputs, plus a few cheap guards that raise ``ValueError``
or ``TypeError``; the ops validate shapes, devices, strides and aliasing
themselves before writing anything and raise ``RuntimeError`` otherwise. An
input this module replaces by a converted copy (dtype, contiguity) is checked
for overlap with the written tensors here first, with the ops' rules, so the
copy cannot hide an aliasing the ops would reject.
Everything here runs per call on the host, so it only reads tensor metadata
and skips conversions that would be no-ops. Nothing synchronizes with the
host.
"""

import functools
import importlib
import math
import struct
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
_HEAD_DIM_SET = frozenset(HEAD_DIMS)
_FLOAT_DTYPES = frozenset((torch.float16, torch.bfloat16, torch.float32))
_F32 = torch.float32
_I32 = torch.int32
_I64 = torch.int64
_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1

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
# Capability checks: metadata reads only, raising before any work.
# ---------------------------------------------------------------------------


def _check_qkv(op: str, q: torch.Tensor, k: torch.Tensor,
               v: torch.Tensor) -> tuple[int, int, int]:
    """``[1, T, H, D]`` square heads of one dtype; returns ``(T, H, D)``."""
    shape = q.shape
    if len(shape) != 4:
        raise ValueError(f"q must be [B, T, H, K], got {tuple(shape)}")
    B, T, H, K = shape
    if len(v.shape) < 1:
        raise ValueError(f"v must be [B, T, H, V], got {tuple(v.shape)}")
    V = v.shape[-1]
    if B != 1:
        raise KDAUnsupportedError(op, f"batch {B} != 1 (use cu_seqlens)")
    if K != V:
        raise KDAUnsupportedError(op, f"non-square heads K={K}, V={V}")
    dtype = q.dtype
    if k.dtype != dtype or v.dtype != dtype:
        raise KDAUnsupportedError(
            op, f"mixed activation dtypes q={dtype}, k={k.dtype}, "
            f"v={v.dtype}")
    return T, H, K


def _valid_lower_bound(lb: float) -> bool:
    if not math.isfinite(lb) or not lb < 0:
        return False
    try:
        lb32 = struct.unpack("f", struct.pack("f", lb))[0]
    except OverflowError:
        return False
    return math.isfinite(lb32) and lb32 < 0.0


def _check_gate_and_out(op: str, T: int, H: int, K: int, dtype: torch.dtype,
                        raw_g: torch.Tensor, raw_beta: torch.Tensor,
                        lower_bound: Optional[float],
                        out: Optional[torch.Tensor]) -> None:
    """Head size, dtypes, a softplus or negative-bounded gate and an ``out``
    the kernels can write directly."""
    if K not in _HEAD_DIM_SET:
        raise KDAUnsupportedError(op, f"head dim {K} not in {HEAD_DIMS}")
    if dtype not in _FLOAT_DTYPES:
        raise KDAUnsupportedError(op, f"activation dtype {dtype}")
    if raw_g.dtype != dtype:
        raise KDAUnsupportedError(
            op, f"mixed activation dtypes q={dtype}, raw_g={raw_g.dtype}")
    if raw_beta.dtype not in _FLOAT_DTYPES:
        raise KDAUnsupportedError(op, f"raw_beta dtype {raw_beta.dtype}")
    if lower_bound is not None and not _valid_lower_bound(lower_bound):
        raise KDAUnsupportedError(
            op, f"lower_bound={lower_bound} (must be finite negative "
            "float32 or None)")
    if out is not None:
        s = out.stride()
        if len(s) != 4:
            raise ValueError(f"out must be [1, T, H, V], got "
                             f"{tuple(out.shape)}")
        if out.dtype != dtype:
            raise KDAUnsupportedError(
                op, f"out must have dtype {dtype}, got {out.dtype}")
        if s[3] != 1 or (H > 1 and s[2] != K) or (T > 1 and s[1] < H * K):
            if out.shape != (1, T, H, K):
                raise ValueError(f"out must be [1, {T}, {H}, {K}], got "
                                 f"{tuple(out.shape)}")
            raise KDAUnsupportedError(
                op, f"out must have dtype {dtype}, dense heads and "
                f"non-overlapping tokens; got {out.dtype} strides {s}")


def _check_state(op: str, name: str, t: torch.Tensor, H: int, K: int,
                 writable: bool) -> bool:
    """Classifies a ``[rows, H, V, K]`` state by layout; returns whether its
    rows are dense. Only read-only states may be densified. The caller
    checks the dtype."""
    s = t.stride()
    if len(s) != 4:
        raise ValueError(f"{name} must be [rows, H, V, K], got "
                         f"{tuple(t.shape)}")
    dense = s[3] == 1 and s[2] == K and (H == 1 or s[1] == K * K)
    if writable and not (dense and (s[0] >= H * K * K or t.shape[0] <= 1)):
        if t.shape[1:] != (H, K, K):
            raise ValueError(f"{name} must be [rows, {H}, {K}, {K}], got "
                             f"{tuple(t.shape)}")
        raise KDAUnsupportedError(
            op, f"{name} strides {s} are not dense, non-overlapping rows")
    return dense


def _check_recurrent_state(op: str, state: torch.Tensor, H: int, K: int,
                           dtype: torch.dtype) -> None:
    if state.dtype != _F32 and state.dtype != dtype:
        raise KDAUnsupportedError(
            op, f"initial_state dtype {state.dtype} (supported: float32 or "
            f"the activation dtype {dtype})")
    _check_state(op, "initial_state", state, H, K, writable=True)


def _check_xpu(op: str, q: torch.Tensor) -> None:
    # Last check, so the others report their reason on any device.
    if not q.is_xpu:
        raise KDAUnsupportedError(op, f"tensors are on {q.device}, not XPU")


def _not_a_tensor(op: str, e: AttributeError) -> TypeError:
    return TypeError(f"{op} expects tensor arguments: {e}")


# ---------------------------------------------------------------------------
# Argument normalization, only after every check has passed. Each helper
# returns its input when it already has the layout and dtype the ops need.
# ---------------------------------------------------------------------------


def _heads_dense(x: torch.Tensor, D: int) -> bool:
    s = x.stride()
    return len(s) < 2 or (s[-1] == 1 and (x.shape[-2] == 1 or s[-2] == D))


def _dense_heads(x: torch.Tensor, D: int) -> torch.Tensor:
    """Keep token-strided views; densify anything else."""
    return x if _heads_dense(x, D) else x.contiguous()


def _beta_dense(raw_beta: torch.Tensor) -> bool:
    return (raw_beta.ndim < 1 or raw_beta.shape[-1] == 1
            or raw_beta.stride(-1) == 1)


def _dense_beta(raw_beta: torch.Tensor) -> torch.Tensor:
    return raw_beta if _beta_dense(raw_beta) else raw_beta.contiguous()


def _is_f32(t: torch.Tensor) -> bool:
    return t.dtype == _F32 and t.is_contiguous()


def _f32(t: torch.Tensor) -> torch.Tensor:
    if t.dtype != _F32:
        t = t.to(_F32)
    return t if t.is_contiguous() else t.contiguous()


def _is_int32(t: torch.Tensor) -> bool:
    return t.dtype == _I32 and t.is_contiguous()


def _int32(name: str, t: torch.Tensor) -> torch.Tensor:
    dtype = t.dtype
    if dtype != _I32:
        if dtype != _I64:
            raise TypeError(f"{name} must be int32 or int64, got {dtype}")
        # Saturate on the device instead of wrapping, so an out-of-range
        # index stays out of range and the ops treat it as padding.
        t = t.clamp(_I32_MIN, _I32_MAX).to(_I32)
    return t if t.is_contiguous() else t.contiguous()


# The ops reject a written tensor that overlaps a read one, but only see the
# tensors they are given: an input replaced by a converted copy here would
# hide its overlap. So before converting anything, the originals of replaced
# inputs are checked against the written tensors with the ops' own rules
# (kda_validation.hpp) and messages, and nothing is written on a violation.
# Inputs passed through unchanged are left to the ops.


def _byte_span(t: torch.Tensor, skip_dim: int = -1) -> tuple[int, int]:
    low = high = 0
    for d, (n, st) in enumerate(zip(t.shape, t.stride())):
        if d == skip_dim:
            continue
        extent = (n - 1) * st
        if extent < 0:
            low += extent
        else:
            high += extent
    base, size = t.data_ptr(), t.element_size()
    return base + low * size, base + (high + 1) * size


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.numel() == 0 or b.numel() == 0:
        return False
    a0, a1 = _byte_span(a)
    b0, b1 = _byte_span(b)
    return a0 < b1 and b0 < a1


def _rows_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    """``_overlaps``, but token-major ``[1, T, ...]`` views sharing one byte
    row stride are compared row by row (``rows_overlap`` in C++)."""
    if not _overlaps(a, b):
        return False
    if (a.dim() < 2 or b.dim() < 2 or a.shape[0] != 1 or b.shape[0] != 1
            or a.shape[1] != b.shape[1] or a.shape[1] < 2):
        return True
    stride = a.stride(1) * a.element_size()
    if stride <= 0 or stride != b.stride(1) * b.element_size():
        return True
    a0, a1 = _byte_span(a, 1)
    b0, b1 = _byte_span(b, 1)
    len_a, len_b = a1 - a0, b1 - b0
    if len_a > stride or len_b > stride:
        return True
    shift, last = b0 - a0, a.shape[1] - 1
    for m in range((-shift - len_b) // stride, (len_a - shift) // stride + 1):
        offset = shift + m * stride
        if -last <= m <= last and -len_b < offset < len_a:
            return True
    return False


def _same_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (a.data_ptr() == b.data_ptr() and a.dtype == b.dtype
            and a.shape == b.shape and a.stride() == b.stride())


_OUT_ROWS = ("q", "k", "v", "raw_g", "raw_beta")


def _check_replaced(replaced: list, out: Optional[torch.Tensor],
                    written: tuple) -> None:
    """``replaced`` holds ``(name, original)`` of the inputs about to be
    converted, ``out`` the caller's output (None when allocated here) and
    ``written`` ``(name, tensor)`` of the other written tensors."""
    for name, t in replaced:
        if out is not None:
            if name in _OUT_ROWS:
                if (_rows_overlap(out, t)
                        and not (name == "v" and _same_view(out, t))):
                    raise RuntimeError(
                        "out must not overlap q, k, raw_g or raw_beta, and "
                        "may only alias v exactly")
            elif _overlaps(out, t):
                raise RuntimeError(f"out must not overlap {name}")
        for wname, w in written:
            if w is not None and _overlaps(w, t):
                raise RuntimeError(f"{wname} must not overlap {name}")


def _replaced_activations(K: int, raw_beta: torch.Tensor,
                          A_log: torch.Tensor, dt_bias: Optional[torch.Tensor],
                          **heads: torch.Tensor) -> list:
    replaced = [(n, x) for n, x in heads.items() if not _heads_dense(x, K)]
    if not _beta_dense(raw_beta):
        replaced.append(("raw_beta", raw_beta))
    if not _is_f32(A_log):
        replaced.append(("A_log", A_log))
    if dt_bias is not None and not _is_f32(dt_bias):
        replaced.append(("dt_bias", dt_bias))
    return replaced


def _replaced_indices(*named) -> list:
    return [(n, t) for n, t in named if t is not None and not _is_int32(t)]


def _writable_rows(t: torch.Tensor, T: int, H: int, K: int) -> bool:
    """Whether the ops can write ``[1, T, H, K]`` output rows into ``t``:
    dense heads and non-overlapping tokens, as ``_check_gate_and_out``
    requires of ``out``."""
    s = t.stride()
    return (len(s) == 4 and s[3] == 1 and (H == 1 or s[2] == K)
            and (T <= 1 or s[1] >= H * K))


def _empty_out(v: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(v, memory_format=torch.contiguous_format)


# `torch.arange(n)` for the packed decode's `cu_seqlens`: a view of a shared,
# immutable `arange` buffer per stream and power-of-two capacity (at least
# 64), so all batch sizes up to 8192 take 16K int32 elements per stream
# instead of one buffer per size. A buffer is filled on its stream ahead of
# every call on that stream that reads it; other streams get their own,
# since they would not wait for that fill. Buffers are only read by the ops
# and never freed or replaced, so the views graphs capture stay valid:
# `torch.xpu.graph` synchronizes the device before capturing, which completes
# every existing buffer, and none is cached while a graph is being captured
# (it would only be filled on replay). The views are cached too, so a call
# only does a dict lookup.
_ARANGE_BUFFERS: dict[tuple[object, int], torch.Tensor] = {}
_ARANGES: dict[tuple[object, int], torch.Tensor] = {}
_ARANGE_MIN_CAPACITY = 64
_is_capturing = getattr(torch.xpu, "is_current_stream_capturing",
                        lambda: False)
# (stream id, device index, device type) of the current stream, far cheaper
# than `torch.xpu.current_stream()`.
_current_stream = getattr(torch._C, "_xpu_getCurrentStream", None)


def _arange_int32(n: int, device: torch.device) -> torch.Tensor:
    if _current_stream is not None:
        stream_key = _current_stream(device.index)
    elif device.type == "xpu":
        stream_key = torch.xpu.current_stream(device)
    else:
        stream_key = None
    key = (stream_key, n)
    t = _ARANGES.get(key)
    if t is not None:
        return t
    capacity = max(_ARANGE_MIN_CAPACITY, 1 << max(n - 1, 0).bit_length())
    buffer = _ARANGE_BUFFERS.get((stream_key, capacity))
    if buffer is not None:
        t = _ARANGES[key] = buffer[:n]
        return t
    buffer = torch.arange(capacity, dtype=_I32, device=device)
    if device.type == "xpu":
        with torch.xpu.device(device):
            capturing = _is_capturing()
    else:
        capturing = _is_capturing()
    t = buffer[:n]
    if not capturing:
        _ARANGE_BUFFERS[(stream_key, capacity)] = buffer
        _ARANGES[key] = t
    return t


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
    Without ``out`` the output is written into ``v`` and ``v`` is returned,
    like the Triton function, whenever ``v`` has dense heads (any token
    stride); otherwise, e.g. for a broadcast ``v``, into a new tensor.
    ``checkpoint_state`` rows are written at ``checkpoint_offsets``. The
    Triton function ignores a ``checkpoint_state`` given without offsets, so
    that raises ``KDAUnsupportedError``; offsets without a
    ``checkpoint_state`` are invalid there as well and raise ``ValueError``.

    Only finite inputs have a defined result: a NaN or inf in an activation,
    gate or state may also reach the other tokens of its 16-token tile
    (FlashKDA's unit of work), and everything after it in its sequence and
    head, as in Triton's chunked kernels. States (initial and intermediate)
    must also stay below the largest finite bf16, about 3.39e38, in
    magnitude: FlashKDA reads the fp32 state through bf16 matrix operands,
    so larger finite values may overflow there (to inf, or NaN against a
    zero key). Saturating them in the kernel would make the prefill up to
    1.3x (softplus) and 3.8x (bounded gates) slower on B70. Like Triton's
    chunked kernels, which also materialize a chunk's total decay and the
    decayed queries in fp32/bf16, a state near that limit under a very
    strong decay may lose residuals below the fp32 range that a token by
    token recurrence would keep.
    """
    op = "chunk_kda_with_fused_gate"
    if kwargs:
        raise KDAUnsupportedError(op,
                                  f"unsupported arguments {sorted(kwargs)}")
    reason = _op_unavailable_reason("kda_prefill")
    if reason is not None:
        raise KDAUnsupportedError(op, reason)
    try:
        T, H, K = _check_qkv(op, q, k, v)
        dtype = q.dtype
        _check_gate_and_out(op, T, H, K, dtype, raw_g, raw_beta, lower_bound,
                            out)
        if cu_seqlens is None:
            raise KDAUnsupportedError(op, "needs varlen cu_seqlens")
        if cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 1:
            raise ValueError(
                "cu_seqlens must be a 1D tensor with at least one element, "
                f"got {tuple(cu_seqlens.shape)}")
        _ = (cu_seqlens.dtype, A_log.dtype)
        if g_bias is not None:
            _ = g_bias.dtype
        if checkpoint_offsets is not None:
            _ = checkpoint_offsets.dtype
        if checkpoint_state is None and checkpoint_offsets is not None:
            raise ValueError("checkpoint_offsets needs checkpoint_state")
        if checkpoint_state is not None and checkpoint_offsets is None:
            raise KDAUnsupportedError(
                op, "checkpoint_state without checkpoint_offsets")
        initial_dense = True
        if initial_state is not None:
            if initial_state.dtype not in _FLOAT_DTYPES:
                raise KDAUnsupportedError(
                    op, f"initial_state dtype {initial_state.dtype}")
            initial_dense = _check_state(op,
                                         "initial_state",
                                         initial_state,
                                         H,
                                         K,
                                         writable=False)
        if checkpoint_state is not None:
            if checkpoint_state.dtype not in _FLOAT_DTYPES:
                raise KDAUnsupportedError(
                    op, f"checkpoint_state dtype {checkpoint_state.dtype}")
            _check_state(op,
                         "checkpoint_state",
                         checkpoint_state,
                         H,
                         K,
                         writable=True)
        _check_xpu(op, q)
    except AttributeError as e:
        raise _not_a_tensor(op, e) from e

    # Like Triton, write the output into v when its layout allows.
    if out is None and _writable_rows(v, T, H, K):
        out = v
    replaced = _replaced_activations(K, raw_beta, A_log, g_bias, q=q, k=k,
                                     v=v, raw_g=raw_g)
    replaced += _replaced_indices(("cu_seqlens", cu_seqlens),
                                  ("checkpoint_offsets", checkpoint_offsets))
    if not initial_dense:
        replaced.append(("initial_state", initial_state))
    if replaced:
        _check_replaced(replaced, out,
                        (("checkpoint_state", checkpoint_state), ))

    cu_seqlens = _int32("cu_seqlens", cu_seqlens)
    if checkpoint_offsets is not None:
        checkpoint_offsets = _int32("checkpoint_offsets", checkpoint_offsets)
    if out is None:
        out = _empty_out(v)
    if not initial_dense:
        initial_state = initial_state.contiguous()
    final_state = (q.new_empty(
        (cu_seqlens.shape[0] - 1, H, K,
         K), dtype=_F32) if output_final_state else None)
    torch.ops._xpu_C.kda_prefill(
        out,
        _dense_heads(q, K),
        _dense_heads(k, K),
        _dense_heads(v, K),
        _dense_heads(raw_g, K),
        _dense_beta(raw_beta),
        _f32(A_log),
        None if g_bias is None else _f32(g_bias),
        K**-0.5 if scale is None else scale,
        lower_bound,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        initial_state,
        final_state,
        checkpoint_state,
        checkpoint_offsets,
    )
    return out, final_state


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
    K: int,
) -> None:
    torch.ops._xpu_C.kda_recurrent(
        out,
        _dense_heads(q, K),
        _dense_heads(k, K),
        _dense_heads(v, K),
        _dense_heads(raw_g, K),
        _dense_beta(raw_beta),
        _f32(A_log),
        None if dt_bias is None else _f32(dt_bias),
        scale,
        lower_bound,
        True,
        state,
        cu_seqlens,
        state_indices,
        num_accepted_tokens,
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
    Slots at or below 0 or past the pool, spec columns past the row and
    negative ``num_accepted_tokens`` are padding: nothing is read or written
    for that sequence but a zero first output token.

    The slots must be distinct across sequences and spec columns (padding
    may repeat): sequences run concurrently, so a slot shared between them
    is a data race. Like Triton, this is the caller's invariant and is not
    checked.

    Returns ``(out, initial_state)``.
    """
    op = "fused_recurrent_kda"
    if fuse_gate is False:
        raise KDAUnsupportedError(
            op, "fuse_gate=False (the op always fuses "
            "the gate)")
    reason = _op_unavailable_reason("kda_recurrent")
    if reason is not None:
        raise KDAUnsupportedError(op, reason)
    try:
        T, H, K = _check_qkv(op, q, k, v)
        dtype = q.dtype
        _check_gate_and_out(op, T, H, K, dtype, raw_g, raw_beta, lower_bound,
                            out)
        if cu_seqlens is None:
            raise KDAUnsupportedError(op, "needs varlen cu_seqlens")
        _ = (cu_seqlens.dtype, ssm_state_indices.dtype, A_log.dtype)
        if num_accepted_tokens is not None:
            _ = num_accepted_tokens.dtype
        if dt_bias is not None:
            _ = dt_bias.dtype
        _check_recurrent_state(op, initial_state, H, K, dtype)
        _check_xpu(op, q)
    except AttributeError as e:
        raise _not_a_tensor(op, e) from e

    replaced = _replaced_activations(K, raw_beta, A_log, dt_bias, q=q, k=k,
                                     v=v, raw_g=raw_g)
    replaced += _replaced_indices(("cu_seqlens", cu_seqlens),
                                  ("ssm_state_indices", ssm_state_indices),
                                  ("num_accepted_tokens", num_accepted_tokens))
    if replaced:
        _check_replaced(replaced, out, (("state", initial_state), ))

    cu_seqlens = _int32("cu_seqlens", cu_seqlens)
    ssm_state_indices = _int32("ssm_state_indices", ssm_state_indices)
    if num_accepted_tokens is not None:
        num_accepted_tokens = _int32("num_accepted_tokens",
                                     num_accepted_tokens)
    if out is None:
        out = _empty_out(v)
    _launch_recurrent(out, q, k, v, raw_g, raw_beta, A_log, dt_bias, K**-0.5,
                      lower_bound, initial_state, cu_seqlens,
                      ssm_state_indices, num_accepted_tokens, K)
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
    As in ``fused_recurrent_kda``, the slots must be distinct across the
    batch (padding slots at or below 0 may repeat); this is not checked.

    Returns ``(out [1, B, H, V], initial_state)``.
    """
    op = "fused_recurrent_kda_packed_decode"
    reason = _op_unavailable_reason("kda_recurrent")
    if reason is not None:
        raise KDAUnsupportedError(op, reason)
    try:
        state_shape = initial_state.shape
        if len(state_shape) != 4:
            raise ValueError("initial_state must be [slots, H, V, K], got "
                             f"{tuple(state_shape)}")
        _, H, V, K = state_shape
        shape = mixed_qkv.shape
        if len(shape) != 2 or shape[1] != 2 * H * K + H * V:
            raise ValueError(
                f"mixed_qkv must be [B, {2 * H * K + H * V}], got shape "
                f"{tuple(shape)}")
        B = shape[0]
        if state_indices.ndim != 1 or state_indices.shape[0] != B:
            raise ValueError(f"state_indices must be [{B}], got "
                             f"{tuple(state_indices.shape)}")
        if K != V:
            raise KDAUnsupportedError(op, f"non-square heads K={K}, V={V}")
        _ = (A_log.dtype, dt_bias.dtype, state_indices.dtype)
        dtype = mixed_qkv.dtype
        _check_gate_and_out(op, B, H, K, dtype, raw_g, raw_beta, lower_bound,
                            out)
        _check_recurrent_state(op, initial_state, H, K, dtype)
        _check_xpu(op, mixed_qkv)
    except AttributeError as e:
        raise _not_a_tensor(op, e) from e

    # The token-strided q/k/v views of the packed rows are never densified,
    # so only the packed rows themselves can be replaced.
    replaced = _replaced_activations(K, raw_beta, A_log, dt_bias,
                                     raw_g=raw_g)
    replaced += _replaced_indices(("ssm_state_indices", state_indices))
    if mixed_qkv.stride(-1) != 1:
        replaced += zip(("q", "k", "v"),
                        mixed_qkv.unflatten(1, (3, H, K))[None].unbind(2))
    if replaced:
        _check_replaced(replaced, out, (("state", initial_state), ))

    state_indices = _int32("state_indices", state_indices)
    if mixed_qkv.stride(-1) != 1:
        mixed_qkv = mixed_qkv.contiguous()
    # Token-strided views of the packed rows.
    q, k, v = mixed_qkv.view(1, B, 3, H, K).unbind(2)
    if out is None:
        out = _empty_out(v)
    _launch_recurrent(out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                      K**-0.5 if scale is None else scale,
                      lower_bound, initial_state,
                      _arange_int32(B + 1,
                                    mixed_qkv.device), state_indices, None, K)
    return out, initial_state
