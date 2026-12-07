# SPDX-License-Identifier: Apache-2.0
import functools
import os
from typing import Callable, Optional

import torch

try:
    from . import _C  # noqa: F401
    from . import _moe_C  # noqa: F401
    from . import _xpu_C  # noqa: F401
    FUSEDMOE_UNAVAILABLE_REASON = None
    FUSEDMOE_AVAILABLE = True
except ImportError as e:
    FUSEDMOE_UNAVAILABLE_REASON = str(e)
    FUSEDMOE_AVAILABLE = False

from .moe_utils import (canonical_activation, dequant_fp8_block_act,
                        dequant_mxfp8, fused_act_quant_applies_swiglu_limit,
                        fused_act_quant_xpu, moe_activation_op,
                        mxfp_scale_padded_rows, quant_act_xpu, ref_fused_moe)

REF_FUSED_MOE_ENV = "VLLM_XPU_FUSED_MOE_USE_REF"
USE_MXFP4_FP8_ENV = "VLLM_XPU_FUSED_MOE_USE_MXFP4_FP8"
# MXFP8 / block-FP8 use the native grouped-GEMM path by default.
NATIVE_MXFP8_ENV = "VLLM_XPU_FUSED_MOE_NATIVE_MXFP8"
NATIVE_BLOCK_FP8_ENV = "VLLM_XPU_FUSED_MOE_NATIVE_BLOCK_FP8"
# Fused gate/up (gemm1 + activation in one Xe3 kernel) is enabled by default;
USE_GATE_UP_ENV = "VLLM_XPU_FUSED_MOE_USE_GATE_UP"
# MXFP4 fused gate/up also quantizes its output for gemm2 in the epilogue
# (no bf16 intermediate, no separate quant kernel). On by default; set to 0 to
# run the bf16 fused gate/up + per_token_group_quant_mxfp4 path instead.
GATE_UP_QUANT_ENV = "VLLM_XPU_FUSED_MOE_GATE_UP_QUANT"
# Smallest input token count (num_rows, pre-routing) for which the fused
# gate/up path is taken; smaller launches are decode-sized and fall back to the
# non-fused gemm1 + activation (see the gate in _apply_kernel). Overridable via
# env for tuning.
GATE_UP_MIN_ROWS_ENV = "VLLM_XPU_FUSED_MOE_GATE_UP_MIN_ROWS"
try:
    GATE_UP_MIN_ROWS = int(os.environ.get(GATE_UP_MIN_ROWS_ENV, "1024"))
except ValueError:
    GATE_UP_MIN_ROWS = 1024
SCHEDULER_ENV = "VLLM_XPU_FUSED_MOE_SCHEDULER"
SCHEDULERS = ("default", "static", "dynamic")

# MoEActivationKind enum values, mirroring
# csrc/xpu/grouped_gemm/xe_3/runner/greedy_dispatch.hpp.
_GATE_UP_ACTIVATIONS = {
    "silu": 0,
    "gelu": 1,
    "gelu_tanh": 2,
    "swigluoai": 3,
    "relu2_no_mul": 4,
    "swiglustep": 5,
}

def _is_env_enabled(env_name: str, default: str = "0") -> bool:
    value = os.environ.get(env_name, default).strip().upper()
    return value in ("1", "ON", "TRUE", "YES", "Y")


def _get_grouped_gemm_scheduler() -> str:
    """Tile handout for the Xe3 grouped GEMM, named by env var.

    VLLM_XPU_FUSED_MOE_SCHEDULER takes the op's three names. Unset gives
    "default", the kernel's per-shape dispatch and the only one meant for
    serving; "static" and "dynamic" pin one schedule for debugging.
    """
    raw = os.environ.get(SCHEDULER_ENV, "").strip().lower()
    if not raw:
        return "default"
    if raw in SCHEDULERS:
        return raw
    # A silent fallback would run a schedule nobody asked for, and the only
    # symptom is the performance difference being measured.
    raise ValueError(
        f"{SCHEDULER_ENV}={os.environ[SCHEDULER_ENV]!r} is not a tile "
        f"schedule. Use one of {', '.join(SCHEDULERS)}, or leave it unset to "
        f"get 'default'.")


def _env_native_default_on(env_name: str) -> bool:
    """True unless env is explicitly set to a falsy value (default native)."""
    return os.environ.get(env_name, "1").strip().upper() not in (
        "0", "OFF", "FALSE", "NO", "N")


def _should_use_ref_fused_moe(is_mxfp8: bool, is_block_fp8: bool) -> bool:
    """Return True when the slow Python ref path must be used.

    MXFP8 and block-FP8 run on the native grouped GEMM by default; the env
    toggles exist to fall back to the reference implementation when debugging.
    """
    if _is_env_enabled(REF_FUSED_MOE_ENV):
        return True
    if is_mxfp8 and not _env_native_default_on(NATIVE_MXFP8_ENV):
        return True
    return (is_block_fp8
            and not _env_native_default_on(NATIVE_BLOCK_FP8_ENV))


def _gate_up_activation_id(activation: str):
    """MoEActivationKind id for `activation`, or None if the fused gate/up
    kernel does not implement it. relu2_no_mul is excluded in phase 1 (it
    doubles the inter width and needs a second output)."""
    if activation == "relu2_no_mul":
        return None
    return _GATE_UP_ACTIVATIONS.get(activation)


# Python recipe name (see _get_recipe) -> the kernel dtype string the C++
# cutlass_grouped_gemm_gate_up_supported op reports. int4 has no fused kernel.
_GATE_UP_RECIPE_DTYPE = {
    "bf16": "bf16",
    "fp16": "fp16",
    "mxfp8": "mxfp8",
    "mxfp4": "mxfp4",
    "mxfp4_fp8": "w4a8",
    "fp8block": "fp8_block",
    "fp8": "fp8_tensor",
}


@functools.lru_cache(maxsize=1)
def _gate_up_built_set() -> frozenset:
    """The (dtype_str, activation_id, clamp_bool) triples this build compiled
    its fused gate/up kernels for, parsed from the C++ op. Empty when the op is
    absent or the build compiled no fused kernels, which makes every
    _gate_up_kernel_built() query False so callers fall back to the non-fused
    path. Cached: the built set is fixed for the process."""
    op = getattr(torch.ops._xpu_C, "cutlass_grouped_gemm_gate_up_supported",
                 None)
    if op is None:
        return frozenset()
    try:
        raw = op()
    except Exception:
        return frozenset()
    out = set()
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        dtype, act, clamp = entry.split(":")
        out.add((dtype, int(act), bool(int(clamp))))
    return frozenset(out)


def _gate_up_kernel_built(recipe: str, activation_id: Optional[int],
                          clamp: bool) -> bool:
    """Whether this build compiled the fused gate/up kernel for the given
    (recipe, activation, clamp). Used to fall back to the non-fused path for
    triples trimmed out of the kernel_configs whitelist, without a runtime
    crash."""
    if activation_id is None:
        return False
    dtype = _GATE_UP_RECIPE_DTYPE.get(recipe)
    if dtype is None:
        return False
    return (dtype, activation_id, bool(clamp)) in _gate_up_built_set()


def _get_recipe(is_fp8, is_mxfp8, is_mxfp4, is_int4, is_block_fp8):
    if is_mxfp8:
        return "mxfp8"
    elif is_block_fp8:
        return "fp8block"
    elif is_mxfp4:
        return "mxfp4_fp8" if _is_env_enabled(USE_MXFP4_FP8_ENV) else "mxfp4"
    elif is_int4:
        return "int4"
    elif is_fp8:
        return "fp8"
    else:
        return "bf16"


def _get_weights_dtype(weight, scales):
    """Infer the quantization recipe flags from the weight/scale dtypes."""
    weight_dtype = weight.dtype
    is_fp8 = weight_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    is_int4 = weight_dtype in (torch.uint8, torch.int8)
    is_mxfp4 = weight_dtype == torch.float4_e2m1fn_x2
    is_mxfp8 = (is_fp8 and scales is not None
                and scales.dtype in (torch.uint8, torch.float8_e8m0fnu))
    is_block_fp8 = (is_fp8 and scales is not None
                    and scales.dtype == torch.float32 and scales.ndim == 3)
    is_int4 = is_int4 and scales is not None
    is_fp8 = is_fp8 and not is_mxfp8 and not is_block_fp8

    return is_fp8, is_int4, is_mxfp4, is_mxfp8, is_block_fp8


def _is_packed_4bit(weight):
    return weight.dtype in (torch.uint8, torch.int8, torch.float4_e2m1fn_x2)


def _uses_xe2_grouped_gemm(weight):
    """Mirrors the routing in csrc/xpu/grouped_gemm/grouped_gemm_interface.cpp.

    BMG / PVC / LNL and the XE3 client parts run the xe_2 kernel; only CRI and
    NVL-P run the xe_3 one. FORCE_XE3P_KERNEL also selects xe_3 layouts and
    preserves block-scaled activations for the forced Xe3 path.
    """
    if _is_env_enabled("FORCE_XE3P_KERNEL"):
        return False
    device_index = -1 if weight.device.index is None else weight.device.index
    return bool(torch.ops._xpu_C.is_xe2_arch(device_index)
                or torch.ops._xpu_C.is_xe3_arch(device_index))


def _to_n_major(scales):
    """Relayout an [E, N, G] scale surface so that N is the dense extent."""
    return scales.transpose(-1, -2).contiguous().transpose(-1, -2)


def _to_xe2_layout(weight, scales):
    """Checkpoint layout -> what csrc/xpu/grouped_gemm/xe_2 indexes.

    4-bit weights stay packed as [E, N, K // 2] alongside their [E, N,
    K // group] scales; every wider dtype is read as a contiguous [E, K, N]
    buffer. mx block scales are taken as loaded (the kernel normalizes either
    orientation on the host), but block-fp8 scales have to be K-major.
    """
    if _is_packed_4bit(weight):
        return weight.contiguous(), scales
    if scales is not None and scales.ndim == 3 \
            and scales.dtype == torch.float32:
        # Block-FP8: [E, ceil(N/128), ceil(K/128)] -> [E, K/128, N/128].
        scales = scales.transpose(-1, -2).contiguous()
    return weight.transpose(-1, -2).contiguous(), scales


def _to_xe3_layout(weight, scales):
    """Checkpoint layout -> what csrc/xpu/grouped_gemm/xe_3 indexes.

    Weights follow the same rule as XE2, but the mx block scales have to be
    e8m0 and dense along N. Block-fp8 ([E, ceil(N/128), ceil(K/128)] fp32) and
    per-tensor scales are already in the expected layout.
    """
    if _is_packed_4bit(weight):
        weight = weight.contiguous()
    else:
        weight = weight.transpose(-1, -2).contiguous()
    if scales is not None and scales.ndim == 3 \
            and scales.dtype in (torch.uint8, torch.float8_e8m0fnu):
        if scales.dtype == torch.uint8:
            scales = scales.view(torch.float8_e8m0fnu)
        scales = _to_n_major(scales)
    return weight, scales


# Xe3 grouped GEMM kernel dtype of each recipe (see _get_recipe); int4 has no
# Xe3 kernel.
_XE3_RECIPE_DTYPES = {
    "fp8": "fp8_tensor",
    "fp8block": "fp8_block",
    "mxfp8": "mxfp8",
    "mxfp4": "mxfp4",
    "mxfp4_fp8": "w4a8",
}


def xe3_grouped_gemm_dtype(input_A, input_A_scale, input_B) -> str:
    """The Xe3 grouped GEMM kernel a call runs, named as
    xe3_grouped_gemm_b_prepack_group takes it. Mirrors the dispatch in
    csrc/xpu/grouped_gemm/xe_3/grouped_gemm.hpp."""
    a_dtype = input_A.dtype
    if a_dtype == torch.bfloat16:
        return "bf16"
    if a_dtype == torch.float16:
        return "fp16"
    if input_A_scale is not None \
            and input_A_scale.dtype == torch.float8_e8m0fnu:
        if a_dtype == torch.float4_e2m1fn_x2:
            return "mxfp4"
        if input_B.dtype == torch.float4_e2m1fn_x2:
            return "w4a8"
        return "mxfp8"
    if input_A_scale is not None and input_A_scale.dtype == torch.float32:
        return "fp8_tensor" if input_A_scale.numel() == 1 else "fp8_block"
    raise ValueError(f"no Xe3 grouped GEMM kernel for activation {a_dtype}")


def _place_e2m1_for_e4m3(packed):
    """W4A8's bit placement (SYCL-TLA Xe_Dequantize_B::place) on
    prepacked 4-bit weights, dword by dword.

    A dword holds K 0..7 of one N in nibbles 0..7, each e2m1 value s|e1 e0|m.
    K i < 4 moves to byte i bits {7: s, 4: e1, 3: e0, 2: m} and K 4 + i to
    byte i bits {5: s, 6: e1, 1: e0, 0: m}. The kernel then converts a 4-bit
    register into two e4m3 ones with masks and shifts, and each e4m3 image
    reads as exactly v * 2^-6; the kernel scales its accumulator by 2^6.
    """
    raw = packed.view(torch.uint8)
    nibbles = torch.stack((raw & 0xF, raw >> 4), dim=-1).view(-1, 8)
    lo, hi = nibbles[:, :4], nibbles[:, 4:]
    placed = (((lo & 0x8) << 4) | ((lo & 0x7) << 2) | ((hi & 0x8) << 2)
              | ((hi & 0x4) << 4) | (hi & 0x3))
    return placed.contiguous().view(raw.shape).view(packed.dtype)


def xe3_grouped_gemm_b_prepack_group(dtype: str) -> int:
    """K atoms per prepack group the Xe3 grouped GEMM expects for `dtype`'s
    weights, 0 when it reads them unpacked."""
    return int(torch.ops._xpu_C.xe3_grouped_gemm_b_prepack_group(dtype))


def prepack_xe3_grouped_gemm_weight(weight,
                                    dtype: str,
                                    group: Optional[int] = None):
    """Prepacks Xe3 grouped GEMM weights into the DPAS B register image.

    The Xe3 kernel then loads B straight into its MMA fragment with plain 2D
    block loads, without the VNNI / transpose load and the register reorder.
    A dword holds 32 / bits consecutive K of one N (the VNNI order, lowest K
    in the lowest bits), a DPAS atom spans kKAtom = 256 / bits K, and per
    expert the dwords are laid out [K / (G * kKAtom)][N / 16][G][8][16], with
    G the dtype's atom group.

    `weight` is in the layout the kernel takes unpacked (see _to_xe3_layout):
    4-bit [E, N, K // 2] contiguous, otherwise [E, K, N] contiguous or its
    [E, N, K] transposed view. The result has the same dtype and layout. A K
    that is not a whole prepack group (K % (G * kKAtom), e.g. K=176 bf16 or
    K=160 mxfp4) is zero-padded up to one, so the result's K extent can exceed
    K; the kernel still takes the true K and reads the zero rows only against
    A's zero-filled K tail. Returns `weight` itself when the kernel reads
    `dtype` unpacked. `group` overrides the atom group the build expects, for
    layout tests only.

    "w4a8" weights take the 4-bit image plus a bit placement inside each
    dword (see _place_e2m1_for_e4m3), which the W4A8 kernel's in-register
    e2m1 -> e4m3 conversion expects.
    """
    if group is None:
        group = xe3_grouped_gemm_b_prepack_group(dtype)
    if group == 0:
        return weight
    num_experts = weight.shape[0]
    if _is_packed_4bit(weight):
        if not weight.is_contiguous():
            raise ValueError("4-bit weights must be a contiguous [E, N, K/2]")
        n, k = weight.shape[1], 2 * weight.shape[2]
        k_group = 64 * group
        if n % 16:
            raise ValueError(f"prepacked {dtype} weights need N % 16 == 0, "
                             f"got N={n}")
        if k % k_group:
            weight = torch.nn.functional.pad(
                weight.view(torch.uint8),
                (0, (k_group - k % k_group) // 2)).view(weight.dtype)
            k = 2 * weight.shape[2]
        # A K-dense dword already is 8 consecutive K of one N, so this is a
        # pure dword permutation.
        dwords = weight.view(torch.uint8).view(torch.int32)
        packed = dwords.view(num_experts, n // 16, 16, k // k_group, group,
                             8).permute(0, 3, 1, 4, 5, 2).contiguous()
        packed = packed.view(torch.uint8).view(weight.shape).view(weight.dtype)
        return _place_e2m1_for_e4m3(packed) if dtype == "w4a8" else packed

    transposed = not weight.is_contiguous()
    kn = weight.transpose(1, 2) if transposed else weight
    if not kn.is_contiguous():
        raise ValueError("weights must be dense along N: a contiguous "
                         "[E, K, N] or its [E, N, K] transposed view")
    k, n = kn.shape[1], kn.shape[2]
    pack = 4 // kn.element_size()
    k_group = 8 * pack * group
    if n % 16:
        raise ValueError(f"prepacked {dtype} weights need N % 16 == 0, "
                         f"got N={n}")
    if k % k_group:
        # Zero K rows past K; bytes, so fp8 pads with +0 too.
        word0 = torch.uint8 if kn.element_size() == 1 else torch.int16
        kn = torch.nn.functional.pad(
            kn.view(word0), (0, 0, 0, k_group - k % k_group)).view(kn.dtype)
        k = kn.shape[1]
    word = torch.uint8 if kn.element_size() == 1 else torch.int16
    packed = kn.view(word).view(num_experts, k // k_group, group, 8, pack,
                                n // 16, 16).permute(0, 1, 5, 2, 3, 6,
                                                     4).contiguous()
    packed = packed.view(kn.shape).view(weight.dtype)
    return packed.transpose(1, 2) if transposed else packed


def _set_weight_data(weight, data):
    """Point `weight` at its kernel-layout `data`.

    A same-shape, contiguous result is copied into `weight`'s own storage, so
    a tensor `weight` views (vLLM passes fp4 dtype views of its MXFP4
    parameters) sees it and the old image is not kept alive next to it.
    """
    if (data is not weight and data.shape == weight.shape
            and data.dtype == weight.dtype and data.is_contiguous()
            and weight.is_contiguous()
            and data.data_ptr() != weight.data_ptr()):
        with torch.no_grad():
            weight.copy_(data)
    else:
        weight.data = data


# Max rows for the remap-written plan (mirror of greedy::kNoPlanMinRows).
_REMAP_PLAN_MAX_ROWS = 12


def _shares_decode_plan(total_rows, num_experts, num_tokens):
    """Mirror of grouped_gemm::shares_decode_plan."""
    return (0 < total_rows < num_experts * 128
            and (total_rows <= 128 or 0 < num_tokens <= 128))


def cutlass_grouped_gemm(input_A, input_A_scale, input_B, input_B_scale, bias,
                         output, expert_token_count, n, k, num_experts,
                         scheduler=None, num_tokens=0, b_prepacked=False,
                         w2=False, expert_plan=None, expert_plan_ready=False):
    num_rows_per_expert = torch.tensor(expert_token_count,
                                        dtype=torch.int32,
                                        device="xpu")
    # w2: the down-projection entry.
    gemm = (torch.ops._xpu_C.cutlass_grouped_gemm_w2_interface
            if w2 else torch.ops._xpu_C.cutlass_grouped_gemm_interface)
    gemm(
        ptr_A=input_A,
        ptr_A_scale=input_A_scale,
        ptr_B=input_B,
        ptr_B_scale=input_B_scale,
        ptr_bias=bias,
        ptr_D=output,
        rows_per_expert=num_rows_per_expert,
        N=n,
        K=k,
        num_experts=num_experts,
        scheduler=(scheduler
                   if scheduler is not None else _get_grouped_gemm_scheduler()),
        num_tokens=num_tokens,
        b_prepacked=b_prepacked,
        expert_plan=expert_plan,
        expert_plan_ready=expert_plan_ready)


def cutlass_grouped_gemm_xe2(input_A, input_B, scales, bias, output,
                             num_rows_per_expert, n, k, num_experts):
    torch.ops._xpu_C.cutlass_grouped_gemm_interface(
        ptr_A=input_A,
        ptr_A_scale=None,
        ptr_B=input_B,
        ptr_B_scale=scales,
        ptr_bias=bias,
        ptr_D=output,
        rows_per_expert=num_rows_per_expert,
        N=n,
        K=k,
        num_experts=num_experts,
        scheduler=_get_grouped_gemm_scheduler())


def ceilDiv(a, b):
    return (a + b - 1) // b


def compute_num_tokens_per_block(num_tokens, num_experts_per_node):
    for num_tokens_per_block in [32, 64, 128, 256, 512, 1024]:
        num_blocks_per_seq = ceilDiv(num_tokens, num_tokens_per_block)
        if num_blocks_per_seq * num_experts_per_node <= num_tokens_per_block:
            return num_tokens_per_block
    return 1024


def fused_moe_activation(act_output, gemm1_output, activation):
    moe_activation_op(activation)(act_output, gemm1_output)

def implement_zp(qweight):
    # change u4 to s4 to avoid zero point in gemm kernel
    # only support default zero point now
    assert qweight.dtype == torch.uint8, "Input tensor must be uint8"

    high_u4 = (qweight >> 4) & 0x0F
    low_u4 = qweight & 0x0F

    high_s8 = high_u4.to(torch.int8)
    low_s8 = low_u4.to(torch.int8)

    high_s8 = high_s8 - 8
    low_s8 = low_s8 - 8

    def pack_compact(a, b):

        def process_number(x):
            sign = (x < 0).to(torch.uint8)
            abs_low3 = (x.view(torch.uint8) & 0x7).to(torch.uint8)
            return (sign << 3) | abs_low3

        packed_a = process_number(a)
        packed_b = process_number(b)

        return (packed_a << 4) | packed_b

    result = pack_compact(high_s8, low_s8)

    return result

class XpuFusedMoe:
    def __init__(
        self,
        w13,
        w13_scales,
        w13_bias,
        w2,
        w2_scales,
        w2_bias,
        n_experts_per_token,
        activation,
        num_experts,
        ep_rank=0,
        ep_size=1,
        expert_map=None,
        is_fp8=None,
        is_int4=None,
        is_mxfp4=None,
        is_mxfp8=None,
        is_block_fp8=None,
        gemm1_clamp_limit: Optional[float] = None,
        activation_situ_beta: Optional[float] = None,
        activation_situ_linear_beta: Optional[float] = None,
    ):
        # Infer the quantization recipe from the weight/scale dtypes. Explicit
        # is_* arguments (used by the XE3 tests) still take precedence.
        (d_fp8, d_int4, d_mxfp4, d_mxfp8,
         d_block_fp8) = _get_weights_dtype(w13, w13_scales)
        is_fp8 = d_fp8 if is_fp8 is None else is_fp8
        is_int4 = d_int4 if is_int4 is None else is_int4
        is_mxfp4 = d_mxfp4 if is_mxfp4 is None else is_mxfp4
        is_mxfp8 = d_mxfp8 if is_mxfp8 is None else is_mxfp8
        is_block_fp8 = d_block_fp8 if is_block_fp8 is None else is_block_fp8

        self._use_ref = _should_use_ref_fused_moe(is_mxfp8, is_block_fp8)
        # Only the xe_3 grouped GEMM consumes block-scaled activations; xe_2
        # takes high-precision A, so its activation scales are folded in on
        # the Python side below.
        self._uses_xe2 = _uses_xe2_grouped_gemm(w13)

        self.b_prepacked = getattr(w13, "xpu_b_prepacked", False)

        self.w13 = w13
        self.w2 = w2

        if not is_fp8 \
            and not is_int4 \
            and not is_mxfp4 \
            and not is_block_fp8 \
            and not is_mxfp8:
            self.gemm1_wei_scales = None
            self.gemm2_wei_scales = None
        else:
            self.gemm1_wei_scales = w13_scales
            self.gemm2_wei_scales = w2_scales

        self.w13_bias = w13_bias
        self.w2_bias = w2_bias

        self.n_experts_per_token = n_experts_per_token
        self.activation = activation
        self.activation_situ_beta = activation_situ_beta
        self.activation_situ_linear_beta = activation_situ_linear_beta
        # Resolve aliases once so the activation-specific branches agree with
        # the op moe_activation_op() picks.
        act_name = canonical_activation(self.activation)
        if act_name == "situ":
            import math

            if self.activation_situ_beta is None:
                raise ValueError("SITU requires activation_situ_beta")
            if not math.isfinite(self.activation_situ_beta):
                raise ValueError("SITU activation_situ_beta must be finite")
            if self.activation_situ_beta <= 0:
                raise ValueError("SITU activation_situ_beta must be positive")
        self.inter_size_scale = 2 if act_name == "relu2_no_mul" else 1
        self.num_experts = num_experts
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.is_fp8 = is_fp8
        self.is_int4 = is_int4
        self.is_mxfp4 = is_mxfp4
        self.is_mxfp8 = is_mxfp8
        self.is_block_fp8 = is_block_fp8
        self.gemm1_clamp_limit = gemm1_clamp_limit
        self.recipe = _get_recipe(is_fp8, is_mxfp8, is_mxfp4, is_int4,
                                   is_block_fp8)
        self.act_func = moe_activation_op(
            self.activation,
            situ_beta=self.activation_situ_beta,
            situ_linear_beta=(-1.0 if self.activation_situ_linear_beta is None
                              else self.activation_situ_linear_beta))

        # Fused gate/up (gemm1 + activation in one Xe3 kernel). Phase 1:
        # unquantized BF16/FP16 only, on Xe3, for activations the kernel
        # implements. Gated by VLLM_XPU_FUSED_MOE_USE_GATE_UP.
        self._gate_up_activation_id = _gate_up_activation_id(act_name)
        # Whether a swiglu/oai clamp limit applies to this layer. Must match the
        # runtime decision in apply() (clamp on iff gemm1_clamp_limit > 0) since
        # clamp is now a compile-time kernel axis.
        self._gate_up_clamp = (self.gemm1_clamp_limit is not None
                               and self.gemm1_clamp_limit > 0)
        # Recipes the fused gate/up kernel implements. "bf16" unquantized;
        # "mxfp8"/"mxfp4"/"mxfp4_fp8"(W4A8) e8m0 block scales; "fp8block"
        # 128x128 block scales; "fp8" per-tensor. The exact (recipe,
        # activation, clamp) kernel must also be present in this build's
        # kernel_configs whitelist; otherwise fall back to the non-fused path
        # rather than hit the C++ "kernel was not built" check
        # (_gate_up_kernel_built queries the supported op).
        self._use_gate_up = (
            not self._use_ref
            and _is_env_enabled(USE_GATE_UP_ENV, default="1")
            and self.recipe in ("bf16", "mxfp8", "mxfp4", "mxfp4_fp8",
                                 "fp8block", "fp8")
            and self._gate_up_activation_id is not None
            and _gate_up_kernel_built(self.recipe,
                                      self._gate_up_activation_id,
                                      self._gate_up_clamp)
            and not self._uses_xe2)
        self._gate_up_quant = (self._use_gate_up
                               and self.recipe in ("mxfp4", "mxfp8",
                                                   "mxfp4_fp8")
                               and _is_env_enabled(GATE_UP_QUANT_ENV,
                                                   default="1"))
        self._update_inter_size()

        self.expert_map = expert_map
        if self.expert_map is None and self.ep_size > 1:
            self.expert_map = torch.empty((self.num_experts * self.ep_size),
                                    dtype=torch.int32,
                                    device=w13.device)
            torch.ops._moe_C.init_expert_map(
                self.expert_map,
                self.num_experts,
                self.ep_rank,
                self.ep_size)

        if self.expert_map is not None:
            self.total_experts_num = self.expert_map.shape[0]
        else:
            self.total_experts_num = self.num_experts * self.ep_size
        self.local_experts_num = self.num_experts
        self.scheduler=_get_grouped_gemm_scheduler()

    def _update_inter_size(self) -> None:
        # 4bits support [E, N, K]
        # other types [E, K, N]
        if self._use_ref or self.is_int4 or self.is_mxfp4:
            self.inter_size = self.w13.shape[-2] // 2
        else:
            self.inter_size = self.w13.shape[-1] // 2
        # MXFP4 SiLU without clamp: the general kernel quantizes its output
        # too (kGateUpQuantReg, xe_moe_gate_up_greedy.hpp).
        self._gate_up_quant_reg = (
            self._gate_up_quant and self.recipe == "mxfp4"
            and canonical_activation(self.activation) == "silu"
            and not self._gate_up_clamp
            and self.inter_size % 32 == 0 and self.inter_size > 128)

    def prepack_weights(self) -> None:
        """Convert weights and scales in place from checkpoint layout to the
        device's grouped GEMM layout.

        Weights and scales are expected in the layout vLLM loads them in --
        ``[E, N, K]`` with ``K`` packed for 4-bit, plus ``[E, N, K // group]``
        scales -- and are rewritten in place into whatever this device's
        grouped GEMM indexes. ``ref_fused_moe`` consumes the loaded layout
        directly, so this is a no-op when ``self._use_ref`` is True.
        """
        if not self._use_ref and not hasattr(self.w13, "xpu_fused_moe"):
            if self.is_int4:
                # change u4 to s4 to avoid zero point in gemm kernel
                # The buffer must be int8: the grouped GEMM detects packed
                # int4 weights via `B_dtype == at::kChar` (see
                # csrc/xpu/grouped_gemm/xe_2/grouped_gemm_xe2_interface.hpp),
                # and only then reads them as [E, N, K // 2].
                w13_tmp = torch.empty_like(self.w13, dtype=torch.int8)
                w2_tmp = torch.empty_like(self.w2, dtype=torch.int8)
                for i in range(self.num_experts):
                    w13_tmp[i] = implement_zp(self.w13[i])
                    w2_tmp[i] = implement_zp(self.w2[i])
                self.w13.data = w13_tmp.contiguous()
                self.w2.data = w2_tmp.contiguous()

            to_kernel_layout = _to_xe2_layout \
                if self._uses_xe2 else _to_xe3_layout
            w13_data, w13_scales_data = to_kernel_layout(
                self.w13, self.gemm1_wei_scales)
            w2_data, w2_scales_data = to_kernel_layout(
                self.w2, self.gemm2_wei_scales)
            # The Xe3 kernel may read the weights prepacked into the DPAS B
            # register image; the image keeps each tensor's shape.
            xe3_dtype = None
            if not self._uses_xe2:
                if self.recipe == "bf16":
                    xe3_dtype = "fp16" \
                        if self.w13.dtype == torch.float16 else "bf16"
                else:
                    xe3_dtype = _XE3_RECIPE_DTYPES.get(self.recipe)
            if xe3_dtype is not None \
                    and xe3_grouped_gemm_b_prepack_group(xe3_dtype) > 0:
                w13_data = prepack_xe3_grouped_gemm_weight(w13_data, xe3_dtype)
                w2_data = prepack_xe3_grouped_gemm_weight(w2_data, xe3_dtype)
                self.w13.xpu_b_prepacked = True
            _set_weight_data(self.w13, w13_data)
            _set_weight_data(self.w2, w2_data)
            if self.gemm1_wei_scales is not None:
                self.gemm1_wei_scales.data = w13_scales_data
            if self.gemm2_wei_scales is not None:
                self.gemm2_wei_scales.data = w2_scales_data
            self.w13.xpu_fused_moe = True

            assert self.w13.is_contiguous() and self.w2.is_contiguous()

        self.b_prepacked = getattr(self.w13, "xpu_b_prepacked", False)
        self._update_inter_size()

    def apply(
        self,
        output,
        hidden_states,
        topk_weights,
        topk_ids,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        activation_hook: Optional[Callable[[torch.Tensor, torch.Tensor],
                                           None]] = None,
        output_hook: Optional[Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor], None]] = None,
    ):
        """Run the fused MoE, optionally updating grouped intermediates.

        Args:
            activation_hook: Called as ``hook(gemm1_output, row_map)`` right
                after GEMM1, before clamping and activation. May modify
                ``gemm1_output`` in place.
            output_hook: Called as ``hook(gemm2_output, act_output, row_map)``
                right after GEMM2, before routing weights are applied. May
                modify ``gemm2_output`` in place.

        ``row_map`` has shape ``[num_tokens, top_k]`` and maps each
        token/top-k pair to its row in the expert-grouped tensors; -1 denotes
        a non-local or invalid expert. Hooks require the kernel path and
        unquantized activations.
        """
        if activation_hook is not None or output_hook is not None:
            if self._use_ref:
                raise NotImplementedError(
                    "MoE hooks are not supported by the reference path")
            if a1q_scale is not None:
                raise NotImplementedError(
                    "MoE hooks require unquantized activations")
        if self._use_ref:
            self._apply_ref(output, hidden_states,
                            topk_weights, topk_ids,
                            expert_map, a1q_scale,
                            a2_scale)
        else:
            self._apply_kernel(output, hidden_states,
                               topk_weights, topk_ids,
                               expert_map, a1q_scale,
                               a2_scale, activation_hook, output_hook)

    def _apply_ref(
        self,
        output,
        hidden_states,
        topk_weights,
        topk_ids,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
    ):
        return ref_fused_moe(recipe=self.recipe,
                            output=output,
                            hidden_states=hidden_states,
                            w13=self.w13,
                            w13_scales=self.gemm1_wei_scales,
                            w13_bias=self.w13_bias,
                            w2=self.w2,
                            w2_scales=self.gemm2_wei_scales,
                            w2_bias=self.w2_bias,
                            topk_weights=topk_weights,
                            topk_ids=topk_ids,
                            n_experts_per_token=self.n_experts_per_token,
                            activation=self.activation,
                            num_experts=self.num_experts,
                            ep_rank=self.ep_rank,
                            ep_size=self.ep_size,
                            expert_map=expert_map,
                            a1q_scale=a1q_scale,
                            a2_scale=a2_scale,
                            gemm1_clamp_limit=self.gemm1_clamp_limit)

    def _apply_swiglu_limit(self, gemm1_output, limit):
        gemm1_output[:, :self.inter_size].clamp_(max=limit)
        gemm1_output[:, self.inter_size:].clamp_(min=-limit, max=limit)

    def _apply_kernel(
        self,
        output,
        hidden_states,
        topk_weights,
        topk_ids,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        activation_hook=None,
        output_hook=None,
    ):
        num_rows, hidden_size = hidden_states.shape
        num_moe_inputs = self.n_experts_per_token * num_rows
        act_quant = a1q_scale is not None
        # Per-tensor fp8 uses a single global scalar that is invariant under
        # the row permutation/duplication, so it is passed straight through
        # instead of being remapped.
        per_tensor_scale = act_quant and a1q_scale.ndim <= 1

        # mxfp4 activations are packed two values per byte, so the stored
        # hidden dim is half of the logical contraction (gemm1 K) / output
        # (gemm2 N) dim expected by the grouped GEMM. mxfp4_fp8 (W4A8) keeps
        # the activation as unpacked mxfp8, so its hidden dim is already
        # logical and must NOT be doubled.
        # xe_2 dequantizes block-scaled activations below, so A stays
        # unpacked there and the logical hidden size is unchanged.
        native_act_scale = act_quant and not self._uses_xe2
        act_is_packed_mxfp4 = native_act_scale and self.recipe == "mxfp4"
        gemm_hidden_size = 2 * hidden_size \
            if act_is_packed_mxfp4 else hidden_size

        if expert_map is None and self.ep_size > 1:
            expert_map = self.expert_map

        # mx recipes need the activation scales in the per-expert MN-major,
        # M-padded-to-4 surface the mxfp grouped-GEMM mainloop indexes. Both
        # producers of that surface (the remap kernel for gemm1, the act quant
        # kernel for gemm2) write it directly, so no reorder pass is needed.
        mx_act_scale = (native_act_scale and not per_tensor_scale
                        and a1q_scale.dtype == torch.float8_e8m0fnu)
        padded_scale_rows = mxfp_scale_padded_rows(num_moe_inputs,
                                                   self.num_experts)
        if act_quant and not per_tensor_scale:
            # The remap kernels zero each expert's M padding themselves.
            remapped_scales = torch.empty(
                (padded_scale_rows if mx_act_scale else num_moe_inputs,
                 a1q_scale.shape[1]),
                dtype=a1q_scale.dtype,
                device=a1q_scale.device)
        else:
            remapped_scales = None
        remapped_hidden_states = torch.empty(
            (num_rows * self.n_experts_per_token, hidden_size),
            dtype=hidden_states.dtype,
            device=hidden_states.device)
        # remap_hidden_states writes every entry, so it needs no zero fill.
        rows_per_expert = torch.empty((self.num_experts),
                                      dtype=torch.int32,
                                      device=hidden_states.device)
        unpermuted_row_to_permuted_row = torch.empty(
            (num_rows, self.n_experts_per_token),
            dtype=torch.int32,
            device=hidden_states.device)
        # Per-expert row prefixes of the padded scale surface. remap computes
        # them anyway, and publishing them lets gemm2's quant kernel emit that
        # surface directly instead of running a reorder pass.
        expert_scale_desc = torch.empty(
            (2, self.num_experts + 1),
            dtype=torch.int32,
            device=hidden_states.device) if mx_act_scale else None

        # One decode plan for both MXFP4 GEMMs, written by remap or gemm1.
        expert_plan = torch.empty(
            (4 * (self.num_experts + 1), ),
            dtype=torch.int32,
            device=hidden_states.device) if (
                self.recipe == "mxfp4" and not self._uses_xe2) else None

        # remap writes the plan for a few rows.
        plan_from_remap = (expert_plan is not None
                           and num_moe_inputs <= _REMAP_PLAN_MAX_ROWS
                           and expert_scale_desc is not None
                           and expert_map is None
                           and self.total_experts_num == self.local_experts_num
                           and _shares_decode_plan(num_moe_inputs,
                                                   self.num_experts, num_rows))

        # Without an expert map, remap fills the permuted -> source row map
        # and moe_gather reads it on large wide launches, where both run in
        # permuted-row order (csrc/moe/ordered_remap_gather.h decides).
        permuted_to_unpermuted_row = torch.empty(
            (num_moe_inputs, ), dtype=torch.int32,
            device=hidden_states.device) if expert_map is None else None

        torch.ops._moe_C.remap_hidden_states(
            hidden_states=hidden_states,
            hidden_states_scales=None if per_tensor_scale else a1q_scale,
            remapped_hidden_states=remapped_hidden_states,
            remapped_hidden_states_scales=remapped_scales,
            expert_map=expert_map,
            rows_per_expert=rows_per_expert,
            unpermuted_row_to_permuted_row=unpermuted_row_to_permuted_row,
            topk_ids=topk_ids,
            total_experts_num=self.total_experts_num,
            local_experts_num=self.local_experts_num,
            expert_scale_desc=expert_scale_desc,
            expert_plan=expert_plan if plan_from_remap else None,
            permuted_to_unpermuted_row=permuted_to_unpermuted_row)

        # xe_2 grouped GEMM runs W8A16 / W16A16: fold the activation scales
        # into A so the kernel sees high-precision activations.
        if self._uses_xe2 and remapped_scales is not None:
            if self.is_mxfp8:
                remapped_hidden_states = dequant_mxfp8(
                    remapped_hidden_states, remapped_scales).to(output.dtype)
                remapped_scales = None
            elif self.is_block_fp8:
                remapped_hidden_states = dequant_fp8_block_act(
                    remapped_hidden_states, remapped_scales).to(output.dtype)
                remapped_scales = None

        ########### gemm1 ##################
        # The grouped-GEMM writes ptr_D as its policy ElementOutput, so the
        # scratch buffers must match that dtype rather than the caller's
        # output dtype. Every policy emits bf16 except the fp16 one (see
        # csrc/xpu/grouped_gemm/xe_3/runner/moe_types.hpp).
        gemm_output_dtype = (torch.float16 if output.dtype == torch.float16
                             else torch.bfloat16)

        clamp_limit = (self.gemm1_clamp_limit
                       if self.gemm1_clamp_limit is not None
                       and self.gemm1_clamp_limit > 0 else None)

        # Fused gate/up: gemm1 (w13 = gate+up) + activation in one Xe3 kernel.
        # Covers the unquantized BF16/FP16 path, MXFP8 (e4m3 + e8m0) and
        # per-tensor FP8. The kernel always emits an activated bf16
        # intermediate; for the quantized recipes the gemm2 input is then
        # quantized below just like the non-fused flow.
        #
        # Prefill only: the fusion trades an HBM round trip of the 2*inter-wide
        # intermediate for extra in-register compute, which wins when the
        # launch is memory bound (prefill). At decode row counts that saved
        # round trip is tiny and the gate+up fused tile (N not halved at decode)
        # costs occupancy, so fusing is at best flat and measurably slower on a
        # fraction of shapes (W4A8 ~0.7x, and ~16% of decode shapes below 1.0x
        # overall). So the fused path is gated on num_rows >= GATE_UP_MIN_ROWS;
        # smaller launches fall through to the non-fused gemm1 + activation.
        #
        # The fused kernel writes a dense inter-wide activation and has no
        # masked-activation path, so when expert_map drops rows (EP) it is left
        # to the non-fused path below, which zeroes the invalid tail. With
        # MXFP4 output on the general kernel (quant_d_fp4_reg) it writes just
        # the routed rows that gemm2 reads, so that serves EP launches too.
        # The exception is a launch whose gemm2 reuses gemm1's decode plan:
        # only gemm1 writes that plan.
        #
        # quant_d_fp4_reg is taken where it measured faster than the kernel's
        # bf16 output plus the quantize kernel (the w13 shape of every model
        # we tune for at 1024-8192 tokens, CRI): inter above 128.
        quant_d_fp4_reg = (
            self._gate_up_quant_reg and act_quant and mx_act_scale
            and a2_scale is None)
        if activation_hook is not None:
            use_gate_up = False
        elif expert_map is None:
            use_gate_up = (self._use_gate_up and num_rows >= GATE_UP_MIN_ROWS
                           and not (expert_plan is not None
                                    and _shares_decode_plan(
                                        num_moe_inputs, self.num_experts,
                                        num_rows)))
        else:
            use_gate_up = quant_d_fp4_reg and not _shares_decode_plan(
                num_moe_inputs, self.num_experts, num_rows)
        fused_act = None
        if use_gate_up and (not act_quant
                            or self.recipe in ("mxfp8", "mxfp4",
                                               "mxfp4_fp8", "fp8block",
                                               "fp8")):
            gate_up_a_scale = None
            gate_up_b_scale = None
            if self.recipe in ("mxfp8", "mxfp4", "mxfp4_fp8", "fp8block"):
                # Block recipes: A scale is the remapped per-expert surface
                # (padded MN-major for mx, per-row for block fp8); B scale is
                # the per-expert weight scale.
                gate_up_a_scale = (a1q_scale if per_tensor_scale
                                   else remapped_scales)
                gate_up_b_scale = self.gemm1_wei_scales
            elif self.recipe == "fp8":
                # Per-tensor FP8: a1q_scale is the single global A scalar, the
                # weight scale is one float per expert.
                gate_up_a_scale = a1q_scale
                gate_up_b_scale = self.gemm1_wei_scales
            # MXFP4: the half-width prefill kernel can also quantize its
            # output (gemm2's activation quant) in the epilogue, writing the
            # packed e2m1 rows and the padded MN-major e8m0 surface gemm2
            # reads, so the bf16 intermediate and the separate quant kernel
            # disappear. Mirrors launch_gate_up_act_clamp's half-path gate;
            # other launches take the general kernel (quant_d_fp4_reg).
            # MXFP8 / W4A8 (mxfp8 activations): the general fused kernel
            # quantizes its output too (any inter % 32 == 0).
            quant_mx = (self._gate_up_quant and act_quant and mx_act_scale
                        and a2_scale is None and self.inter_size % 32 == 0)
            quant_d_fp4 = quant_d_fp4_reg or (
                quant_mx and self.recipe == "mxfp4"
                and self.w13_bias is None
                and (gemm_hidden_size // 32) % 16 == 0
                and self.inter_size % 64 == 0
                and self.inter_size % 128 != 0
                and num_moe_inputs >= self.num_experts * 128
                and gate_up_a_scale.data_ptr() % 64 == 0
                and gate_up_b_scale.data_ptr() % 64 == 0)
            quant_d_fp8 = quant_mx and self.recipe in ("mxfp8", "mxfp4_fp8")
            quant_d = quant_d_fp4 or quant_d_fp8
            if quant_d_fp8:
                act_output = torch.empty(
                    (num_moe_inputs, self.inter_size),
                    dtype=torch.float8_e4m3fn,
                    device=output.device)
                act_output_scale = torch.empty(
                    (padded_scale_rows, self.inter_size // 32),
                    dtype=torch.uint8,
                    device=output.device).view(torch.float8_e8m0fnu)
            elif quant_d:
                act_output = torch.empty(
                    (num_moe_inputs, self.inter_size // 2),
                    dtype=torch.uint8,
                    device=output.device).view(torch.float4_e2m1fn_x2)
                act_output_scale = torch.empty(
                    (padded_scale_rows, self.inter_size // 32),
                    dtype=torch.uint8,
                    device=output.device).view(torch.float8_e8m0fnu)
            else:
                act_output = torch.empty((num_moe_inputs, self.inter_size),
                                         dtype=gemm_output_dtype,
                                         device=output.device)
                act_output_scale = None
            torch.ops._xpu_C.cutlass_grouped_gemm_gate_up_interface(
                ptr_A=remapped_hidden_states,
                ptr_A_scale=gate_up_a_scale,
                ptr_B=self.w13,
                ptr_B_scale=gate_up_b_scale,
                ptr_bias=self.w13_bias,
                ptr_D=act_output,
                rows_per_expert=rows_per_expert,
                inter=self.inter_size,
                K=gemm_hidden_size,
                num_experts=self.num_experts,
                activation=self._gate_up_activation_id,
                clamp_limit=(clamp_limit if clamp_limit is not None else 0.0),
                scheduler=self.scheduler,
                num_tokens=num_rows,
                b_prepacked=self.b_prepacked,
                ptr_D_scale=act_output_scale,
                # With an expert map only part of the rows is routed to this
                # rank's experts: its share under uniform routing.
                routed_rows=(0 if expert_map is None else
                             max(1, num_moe_inputs * self.num_experts
                                 // self.total_experts_num)))
            if quant_d:
                fused_act = (act_output, act_output_scale)
            gemm2_act_scale = None
        else:
            gemm1_output = torch.empty((num_moe_inputs, 2 * self.inter_size),
                                    dtype=gemm_output_dtype,
                                    device=output.device)

            # remapped_scales is already in the layout the GEMM expects (mx
            # recipes get the padded MN-major surface straight out of remap).
            gemm1_act_scale = a1q_scale if per_tensor_scale else remapped_scales
            torch.ops._xpu_C.cutlass_grouped_gemm_interface(
                ptr_A=remapped_hidden_states,
                ptr_A_scale=gemm1_act_scale,
                ptr_B=self.w13,
                ptr_B_scale=self.gemm1_wei_scales,
                ptr_bias=self.w13_bias,
                ptr_D=gemm1_output,
                rows_per_expert=rows_per_expert,
                N=2 * self.inter_size,
                K=gemm_hidden_size,
                num_experts=self.num_experts,
                scheduler=self.scheduler,
                num_tokens=num_rows,
                b_prepacked=self.b_prepacked,
                expert_plan=expert_plan,
                expert_plan_ready=plan_from_remap)

            if activation_hook is not None:
                activation_hook(gemm1_output, unpermuted_row_to_permuted_row)

            # Apply swiglu_limit clamping before activation. The fused
            # act+quant kernels of the block-scaled recipes clamp while reading
            # gemm1_output, which saves two read-modify-write passes over it.
            clamp_in_act = (clamp_limit is not None and act_quant
                            and fused_act_quant_applies_swiglu_limit(
                                self.activation, self.recipe))
            if clamp_limit is not None and not clamp_in_act:
                self._apply_swiglu_limit(gemm1_output, clamp_limit)

            # Dynamic per-tensor fp8 reduces its scale over every row of
            # act_output, so it keeps the full pass.
            dynamic_tensor_scale = (act_quant and self.recipe == "fp8"
                                    and a2_scale is None)
            num_valid_tokens = None
            if expert_map is not None and not dynamic_tensor_scale:
                if expert_scale_desc is not None:
                    # Row 0 is the prefix sum of rows_per_expert.
                    num_valid_tokens = expert_scale_desc[0, -1:]
                else:
                    num_valid_tokens = rows_per_expert.sum(
                        dtype=torch.int32).view(1)

            # act. When the recipe has a fused SiLU+quant kernel the bf16
            # intermediate is never materialized, so the activation and the
            # gemm2 input quantization cost a single pass instead of two.
            fused_act = None
            if act_quant:
                fused_act = fused_act_quant_xpu(
                    self.activation,
                    gemm1_output,
                    self.recipe,
                    expert_scale_desc,
                    padded_scale_rows,
                    static_scale=a2_scale,
                    swiglu_limit=clamp_limit if clamp_in_act else None,
                    num_valid_tokens=num_valid_tokens)
            if fused_act is None:
                if clamp_in_act:
                    # The fused kernel declined this shape, so clamp eagerly.
                    self._apply_swiglu_limit(gemm1_output, clamp_limit)
                act_output = torch.empty(
                    (num_moe_inputs, self.inter_size * self.inter_size_scale),
                    dtype=gemm1_output.dtype,
                    device=gemm1_output.device)
                if num_valid_tokens is None:
                    self.act_func(act_output, gemm1_output)
                else:
                    name = canonical_activation(self.activation)
                    # Same clamp_limit / alpha as the self.act_func defaults.
                    clamp, alpha = {
                        "swigluoai": (7.0, 1.702),
                        "swiglustep": (7.0, 1.0),
                    }.get(name, (0.0, 1.0))
                    situ_beta = (1.0 if self.activation_situ_beta is None
                                 else self.activation_situ_beta)
                    situ_linear_beta = (
                        -1.0 if self.activation_situ_linear_beta is None else
                        self.activation_situ_linear_beta)
                    torch.ops._C.masked_moe_activation(
                        act_output,
                        gemm1_output,
                        num_valid_tokens,
                        name,
                        clamp,
                        alpha,
                        situ_beta=situ_beta,
                        situ_linear_beta=situ_linear_beta)
            gemm2_act_scale = None

        ########### gemm2 ##################
        gemm2_output = torch.empty((num_moe_inputs, gemm_hidden_size),
                                dtype=gemm_output_dtype,
                                device=output.device)
        if act_quant:
            # mx recipes get the padded MN-major surface straight out of the
            # quant kernel: the rows are already grouped per expert here, so
            # the descriptor tells it where each scale belongs.
            if fused_act is not None:
                act_output, gemm2_act_scale = fused_act
            else:
                act_output, gemm2_act_scale = quant_act_xpu(
                    act_output, self.recipe, expert_scale_desc,
                    padded_scale_rows, static_scale=a2_scale)
            if self._uses_xe2:
                if self.is_mxfp8:
                    act_output = dequant_mxfp8(
                        act_output, gemm2_act_scale).to(output.dtype)
                    gemm2_act_scale = None
                elif self.is_block_fp8:
                    act_output = dequant_fp8_block_act(
                        act_output, gemm2_act_scale).to(output.dtype)
                    gemm2_act_scale = None
            assert (expert_scale_desc is not None or gemm2_act_scale is None
                    or gemm2_act_scale.dtype != torch.float8_e8m0fnu), \
                "mx activation scales must come from the fused layout path"
        else:
            gemm2_act_scale = None
        torch.ops._xpu_C.cutlass_grouped_gemm_w2_interface(
            ptr_A=act_output,
            ptr_A_scale=gemm2_act_scale,
            ptr_B=self.w2,
            ptr_B_scale=self.gemm2_wei_scales,
            ptr_bias=self.w2_bias,
            ptr_D=gemm2_output,
            rows_per_expert=rows_per_expert,
            N=gemm_hidden_size,
            K=self.inter_size * self.inter_size_scale,
            num_experts=self.num_experts,
            scheduler=self.scheduler,
            num_tokens=num_rows,
            b_prepacked=self.b_prepacked,
            expert_plan=expert_plan)

        if output_hook is not None:
            output_hook(gemm2_output, act_output,
                        unpermuted_row_to_permuted_row)

        if gemm2_output.dtype != output.dtype:
            gather_output = torch.empty_like(output,
                                             dtype=gemm2_output.dtype)
            torch.ops._moe_C.moe_gather(gather_output, gemm2_output,
                                        topk_weights,
                                        unpermuted_row_to_permuted_row,
                                        self.num_experts,
                                        permuted_to_unpermuted_row)
            output.copy_(gather_output)
        else:
            torch.ops._moe_C.moe_gather(output, gemm2_output, topk_weights,
                                        unpermuted_row_to_permuted_row,
                                        self.num_experts,
                                        permuted_to_unpermuted_row)

def quant_fp8_act(x: torch.Tensor):
    """
    Quantize FP32 tensor to block-wise scaled FP8 (1x128 blocks)
    Args:
        x: FP32 tensor, shape [..., K]
    Returns:
        q: FP8 tensor, same shape as x
        scales: FP32 tensor, shape [..., ceil(K / block_size)]
    """
    block_size = 128
    fp8_dtype = torch.float8_e4m3fn
    assert x.dtype == torch.float32
    assert x.shape[-1] % block_size == 0, \
        "Last dim must be divisible by block_size for simplicity"

    orig_shape = x.shape
    K = orig_shape[-1]
    num_blocks = K // block_size

    # reshape to [..., num_blocks, block_size]
    x_blocks = x.view(*orig_shape[:-1], num_blocks, block_size)

    # absmax per block
    absmax = x_blocks.abs().amax(dim=-1)  # [..., num_blocks]

    # avoid div-by-zero
    eps = torch.finfo(torch.float32).eps
    absmax = torch.clamp(absmax, min=eps)

    # fp8 max
    fp8_max = 448.0

    # scale
    scales = absmax / fp8_max  # FP32

    # scale + cast
    x_scaled = x_blocks / scales.unsqueeze(-1)
    q = x_scaled.to(fp8_dtype)

    # reshape back
    q = q.view(orig_shape)

    return q, scales


def quant_mxfp_act(x, recipe):
    from tests.fused_moe.test_grouped_gemm_xe3 import (
        bfloat16_to_fp4_e2m1fn_x2, data_to_mx_scale)

    # max value of `torch.float8_e4m3fn` (448)
    F8E4M3_MAX_VAL = torch.finfo(torch.float8_e4m3fn).max
    # exponent and mantissa bits of `torch.float4_e2m1fn_x2`
    FP4_MAX_VAL = 6.0

    if recipe == "mxfp8":
        max_val = F8E4M3_MAX_VAL
        min_val = -1 * max_val
    elif recipe == "mxfp4":
        max_val = FP4_MAX_VAL
        min_val = -1 * max_val

    ori_shape = x.shape
    x_scale = data_to_mx_scale(x.to(torch.bfloat16), 32,
                               recipe)  # (m, scale_k)
    if recipe == "mxfp8":
        x = (x.to(torch.bfloat16).reshape(-1, 32) /
             x_scale.reshape(-1, 1).float()).reshape(ori_shape)
        x = x.clamp(min=min_val, max=max_val).to(torch.float8_e4m3fn)
    elif recipe == "mxfp4":
        x = (x.to(torch.bfloat16).reshape(-1, 32) /
             x_scale.reshape(-1, 1).bfloat16()).reshape(ori_shape)
        x = x.clamp(min=min_val, max=max_val)
        x = bfloat16_to_fp4_e2m1fn_x2(x)
    return x, x_scale

