# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

import vllm_xpu_kernels._C  # noqa: F401
from tests import register_ops as ops
from tests.utils import seed_everything

eps = 1e-4

DEVICE = "xpu"
NUM_TOKENS = [1, 8, 17, 64]
HEAD_DIMS = [128, 256, 512]
QUANT_BLOCK_SIZES = [128]
BLOCK_SIZES = [16]
SCALE_FMTS = ["ue8m0", "fp8e4m3"]
# TODO: will add back torch.float16
# after fp8_e4m3 acc is verified
DTYPES = [torch.float32, torch.bfloat16]

# override pytest parameters when enable mini pytest
MINI_PYTEST_PARAMS = {
    "default": {
        "num_tokens": [1],
        "head_dim": [128],
        "quant_block_size": [128],
        "block_size": [16],
        "scale_fmt": ["ue8m0"],
        "dtype": [torch.float32],
    },
}


def _pytorch_group_quant(
    x: torch.Tensor,
    group_size: int = 128,
    dtype: torch.dtype | None = None,
    column_major_scales: bool = False,
    out_q: torch.Tensor | None = None,
    use_ue8m0: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_ue8m0 is None:
        use_ue8m0 = False
    if dtype is None:
        dtype = torch.float8_e4m3fn

    assert dtype == torch.float8_e4m3fn, "Only torch.float8_e4m3fn is " \
                                         "supported in indexer k quantization"
    assert x.shape[-1] % group_size == 0
    assert x.stride(-1) == 1

    if out_q is None:
        x_q = torch.empty_like(x, dtype=dtype)
    else:
        assert out_q.shape == x.shape
        x_q = out_q

    original_shape = x.shape
    num_groups = original_shape[-1] // group_size
    group_shape = original_shape[:-1] + (num_groups, group_size)

    # Quantization should be done in FP32 for better accuracy.
    x_grouped = x.view(group_shape).float()
    abs_max = torch.amax(torch.abs(x_grouped), dim=-1, keepdim=False)
    abs_max = torch.maximum(
        abs_max, torch.tensor(eps, device=x.device, dtype=torch.float32))

    FP8_MAX = torch.finfo(dtype).max
    FP8_MIN = torch.finfo(dtype).min
    scale_raw = abs_max / FP8_MAX

    if use_ue8m0:
        scales = torch.pow(2.0, torch.ceil(torch.log2(scale_raw)))
    else:
        scales = scale_raw

    scales_expanded = scales.unsqueeze(-1)
    x_scaled = x_grouped / scales_expanded
    x_clamped = torch.clamp(x_scaled, FP8_MIN, FP8_MAX)
    x_quantized = x_clamped.to(dtype)
    x_q.copy_(x_quantized.view(original_shape))

    if column_major_scales:
        scales_shape = (num_groups, ) + original_shape[:-1]
        x_s = scales.permute(-1, *range(len(original_shape) - 1))
        x_s = x_s.contiguous().view(scales_shape)
    else:
        x_s = scales.contiguous()

    return x_q, x_s.float()


def ref_indexer_k_quant_and_cache(
    k: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
) -> None:
    head_dim = k.shape[-1]
    num_groups = head_dim // quant_block_size
    block_size = kv_cache.shape[1]
    cache_stride = kv_cache.shape[2]

    k_fp8, k_scale = _pytorch_group_quant(
        k,
        group_size=quant_block_size,
        column_major_scales=False,
        use_ue8m0=(scale_fmt == "ue8m0"),
    )

    k_fp8_bytes = k_fp8.view(torch.uint8)
    kv_cache_flat_bytes = kv_cache.view(-1)
    kv_cache_flat_float = kv_cache_flat_bytes.view(torch.float32)

    for i, slot_idx in enumerate(slot_mapping.flatten().tolist()):
        if slot_idx < 0:
            continue
        block_idx = slot_idx // block_size
        block_offset = slot_idx % block_size

        fp8_start = block_idx * block_size * cache_stride + \
        block_offset * head_dim
        kv_cache_flat_bytes[fp8_start:fp8_start + head_dim] = k_fp8_bytes[i]

        for g in range(num_groups):
            scale_float_idx = (
                block_idx * block_size * cache_stride + block_size * head_dim +
                (block_offset * head_dim + g * quant_block_size) * 4 //
                quant_block_size)
            kv_cache_flat_float[scale_float_idx // 4] = k_scale[i, g]

    kv_cache.copy_(kv_cache_flat_bytes.view(kv_cache.shape))


def _token_fp8_codes(kv_cache: torch.Tensor, num_tokens: int,
                     head_dim: int) -> torch.Tensor:
    """FP8 bytes of tokens 0..num_tokens-1 written at slots 0..num_tokens-1;
    each block stores its block_size * head_dim FP8 bytes before the
    scales."""
    num_blocks, block_size, _ = kv_cache.shape
    fp8 = kv_cache.reshape(num_blocks, -1)[:, :block_size * head_dim]
    return fp8.reshape(num_blocks * block_size, head_dim)[:num_tokens]


def _perturbed_quant_codes(k: torch.Tensor, quant_block_size: int,
                           scale_fmt: str | None,
                           rel: float) -> torch.Tensor:
    """FP8 bytes of the reference quantization with x / scale scaled by
    (1 + rel)."""
    _, scales = _pytorch_group_quant(k,
                                     group_size=quant_block_size,
                                     use_ue8m0=(scale_fmt == "ue8m0"))
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    x = k.float().view(*scales.shape, quant_block_size)
    q = (x / scales.unsqueeze(-1) * (1.0 + rel)).clamp(-fp8_max, fp8_max)
    return q.to(torch.float8_e4m3fn).view(torch.uint8).view(k.shape)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("quant_block_size", QUANT_BLOCK_SIZES)
@pytest.mark.parametrize("block_size", BLOCK_SIZES)
@pytest.mark.parametrize("scale_fmt", SCALE_FMTS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_indexer_k_quant_and_cache(num_tokens, head_dim, quant_block_size,
                                   block_size, scale_fmt, dtype):

    assert head_dim % quant_block_size == 0, \
        f"head_dim {head_dim} must be divisible " \
        f"by quant_block_size {quant_block_size}"

    num_groups = head_dim // quant_block_size
    num_blocks = (num_tokens + block_size - 1) // block_size
    cache_stride = head_dim + num_groups * 4

    seed_everything(0)
    k = torch.randn((num_tokens, head_dim), device=DEVICE, dtype=dtype)

    kv_cache_ref = torch.zeros((num_blocks, block_size, cache_stride),
                               dtype=torch.uint8,
                               device=DEVICE)
    kv_cache_xpu = torch.zeros((num_blocks, block_size, cache_stride),
                               dtype=torch.uint8,
                               device=DEVICE)

    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=DEVICE)

    ref_indexer_k_quant_and_cache(k, kv_cache_ref, slot_mapping,
                                  quant_block_size, scale_fmt)
    ops.indexer_k_quant_and_cache(k, kv_cache_xpu, slot_mapping,
                                  quant_block_size, scale_fmt)

    # The kernel's x / scale is not correctly rounded (the device compiler
    # uses an approximate fp32 division), so it can be a few ulp off the
    # reference. That flips the FP8 rounding when x / scale lies on a
    # rounding midpoint, so accept the rounding of x / scale * (1 +- 2^-21).
    ref_fp8 = _token_fp8_codes(kv_cache_ref, num_tokens, head_dim)
    out_fp8 = _token_fp8_codes(kv_cache_xpu, num_tokens, head_dim)
    bad = out_fp8 != ref_fp8
    for rel in (-2.0**-21, 2.0**-21):
        bad &= out_fp8 != _perturbed_quant_codes(k, quant_block_size,
                                                 scale_fmt, rel)
    diff = (ref_fp8.view(torch.float8_e4m3fn).float() -
            out_fp8.view(torch.float8_e4m3fn).float()).abs().max()
    assert not bad.any(), (f"FP8 mismatch at {bad.sum().item()} elements: "
                           f"max diff={diff}")

    fp8_end = block_size * head_dim
    for block_idx in range(num_blocks):
        block_ref = kv_cache_ref[block_idx].view(-1)
        block_xpu = kv_cache_xpu[block_idx].view(-1)
        ref_scale = block_ref[fp8_end:].view(torch.float32)
        out_scale = block_xpu[fp8_end:].view(torch.float32)

        assert torch.allclose(
            ref_scale, out_scale,
            atol=1e-5), (f"[block={block_idx}] Scale mismatch: "
                         f"ref={ref_scale}, out={out_scale}")


@pytest.mark.parametrize("num_tokens", [1, 17, 64])
@pytest.mark.parametrize("scale_fmt", SCALE_FMTS)
@pytest.mark.parametrize("layer", [0, 3])
def test_indexer_k_quant_and_cache_strided_blocks(num_tokens, scale_fmt,
                                                  layer):
    """The cache may be a per-layer view into a pool shared by several
    layers (hybrid KV cache): blocks are strided by the pool page size, so
    writes must use kv_cache.stride(0), not block_size * cache_stride."""
    head_dim, quant_block_size, block_size, num_layers = 128, 128, 16, 4
    cache_stride = head_dim + head_dim // quant_block_size * 4
    block_bytes = block_size * cache_stride
    page_bytes = num_layers * block_bytes + 512  # padded page
    num_blocks = 8

    seed_everything(0)
    pool = torch.randint(0,
                         256, (num_blocks * page_bytes, ),
                         dtype=torch.uint8,
                         device=DEVICE)
    pool_before = pool.clone()
    kv_cache_xpu = torch.as_strided(pool[layer * block_bytes:],
                                    (num_blocks, block_size, cache_stride),
                                    (page_bytes, cache_stride, 1))
    kv_cache_ref = kv_cache_xpu.contiguous()

    k = torch.randn((num_tokens, head_dim),
                    device=DEVICE,
                    dtype=torch.bfloat16)
    slot_mapping = torch.randperm(num_blocks * block_size,
                                  device=DEVICE)[:num_tokens]
    slot_mapping[::5] = -1

    ref_indexer_k_quant_and_cache(k, kv_cache_ref, slot_mapping,
                                  quant_block_size, scale_fmt)
    ops.indexer_k_quant_and_cache(k, kv_cache_xpu, slot_mapping,
                                  quant_block_size, scale_fmt)

    assert torch.equal(kv_cache_xpu.contiguous(), kv_cache_ref)
    in_view = torch.zeros_like(pool, dtype=torch.bool)
    for b in range(num_blocks):
        start = b * page_bytes + layer * block_bytes
        in_view[start:start + block_bytes] = True
    assert torch.equal(pool[~in_view], pool_before[~in_view]), \
        "write landed outside the cache view"
