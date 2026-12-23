# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import vllm_xpu_kernels._vllm_fa2_C  # noqa: F401
import vllm_xpu_kernels._xpu_C  # noqa: F401

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available(), reason="XPU is not available"
)


def _query(batch, length, dtype=torch.bfloat16, heads=32, head_dim=128,
           heads_kv=4, kv_dtype=None, block_size=64, head_major=False,
           kv_alloc_heads=None):
    # Allocate in bf16 and convert, so fp8 dtypes work too.
    q = torch.empty(batch, heads, head_dim, dtype=torch.bfloat16,
                    device="xpu").to(dtype)
    if head_major:
        # Every KV head's page is contiguous: [blocks, heads_kv, block, dim]
        # seen as the [blocks, block, heads_kv, dim] cache layout.
        k = torch.empty(1, heads_kv, block_size, head_dim,
                        dtype=torch.bfloat16,
                        device="xpu").to(kv_dtype or dtype).permute(0, 2, 1, 3)
    else:
        # kv_alloc_heads > heads_kv widens the token stride (e.g. K and V
        # heads interleaved in one token-major cache).
        k = torch.empty(1, block_size, kv_alloc_heads or heads_kv, head_dim,
                        dtype=torch.bfloat16,
                        device="xpu").to(kv_dtype or dtype)[:, :, :heads_kv]
    return torch.ops._vllm_fa2_C.get_paged_decode_num_splits(q, k, k, length)


def _require_measured_device():
    if not hasattr(torch.ops._vllm_fa2_C, "get_paged_decode_num_splits"):
        pytest.skip("Rebuild the FA2 binding for the split metadata query")
    if (not torch.ops._xpu_C.is_cri(0)
            or torch.xpu.get_device_properties(0).gpu_subslice_count != 32):
        pytest.skip("Policy expectations target the measured 32-core CRI")


# 16-bit head_dim-128 decode on CRI uses the tuned split model of
# csrc/xpu/attn/paged_decode_tuning.h (64 stream slots on 32 Xe cores for
# <= 32 streams, 96 slots when balancing 33-55 streams).
@pytest.mark.parametrize("batch,heads,heads_kv,length,expected", [
    (1, 32, 4, 3501, 14),
    (4, 32, 4, 3501, 4),
    (8, 32, 4, 3501, 2),
    (24, 32, 4, 3501, 1),
    (32, 32, 4, 3501, 1),
    (1, 32, 4, 256, 1),
    (1, 16, 2, 16384, 32),
    (16, 16, 2, 2048, 2),
    (32, 16, 2, 1024, 1),
    (1, 64, 4, 16384, 16),
    (8, 64, 4, 2048, 2),
    (32, 64, 4, 2048, 1),
])
def test_cri_hd128_policy(batch, heads, heads_kv, length, expected):
    _require_measured_device()
    for dtype in (torch.bfloat16, torch.float16):
        assert _query(batch, length, dtype, heads, 128, heads_kv) == expected


@pytest.mark.parametrize("dtype,heads,head_dim", [
    (torch.bfloat16, 32, 64),
    (torch.bfloat16, 32, 96),
])
def test_unmeasured_shapes_retain_legacy(dtype, heads, head_dim):
    _require_measured_device()
    assert _query(8, 3501, dtype, heads, head_dim) == 1


@pytest.mark.parametrize("length", [0, -1, 2**31])
def test_split_query_rejects_invalid_length(length):
    _require_measured_device()
    with pytest.raises(RuntimeError, match="positive int32"):
        _query(8, length)


def test_split_query_int32_length_does_not_overflow():
    _require_measured_device()
    assert _query(8, 2**31 - 1) == 2


# 16-bit head_dim-128 decode streams K/V at the DRAM peak from 1.5 KV-head
# streams per Xe core (48 on CRI), so such grids are not split
# (Qwen3-30B-A3B at TP4, 8 Q / 1 KV head per rank, 58 sequences). Below that,
# splits fill 64 slots for <= 32 streams and up to 96 slots for 33-47 streams
# to avoid a 2:1 core imbalance. Length 8192 is a graph capture at
# max_model_len.
@pytest.mark.parametrize("batch,length,expected", [
    (58, 3501, 1),
    (58, 5000, 1),
    (48, 3501, 1),
    (48, 768, 1),
    (56, 8192, 1),
    (64, 8192, 1),
    (80, 8192, 1),
    (46, 3501, 2),
    (40, 8192, 2),
    (20, 16384, 3),
    (16, 3501, 4),
])
def test_cri_hd128_saturated_decode(batch, length, expected):
    _require_measured_device()
    for dtype in (torch.bfloat16, torch.float16):
        assert _query(batch, length, dtype, 8, 128, 1) == expected


# The threshold counts KV-head streams (batch * KV heads), whatever the GQA
# ratio.
@pytest.mark.parametrize("batch,heads_q,heads_kv", [
    (24, 16, 2),
    (29, 16, 2),
    (12, 32, 4),
    (14, 32, 4),
    (12, 16, 4),
    (52, 16, 1),
])
def test_cri_hd128_saturated_decode_streams(batch, heads_q, heads_kv):
    _require_measured_device()
    for dtype in (torch.bfloat16, torch.float16):
        assert _query(batch, 3501, dtype, heads_q, 128, heads_kv) == 1


# A token-major cache with 8 KV heads keeps each head's tokens 2 KB apart; its
# streams read 256-byte pieces of the token rows and saturate DRAM only from
# 1.75 streams per Xe core (56). Head-major pages saturate from 1.5.
@pytest.mark.parametrize("heads_q,batch,head_major,expected", [
    (64, 6, False, 2),
    (64, 7, False, 1),
    (32, 6, False, 2),
    (32, 7, False, 1),
    (64, 6, True, 1),
    (32, 6, True, 1),
])
def test_cri_hd128_saturated_decode_kv_stride(heads_q, batch, head_major,
                                              expected):
    _require_measured_device()
    for dtype in (torch.bfloat16, torch.float16):
        assert _query(batch, 3501, dtype, heads_q, 128, 8,
                      head_major=head_major) == expected


# 16-bit head_dim-256 decode fills ~64 concurrently streaming KV heads with
# splits while the extra parallelism pays for the reduction (see
# csrc/xpu/attn/paged_decode_tuning.h).
@pytest.mark.parametrize("batch,heads_q,heads_kv,length,expected", [
    (1, 16, 2, 16384, 32),
    (1, 16, 2, 1024, 16),
    (2, 16, 2, 16384, 16),
    (4, 16, 2, 4096, 8),
    (8, 16, 2, 8192, 4),
    (16, 16, 2, 2048, 2),
    (32, 16, 2, 4096, 1),
    (256, 16, 2, 512, 1),
    (1, 16, 2, 192, 1),
    (1, 16, 2, 256, 4),
    (1, 64, 4, 16384, 16),
    (4, 64, 4, 4096, 4),
    (8, 64, 4, 8192, 2),
    (16, 64, 4, 2048, 1),
    (2, 64, 4, 256, 1),
    (8, 64, 4, 1023, 1),
    (16, 16, 2, 511, 1),
    (1, 16, 2, 1023, 16),
])
def test_cri_hd256_policy(batch, heads_q, heads_kv, length, expected):
    _require_measured_device()
    for dtype in (torch.bfloat16, torch.float16):
        assert _query(batch, length, dtype, heads_q, 256, heads_kv) == expected


# 16-bit head_dim 256 on the 8-row tile (Qwen3.8 attention: 24 Q / 4 KV heads)
# keeps splitting long sequences up to four streams per Xe core: just above
# two, the capped grid ends in a mostly empty wave (20 sequences of 2K-32K
# tokens are 9-14% faster with these splits than unsplit). Short
# sequences and grids from four streams per Xe core are not split.
@pytest.mark.parametrize("batch,length,expected", [
    (16, 8192, 1),
    (20, 8192, 4),
    (20, 33792, 4),
    (24, 8192, 2),
    (28, 8192, 4),
    (32, 8192, 1),
    (20, 1024, 1),
])
def test_cri_hd256_16bit_near_saturation(batch, length, expected):
    _require_measured_device()
    for dtype in (torch.bfloat16, torch.float16):
        assert _query(batch, length, dtype, 24, 256, 4) == expected


def test_cri_hd256_int32_length_does_not_overflow():
    _require_measured_device()
    assert _query(64, 2**31 - 1, heads=16, head_dim=256, heads_kv=2) == 1


def test_cri_hd256_policy_scope():
    _require_measured_device()
    # Non-64-multiple blocks keep the legacy heuristic (8 splits here); the
    # tuned 16-bit policy picks 2 for this shape.
    shape = dict(heads=16, head_dim=256, heads_kv=2)
    assert _query(16, 2048, **shape) == 2
    assert _query(16, 2048, **shape, block_size=32) != 2


# Full fp8 (fp8 Q and KV) decode uses its own calibration of the split model
# (csrc/xpu/attn/paged_decode_tuning.h): 128 slots for head_dim 128 and 96 for
# head_dim 256, where grids of >= 64 streams are not split and the 8-row tile
# adds a per-split reduction cost.
@pytest.mark.parametrize("head_dim,batch,heads_q,heads_kv,length,expected", [
    (128, 1, 16, 2, 16384, 32),
    (128, 2, 16, 2, 8192, 32),
    (128, 4, 16, 2, 4096, 16),
    (128, 16, 16, 2, 2048, 4),
    (128, 32, 16, 2, 4096, 2),
    (128, 64, 16, 2, 1024, 1),
    (128, 1, 16, 2, 256, 4),
    (128, 1, 16, 2, 192, 1),
    (128, 2, 64, 4, 4096, 16),
    (128, 16, 64, 4, 2048, 2),
    (128, 68, 8, 1, 4096, 2),
    (256, 1, 16, 2, 16384, 20),
    (256, 1, 16, 2, 2048, 8),
    (256, 4, 16, 2, 4096, 11),
    (256, 16, 16, 2, 2048, 3),
    (256, 64, 16, 2, 1024, 1),
    (256, 1, 16, 2, 256, 1),
    (256, 1, 64, 4, 16384, 24),
    (256, 1, 64, 4, 1023, 16),
    (256, 16, 64, 4, 2047, 1),
    (256, 32, 16, 2, 4095, 1),
    (256, 8, 64, 4, 2048, 3),
    (256, 32, 64, 4, 1024, 1),
])
@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2])
def test_cri_full_fp8_policy(head_dim, batch, heads_q, heads_kv, length,
                             expected, fp8_dtype):
    _require_measured_device()
    assert _query(batch, length, fp8_dtype, heads_q, head_dim,
                  heads_kv) == expected


# fp8 KV with a 16-bit query uses its own calibration of the split model: 192
# slots for head_dim 128 (no split from 128 streams) and 128 for head_dim 256
# (no split from 64 streams for <= 16 KV tiles on the 16-row tile), both with a
# reduction cost of 2 tiles per q-tile. The head_dim-256 16-row tile then takes
# 3/4 of the modelled splits (>= 4) once each split covers two KV tiles.
@pytest.mark.parametrize("head_dim,batch,heads_q,heads_kv,length,expected", [
    (128, 1, 16, 2, 16384, 32),
    (128, 4, 16, 2, 4096, 22),
    (128, 16, 16, 2, 2048, 6),
    (128, 32, 16, 2, 4096, 3),
    (128, 64, 16, 2, 1024, 1),
    (128, 2, 64, 4, 4096, 22),
    (128, 16, 64, 4, 2048, 3),
    (128, 1, 16, 2, 192, 1),
    (256, 4, 16, 2, 4096, 16),
    (256, 16, 16, 2, 2048, 4),
    (256, 32, 16, 2, 1024, 2),
    (256, 64, 16, 2, 1024, 1),
    (256, 1, 64, 4, 16384, 24),
    (256, 8, 64, 4, 2048, 3),
    (256, 32, 64, 4, 1024, 1),
    (256, 16, 64, 4, 1023, 1),
    (256, 8, 64, 4, 511, 3),
    (256, 1, 64, 4, 1023, 16),
])
@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_cri_fp8_kv_policy(head_dim, batch, heads_q, heads_kv, length,
                           expected, q_dtype, kv_dtype):
    _require_measured_device()
    assert _query(batch, length, q_dtype, heads_q, head_dim, heads_kv,
                  kv_dtype) == expected


# fp8 KV head_dim 256 on the 8-row tile (Qwen3.8 attention: 24 Q / 4 KV heads)
# keeps splitting long sequences below four streams per Xe core: on CRI, 16-24
# sequences of 8K-33K tokens decode 8-29% faster with these 2-8 splits than
# unsplit. 32 sequences fill the GPU.
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("batch,length,expected", [
    (15, 33792, 2), (16, 33792, 2), (20, 33792, 8), (16, 8192, 2),
    (20, 8192, 3), (24, 8192, 4), (24, 2048, 4), (16, 1024, 2),
    (32, 33792, 1), (64, 8192, 1), (128, 33792, 1),
])
def test_cri_fp8_kv_hd256_long_decode(kv_dtype, batch, length, expected):
    _require_measured_device()
    assert _query(batch, length, torch.bfloat16, 24, 256, 4,
                  kv_dtype) == expected


# Packed speculative decode folds spec_q_len positions into num_heads_q.
# Above 64 rows per KV head (e.g. Qwen3.8 24/4 at q_len = 12 -> 288 Q heads,
# q_tiles = 9 -> wgs_per_kv_head = 5 on the 16-row tile), fp8 KV saturates at
# one stream per Xe core while still splitting smaller grids with 3/4 damping.
# 17..64 rows (Qwen3.8 at q_len = 3, 4 -> 72, 96 Q heads, q_tiles = 3) run on
# the 32/64-row tiles, one work-group per KV head: the plain stream model,
# which a split sweep on CRI put within 2% of the best split on all four.
@pytest.mark.parametrize("kv_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("batch,heads_q,length,expected", [
    (16, 72, 8192, 2),
    (16, 96, 8192, 2),
    (8, 72, 8192, 4),
    (4, 72, 4096, 8),
    (16, 288, 8192, 1),
    (4, 288, 4096, 6),
])
def test_cri_fp8_kv_hd256_packed_spec_decode(kv_dtype, batch, heads_q, length,
                                             expected):
    _require_measured_device()
    assert _query(batch, length, torch.bfloat16, heads_q, 256, 4,
                  kv_dtype) == expected


# Full fp8 head_dim 256 with 17..32 Q rows per KV head (MTP spec decode packs
# q_len 3..4 x GQA 6 = 18..24 rows) runs two 16-row work-groups per KV head and
# takes 2 * num_xe_cores / (batch * heads_kv) splits, capped at 32 and at a
# quarter of the KV tiles. Group 16 keeps the tuned split model; group 33 runs
# on the 64-row tile (see the 33..64-row test below).
@pytest.mark.parametrize("batch,heads_q,heads_kv,length,expected", [
    (1, 72, 4, 16384, 16),  # 18 rows (q_len 3)
    (1, 96, 4, 16384, 16),  # 24 rows (q_len 4)
    (1, 96, 4, 100000, 16),
    (2, 72, 4, 16384, 8),
    (4, 96, 4, 16384, 4),
    (16, 96, 4, 16384, 1),
    (1, 68, 4, 16384, 16),  # 17 rows
    (1, 128, 4, 16384, 16),  # 32 rows
    (1, 36, 2, 16384, 32),  # cap 32
    (1, 36, 2, 1024, 4),  # cap kv_tiles / 4 (16 tiles)
    (1, 72, 4, 512, 2),  # cap kv_tiles / 4 (8 tiles)
    (1, 72, 4, 256, 1),  # 4 tiles: threshold, cap 1
    (1, 72, 4, 192, 1),  # 3 tiles: below kMinTilesForSplit
    (1, 64, 4, 16384, 24),  # 16 rows: tuned split model
    (1, 132, 4, 16384, 24),  # 33 rows: 64-row tile, 3 * 32 cores / 4 streams
])
@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2])
def test_cri_full_fp8_hd256_multi_tile_policy(batch, heads_q, heads_kv, length,
                                              expected, fp8_dtype):
    _require_measured_device()
    assert _query(batch, length, fp8_dtype, heads_q, 256,
                  heads_kv) == expected


# Same 17..32-row full fp8 path at serving batch sizes: past batch 16 (two KV
# heads) the stream count gives one split, so the longest sequence bounds the
# split count instead (at most 256 KV tiles = 16K tokens per split). Qwen3.6
# MTP verify packs 16 Q heads x q_len 4 = 64 rows over 2 KV heads.
@pytest.mark.parametrize("batch,length,expected", [
    (24, 16384, 1),  # 256 tiles: one split, as before
    (24, 16385, 2),
    (24, 131072, 8),
    (32, 236000, 15),  # 3688 tiles
    (64, 262144, 16),
    (4, 236000, 15),  # above 2 * 32 cores / 8 streams = 8
    (1, 262144, 32),  # stream count still wins, capped at 32
])
@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2])
def test_cri_full_fp8_hd256_multi_tile_long_seq(batch, length, expected,
                                                fp8_dtype):
    _require_measured_device()
    assert _query(batch, length, fp8_dtype, 64, 256, 2) == expected


# Full fp8 head_dim 256 with 33..64 Q rows per KV head (Qwen3.5/3.6, 16 Q / 2
# KV heads, verifying 4..7 draft tokens: q_len 5..8 -> 80..128 packed Q heads)
# runs one 64-row work-group per KV head. A split sweep on CRI (batch 1..64,
# 4K..62K tokens, q_len 5/6/8, block 64 and 2176) streams best at about 3
# work-groups per Xe core: min(ceil(3 * 32 / streams), 4 * 32 / streams)
# splits. Batch 32 (64 streams) takes 2; unsplit it ran 1.13-1.33x slower.
# The longest sequence also bounds the count, at most 64 KV tiles (4K tokens)
# per split, so ragged serving batches do not leave it on one work-group
# chain. Capped at 32 and at a quarter of the KV tiles. Tiny grids (batch *
# Hkv <= 2 at >= 32K tokens) keep the 16-row tile and the tuned split model.
@pytest.mark.parametrize("batch,heads_q,length,block_size,head_major,expected",
                         [
                             (32, 96, 8192, 64, False, 2),  # streams
                             (32, 80, 16384, 2176, True, 4),  # 256 tiles
                             (32, 128, 62000, 64, False, 16),  # 969 tiles
                             (24, 96, 8192, 64, False, 2),
                             (16, 96, 8192, 64, False, 3),
                             (8, 96, 16384, 2176, True, 6),
                             (4, 96, 16384, 64, False, 12),
                             (2, 96, 62000, 64, False, 24),
                             (1, 96, 16384, 64, False, 32),
                             (48, 96, 4096, 64, False, 1),
                             (48, 96, 32768, 64, False, 8),
                             (64, 128, 62000, 2176, True, 16),
                             (64, 96, 236000, 2176, True, 32),  # cap 32
                             (8, 96, 1024, 64, False, 4),  # kv_tiles / 4
                             (32, 96, 256, 64, False, 1),  # 4 tiles
                             (1, 96, 32768, 64, False, 32),  # 16-row tile
                         ])
@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2])
def test_cri_full_fp8_hd256_q64_tile_policy(batch, heads_q, length, block_size,
                                            head_major, expected, fp8_dtype):
    _require_measured_device()
    if heads_q // 2 > 32 and not (batch * 2 <= 2 and length >= 32768):
        q = torch.empty(batch, heads_q, 256, dtype=torch.bfloat16,
                        device="xpu").to(fp8_dtype)
        k = torch.empty(1, block_size, 2, 256, dtype=torch.bfloat16,
                        device="xpu").to(fp8_dtype)
        assert torch.ops._vllm_fa2_C.get_paged_decode_tile_rows(
            q, k, length) == 64
    assert _query(batch, length, fp8_dtype, heads_q, 256, 2,
                  block_size=block_size, head_major=head_major) == expected


def test_infer_num_xe_cores_and_split_plan():
    from vllm_xpu_kernels.flash_attn_interface import (_infer_num_xe_cores,
                                                       build_decode_split_plan)

    props = torch.xpu.get_device_properties(0)
    assert _infer_num_xe_cores(torch.device("xpu:0")) == int(
        props.gpu_subslice_count)

    kv_lens = [32768, 32768, 512, 512]
    # On 32-core CRI, head_size=128 targets 128 streams while strided
    # head_size=256 caps target streams at 40 to prevent DRAM tRAS thrashing.
    s_128, wl_128 = build_decode_split_plan(
        kv_lens,
        kv_tile=64,
        num_kv_splits=32,
        num_xe_cores=32,
        num_heads_kv=4,
        head_size=128,
        head_major=False,
    )
    s_256_strided, wl_256_strided = build_decode_split_plan(
        kv_lens,
        kv_tile=64,
        num_kv_splits=32,
        num_xe_cores=32,
        num_heads_kv=4,
        head_size=256,
        head_major=False,
    )
    s_256_hm, _ = build_decode_split_plan(
        kv_lens,
        kv_tile=64,
        num_kv_splits=32,
        num_xe_cores=32,
        num_heads_kv=4,
        head_size=256,
        head_major=True,
    )
    assert int(s_128.sum().item()) == wl_128.size(0)
    assert int(s_256_strided.sum().item()) == wl_256_strided.size(0)
    assert int(s_128.sum().item()) > int(s_256_strided.sum().item())
    assert torch.equal(s_128, s_256_hm)

    # Head-major head_size=256 with num_heads_kv <= 2 damps target streams to
    # 2x Xe cores (between 4x for num_heads_kv > 2 and 1.25x for strided).
    w04_lens = [24576, 20480, 16384, 12288, 8192, 6144, 4096, 3072] * 2
    s_hm_hkv2, _ = build_decode_split_plan(
        w04_lens,
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=2,
        head_size=256,
        head_major=True,
    )
    s_strided_hkv2, _ = build_decode_split_plan(
        w04_lens,
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=2,
        head_size=256,
        head_major=False,
    )
    assert int(s_hm_hkv2.sum().item()) == 40
    assert int(s_strided_hkv2.sum().item()) == 28

    # Untuned head_size=64 keeps kMinBlocksForSplit=32 (16 tiles -> 1 split).
    s_64, _ = build_decode_split_plan(
        [1024],
        kv_tile=64,
        num_kv_splits=8,
        num_xe_cores=32,
        num_heads_kv=2,
        head_size=64,
    )
    assert s_64.tolist() == [1]

    # Tightening target_tiles_per_wg to the longest sequence's post-split load
    # eliminates single-wave straggler cliffs without changing uniform batches.
    w01_lens = [8192, 7680, 7168, 6656, 6144, 5632, 5120, 4608] * 2
    s_w01, wl_w01 = build_decode_split_plan(
        w01_lens,
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=8,
        head_size=128,
        head_major=True,
    )
    assert int(s_w01.sum().item()) == 32
    assert int(wl_w01[:, 2].max().item()) == 64

    w06_lens = [16384, 14336, 12288, 10240, 8192, 6144, 4096, 3072] * 2
    s_w06_strided, wl_w06_strided = build_decode_split_plan(
        w06_lens,
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=4,
        head_size=256,
        head_major=False,
    )
    assert int(s_w06_strided.sum().item()) == 24
    assert int(wl_w06_strided[:, 2].max().item()) == 128

    s_unif, wl_unif = build_decode_split_plan(
        [8192] * 16,
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=8,
        head_size=128,
        head_major=True,
    )
    assert s_unif.tolist() == [1] * 16
    assert wl_unif.size(0) == 16

    # Lone/few outliers in an otherwise balanced batch must not trigger
    # tightening that nearly doubles total WGs and worsens load balance.
    s_out_d128, _ = build_decode_split_plan(
        [170 * 64] + [100 * 64] * 23,
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=8,
        head_size=128,
        head_major=True,
    )
    assert int(s_out_d128.sum().item()) == 25

    s_out_b16, _ = build_decode_split_plan(
        [130 * 64] + [100 * 64] * 15,
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=8,
        head_size=128,
        head_major=True,
    )
    assert int(s_out_b16.sum().item()) == 17

    s_out_d256_str, _ = build_decode_split_plan(
        [200 * 64] + [110 * 64] * 15,
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=4,
        head_size=256,
        head_major=False,
    )
    assert int(s_out_d256_str.sum().item()) == 17

    s_out_two, _ = build_decode_split_plan(
        [144 * 64] * 2 + [129 * 64] * 14,
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=8,
        head_size=128,
        head_major=True,
    )
    assert int(s_out_two.sum().item()) == 18


def test_build_decode_split_plan_empty_rows():
    from vllm_xpu_kernels.flash_attn_interface import build_decode_split_plan

    # Graph-padded empty rows (kv_len == 0) must receive 0 splits and zero
    # work items so the decode kernel never dereferences padded block tables.
    s_pair, wl_pair = build_decode_split_plan(
        [1024, 0],
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=2,
        head_size=128,
    )
    assert s_pair.tolist()[0] >= 1
    assert s_pair.tolist()[1] == 0
    assert wl_pair.shape == (int(s_pair.sum().item()), 4)
    assert (wl_pair[:, 0] == 0).all()

    s_mix, wl_mix = build_decode_split_plan(
        [13000, 0, 13000, 0],
        kv_tile=64,
        num_kv_splits=8,
        num_xe_cores=32,
        num_heads_kv=4,
        head_size=256,
    )
    assert s_mix[0].item() >= 1 and s_mix[2].item() >= 1
    assert s_mix[1].item() == 0 and s_mix[3].item() == 0
    assert wl_mix.shape == (int(s_mix.sum().item()), 4)
    assert set(wl_mix[:, 0].tolist()) == {0, 2}

    s_all_empty, wl_all_empty = build_decode_split_plan(
        [0, 0],
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=2,
        head_size=128,
    )
    assert s_all_empty.tolist() == [0, 0]
    assert wl_all_empty.shape == (0, 4)

    s_win, wl_win = build_decode_split_plan(
        [4096, 0],
        kv_tile=64,
        num_kv_splits=4,
        num_xe_cores=32,
        num_heads_kv=2,
        window_size_left=512,
        head_size=128,
    )
    assert s_win.tolist()[1] == 0
    assert (wl_win[:, 0] == 0).all()


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        # Default nhd_packed: MQA, large SWA blocks, small/unsupported blocks,
        # MLA, asymmetric/non-positive head dims, packed row > 512 B (16-bit
        # D=256 or FP8 D=512), 16-bit D=128 with Hkv <= 2 (stride <= 1 KiB).
        (dict(is_fp8=True, num_kv_heads=1, block_size=64, head_size=128),
         "nhd_packed"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=1024, head_size=256),
         "nhd_packed"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=16, head_size=128),
         "nhd_packed"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=48, head_size=128),
         "nhd_packed"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=64, head_size=0),
         "nhd_packed"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=64, head_size=128,
              use_mla=True), "nhd_packed"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=64, head_size=128,
              head_size_v=64), "nhd_packed"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=64, head_size=512),
         "nhd_packed"),
        (dict(is_fp8=False, num_kv_heads=2, block_size=64, head_size=256),
         "nhd_packed"),
        (dict(is_fp8=False, num_kv_heads=4, block_size=64, head_size=256),
         "nhd_packed"),
        (dict(is_fp8=False, num_kv_heads=2, block_size=64, head_size=128),
         "nhd_packed"),
        (dict(is_fp8=False, num_kv_heads=4, block_size=64, head_size=64),
         "nhd_packed"),
        # lbhn2c: FP8 D=256 non-spec (2*D*elem == 512 B),
        # 16-bit D<=128 with token stride > 1 KiB (e.g. D=128 Hkv>=4).
        (dict(is_fp8=True, num_kv_heads=2, block_size=32, head_size=256),
         "lbhn2c"),
        (dict(is_fp8=True, num_kv_heads=2, block_size=64, head_size=256),
         "lbhn2c"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=64, head_size=256),
         "lbhn2c"),
        (dict(is_fp8=False, num_kv_heads=4, block_size=64, head_size=128),
         "lbhn2c"),
        (dict(is_fp8=False, num_kv_heads=8, block_size=64, head_size=128),
         "lbhn2c"),
        (dict(is_fp8=False, num_kv_heads=8, block_size=64, head_size=64),
         "lbhn2c"),
        # lb2hnc: FP8 D<=128 (2*D*elem < 512 B), or FP8 D=256 with spec decode.
        (dict(is_fp8=True, num_kv_heads=2, block_size=64, head_size=128),
         "lb2hnc"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=64, head_size=128),
         "lb2hnc"),
        (dict(is_fp8=True, num_kv_heads=8, block_size=64, head_size=128),
         "lb2hnc"),
        (dict(is_fp8=True, num_kv_heads=4, block_size=64, head_size=256,
              has_speculative_decode=True), "lb2hnc"),
        (dict(is_fp8=True, num_kv_heads=8, block_size=64, head_size=128,
              has_speculative_decode=True), "lb2hnc"),
    ],
)
def test_select_kv_cache_layout(kwargs, expected):
    from vllm_xpu_kernels.flash_attn_interface import select_kv_cache_layout

    assert select_kv_cache_layout(**kwargs) == expected


def test_is_head_major_kv_cache():
    from vllm_xpu_kernels.flash_attn_interface import is_head_major_kv_cache

    nblk, bs, hkv, hd = 4, 64, 4, 128
    # lb2hnc: [B, 2, H, N, D] -> head_major=True
    t_lb2 = torch.empty(nblk, 2, hkv, bs, hd, dtype=torch.bfloat16)
    assert is_head_major_kv_cache(t_lb2[:, 0].transpose(1, 2),
                                  t_lb2[:, 1].transpose(1, 2))
    # lbhn2c: [B, H, N, 2, D] -> head_major=True
    t_hn2 = torch.empty(nblk, hkv, bs, 2, hd, dtype=torch.bfloat16)
    assert is_head_major_kv_cache(t_hn2[:, :, :, 0, :].transpose(1, 2),
                                  t_hn2[:, :, :, 1, :].transpose(1, 2))
    # nhd_packed: [B, N, H, 2, D] -> head_major=False
    t_nhd = torch.empty(nblk, bs, hkv, 2, hd, dtype=torch.bfloat16)
    assert not is_head_major_kv_cache(t_nhd[:, :, :, 0, :],
                                      t_nhd[:, :, :, 1, :])
    # separate NHD: [B, N, H, D] -> head_major=False
    k_sep = torch.empty(nblk, bs, hkv, hd, dtype=torch.bfloat16)
    v_sep = torch.empty(nblk, bs, hkv, hd, dtype=torch.bfloat16)
    assert not is_head_major_kv_cache(k_sep, v_sep)
    # Non-4D (unpaged 3D / 2D) -> head_major=False
    k_3d = torch.empty(nblk * bs, hkv, hd, dtype=torch.bfloat16)
    v_3d = torch.empty(nblk * bs, hkv, hd, dtype=torch.bfloat16)
    assert not is_head_major_kv_cache(k_3d, v_3d)
    assert not is_head_major_kv_cache(torch.empty(bs, hd), torch.empty(bs, hd))


@pytest.mark.parametrize(
    "q_dtype,kv_dtype",
    [
        (torch.bfloat16, torch.float8_e4m3fn),
        (torch.bfloat16, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("batch,length,expected", [
    (12, 32768, 4),
    (16, 32768, 1),
    (20, 32768, 4),
    (24, 32768, 2),
    (28, 32768, 4),
    (32, 32768, 1),
])
def test_cri_hd128_packed_q32_wave_splits(q_dtype, kv_dtype, batch, length,
                                          expected):
    _require_measured_device()
    assert _query(batch, length, q_dtype, 256, 128, 8, kv_dtype) == expected


# Full fp8 on the q32 tile runs 8-subgroup work-groups (4 per Xe core) only
# while the grid has <= 4 work-groups per Xe core (128 on CRI); larger grids
# switch to 4-subgroup work-groups, which the launcher caps at 6 per Xe core
# (192 slots) once the grid exceeds 1.5 capped waves (or one 256-WG hardware
# wave). Thus batch 28 (224 WGs <= 256) runs uncapped in a single wave (1
# split), while batch 20 (160 WGs) splits 6x into 5 capped waves of 192.
@pytest.mark.parametrize("fp8_dtype",
                         [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("batch,length,expected", [
    (12, 32768, 2),
    (16, 32768, 1),
    (20, 32768, 6),
    (24, 32768, 1),
    (28, 32768, 1),
    (32, 32768, 1),
    (20, 4096, 1),
])
def test_cri_hd128_packed_q32_full_fp8_wave_splits(fp8_dtype, batch, length,
                                                   expected):
    _require_measured_device()
    assert _query(batch, length, fp8_dtype, 256, 128, 8) == expected


# 16-bit Q/KV with >= 4 KB token strides keeps the 8/16-row head_dim-128 tiles
# at two KV-head streams per Xe core (64 slots on CRI) even above 32 streams
# (batch 10 -> 40 streams stays at 1 split rather than balancing to 96 slots).
@pytest.mark.parametrize("batch,expected", [(1, 14), (4, 4), (6, 2), (10, 1)])
def test_cri_hd128_wide_stride_cap(batch, expected):
    _require_measured_device()
    for dtype in (torch.bfloat16, torch.float16):
        assert _query(batch, 3501, dtype, 32, 128, 4,
                      kv_alloc_heads=16) == expected


# 16-bit Q/KV with >= 4 KB token strides caps the q32 tile at two work-groups
# per Xe core (64 slots on CRI) once work-groups stream >= 8 KV tiles, so the
# wave model uses those slots: whole waves (64, 192 streams) are not split.
# Short grids of 4-tile work-groups run uncapped (128 slots).
@pytest.mark.parametrize("batch,length,expected", [
    (8, 32768, 1),
    (12, 32768, 2),
    (20, 32768, 2),
    (24, 32768, 1),
    (28, 32768, 2),
    (20, 1024, 4),
])
def test_cri_hd128_packed_q32_wide_stride_cap(batch, length, expected):
    _require_measured_device()
    assert _query(batch, length, torch.bfloat16, 256, 128, 8,
                  kv_alloc_heads=16) == expected


# fp16 Q with an fp8 KV cache never launches the q32/q64 tiles, so it keeps the
# fp8 KV calibration (no split from 128 streams).
@pytest.mark.parametrize("batch,expected", [(12, 2), (20, 1), (28, 1)])
def test_cri_hd128_packed_fp16_q_fp8_kv_keeps_q16_model(batch, expected):
    _require_measured_device()
    assert _query(batch, 32768, torch.float16, 256, 128, 8,
                  torch.float8_e4m3fn) == expected


# Small-batch head_dim-128 packed q64 micro-shapes (< 50 MB, e.g. 20/2, 80/8,
# 16/1 at Q=4, C=1024): ReduceSplitK runs one subgroup per packed Q head and
# finishes in a single wave when batch * packed_heads_q <= 2 * 16 * xe_cores,
# so short contexts split across KV tiles instead of stalling at 1 split.
@pytest.mark.parametrize("batch,heads_q,heads_kv,length,q_dt,kv_dt,expected", [
    (1, 80, 2, 1024, torch.bfloat16, torch.bfloat16, 16),
    (2, 80, 2, 1024, torch.bfloat16, torch.bfloat16, 16),
    (1, 320, 8, 1024, torch.bfloat16, torch.bfloat16, 16),
    (1, 64, 1, 1024, torch.float8_e4m3fn, torch.float8_e4m3fn, 16),
])
def test_cri_hd128_packed_q64_micro_shape_splits(batch, heads_q, heads_kv,
                                                 length, q_dt, kv_dt,
                                                 expected):
    _require_measured_device()
    assert _query(batch, length, q_dt, heads_q, 128, heads_kv,
                  kv_dt) == expected
