# SPDX-License-Identifier: Apache-2.0
import functools
import logging
import os
import sys
from typing import Optional

import torch

#isort: off
try:
    from . import _vllm_fa2_C  # noqa: F401
    FA2_UNAVAILABLE_REASON = None
    FA2_AVAILABLE = True
except ImportError as e:
    FA2_UNAVAILABLE_REASON = str(e)
    FA2_AVAILABLE = False

#isort: on

DEFAULT_FA_VERSION = 2

# Tracks configs we have already warned about so the
# missing-kernel fallback notice is emitted once per config rather
# than on every decode step.
_warned_missing_configs: set = set()

_logger = logging.getLogger(__name__)

# Opt-in escape hatch for the slow PyTorch reference path when an XPU
# kernel shape is not compiled. Production / serve defaults to fail-closed
# (raise) so a missing AOT config cannot silently destroy tok/s.
_ALLOW_FALLBACK_ENV = "VLLM_XPU_ATTN_ALLOW_FALLBACK"


def _env_allow_fallback() -> bool:
    """True when VLLM_XPU_ATTN_ALLOW_FALLBACK opts into PyTorch ref attn."""
    return os.environ.get(_ALLOW_FALLBACK_ENV,
                          "0").strip().upper() in ("1", "ON", "TRUE", "YES",
                                                   "Y")


def _is_xpu_capturing() -> bool:
    """True when the current XPU stream is inside an XPUGraph capture."""
    is_capturing = getattr(torch.xpu, "is_current_stream_capturing", None)
    if is_capturing is None:
        return False
    try:
        return bool(is_capturing())
    except Exception:
        return False


def _should_fail_closed() -> bool:
    """Refuse PyTorch fallback unless explicitly allowed and not capturing.

    Under XPUGraph capture, always fail closed — host reference attention
    breaks capture/replay even if ALLOW_FALLBACK is set.
    """
    if _is_xpu_capturing():
        return True
    return not _env_allow_fallback()


# Speculative-decoding fast path.
#
# In speculative decoding each sequence issues a small number of query tokens,
# potentially different across requests with adaptive verification. By
# default such a batch (max_seqlen_q > 1) is routed to the chunk-prefill
# kernel, which has no split-K parallelism over the KV dimension. With a long
# KV cache and only a handful of query rows the GPU is heavily under-utilized,
# so prefill is slow.
#
# Instead we reuse the split-K *decode* kernel: for a causal, paged
# batch we treat each (sequence, query-position) pair as an independent
# single-token decode "sequence" and run the whole batch in one decode
# launch. Query token ``j`` (0-indexed within the q_len window) attends
# causally to KV positions ``[0, kv_len - q_len + j]``, i.e.
# ``seqused_k - (q_len - 1 - j)`` tokens, so each pseudo-sequence is an
# ordinary q_len==1 decode with a per-position-adjusted ``seqused_k``. This is
# exact (it matches the causal reference) and gets the decode path's split-K
# parallelism.
#
# The path only triggers for small query lengths; larger
# query lengths keep using chunk-prefill (which reuses the shared KV tile
# across the Q block, whereas the decode path rescans KV per query token).
# The default threshold (16) stays within the measured win region across KV
# lengths on Xe2 (crossover is ~q_len 32); override it with
# VLLM_XPU_SPEC_DECODE_MAX_QLEN (set to 0/1 to disable the fast path).
try:
    _SPEC_DECODE_MAX_QLEN = int(
        os.environ.get("VLLM_XPU_SPEC_DECODE_MAX_QLEN", "16"))
except ValueError:
    _SPEC_DECODE_MAX_QLEN = 16


# Packed variant: instead of expanding each (sequence, position) pair into its
# own pseudo-sequence (which streams the same KV cache q_len times), fold the
# q_len positions into the GQA head-group rows of a single decode query per
# sequence. The kernel then applies the per-position causal limit itself, so
# KV is read once per sequence. Set VLLM_XPU_SPEC_DECODE_PACKED=0 to use the
# expanded variant.
_SPEC_DECODE_PACKED = os.environ.get("VLLM_XPU_SPEC_DECODE_PACKED",
                                     "1") not in ("0", "false", "False")


def _is_env_enabled(env_name: str, default: str = "0") -> bool:
    value = os.environ.get(env_name, default).strip().upper()
    return value in ("1", "ON", "TRUE", "YES", "Y")


@functools.cache
def _spec_decode_packed_supported(device_index: int) -> bool:
    """Packed spec decode (spec_q_len > 1) only exists in the XE3 paged
    decode kernel, which the dispatcher uses on CRI / NVL_P only (or on any
    device with FORCE_XE3P_KERNEL set)."""
    if _is_env_enabled("FORCE_XE3P_KERNEL"):
        return True
    try:
        from . import _xpu_C  # noqa: F401
        return bool(
            torch.ops._xpu_C.is_cri(device_index)
            or torch.ops._xpu_C.is_nvl_p(device_index))
    except (ImportError, AttributeError, RuntimeError):
        return False


def _spec_decode_packed_varlen_fwd(q,
                                   k,
                                   v,
                                   out,
                                   batch,
                                   q_len,
                                   seqused_k,
                                   block_table,
                                   max_seqlen_k,
                                   k_descale,
                                   v_descale,
                                   softmax_scale,
                                   s_aux,
                                   softcap,
                                   q_descale=None,
                                   split_seq_major=False,
                                   cu_seqlens_q=None):
    """Packed speculative decode: one decode query row-group per sequence.

    Passes native ``q [total_q, Hq, D]``, ``out [total_q, Hq, Dv]``,
    ``cu_seqlens_q [batch + 1]``, and ``s_aux [Hq]`` directly to XE3 paged
    decode with ``max_seqlen_q == spec_q_len == q_len``. The kernel reads
    each sequence's actual query length ``q_len_b = cu_seqlens_q[i + 1] -
    cu_seqlens_q[i]`` directly on device and masks position ``j < q_len_b`` to
    the first ``seqused_k[i] - (q_len_b - 1 - j)`` keys, so both uniform and
    ragged / graph-padded verify batches run without host sync. Where native
    addressing is slower than packing (see ``native_spec_decode_wins`` in
    flash_api.cpp), varlen_fwd packs Q and unpacks the output on device.
    """
    if cu_seqlens_q is None:
        cu_seqlens_q = torch.arange(0,
                                    (batch + 1) * q_len,
                                    q_len,
                                    dtype=torch.int32,
                                    device=q.device)
    need_out_copy = out is not None and out.stride(-1) != 1
    # .contiguous() copies out, so the copy back keeps its padded tail rows.
    out_arg = out.contiguous() if need_out_copy else out

    out_res, _ = torch.ops._vllm_fa2_C.varlen_fwd(
        q,
        k,
        v,
        out_arg,
        cu_seqlens_q,
        cu_seqlens_q,  # unused when paged; satisfies int32/device check
        seqused_k,
        None,
        block_table,
        None,  # alibi_slopes
        q_len,  # max_seqlen_q == spec_q_len enables native unpacked spec-Q
        max_seqlen_k,
        0.0,  # dropout_p
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        s_aux,
        False,  # zero_tensors
        False,  # causal: per-position limit applied via spec_q_len
        -1,
        -1,
        softcap,
        False,  # return_softmax
        None,  # gen
        None,  # num_splits
        False,  # is_mix_batch
        None,  # splits_per_seq
        None,  # work_list
        None,  # dynamic_causal
        None,  # bidir_range
        False,  # bidir_clamp
        q_len,  # spec_q_len
        0,  # num_sink_tokens
        split_seq_major,
    )
    if out is None:
        # Graph-padded tail rows are left unwritten; zero them in our output.
        is_padding = (torch.arange(q.shape[0], device=q.device)
                      >= cu_seqlens_q[-1])
        out_res.masked_fill_(is_padding.view(-1, 1, 1), 0)
    if need_out_copy:
        out.copy_(out_res)
        return out
    return out_res


def _spec_decode_varlen_fwd(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    block_table,
    max_seqlen_k,
    k_descale,
    v_descale,
    softmax_scale,
    s_aux,
    window_size,
    softcap,
    q_descale=None,
    split_seq_major=False,
    max_seqlen_q=None,
    uniform_q_len=False,
):
    """Run the split-K decode kernel once for a speculative-decode batch.

    Reads per-request query lengths from device ``cu_seqlens_q`` (no host
    sync), so both uniform and ragged / FULL-XPU-graph-padded verify batches
    work safely without assuming ``q_len == q.shape[0] // batch``.
    ``uniform_q_len`` is accepted for callers that know the batch is uniform;
    both paths compute the same metadata on device either way.
    """
    batch = cu_seqlens_q.numel() - 1
    total = q.shape[0]
    q_len = max_seqlen_q if max_seqlen_q is not None else (total // batch)

    num_heads_q, head_size = q.shape[1], q.shape[2]
    num_heads_kv = k.shape[2]
    device_index = (q.device.index if q.device.index is not None else
                    torch.xpu.current_device())
    if (_SPEC_DECODE_PACKED and window_size[0] == -1
            and window_size[1] == -1 and head_size <= 512
            and num_heads_q % num_heads_kv == 0
            and _spec_decode_packed_supported(device_index)):
        try:
            return _spec_decode_packed_varlen_fwd(
                q,
                k,
                v,
                out,
                batch,
                q_len,
                seqused_k,
                block_table,
                max_seqlen_k,
                k_descale,
                v_descale,
                softmax_scale,
                s_aux,
                softcap,
                q_descale,
                split_seq_major,
                cu_seqlens_q=cu_seqlens_q,
            )
        except RuntimeError as e:
            # The packed head group (q_len x GQA ratio) may lack a compiled
            # decode config; the expanded variant below may still have one.
            if "not compiled" not in str(e):
                raise

    # One decode query per token; the row order already matches q, so the
    # output needs no reordering. Token t of request b sees seqused_k[b] -
    # (cu_seqlens_q[b + 1] - 1 - t) keys; graph-padded tokens see none. One
    # kernel derives this from device cu_seqlens_q (no host sync, XPU-graph
    # safe) for uniform and ragged batches alike.
    if block_table.stride(-1) != 1:
        block_table = block_table.contiguous()
    cu_seqlens_q_spec, seqused_k_spec, block_table_spec = (
        torch.ops._vllm_fa2_C.spec_decode_expand_meta(
            cu_seqlens_q, seqused_k.to(torch.int32).contiguous(),
            block_table.to(torch.int32), total))

    out, _ = torch.ops._vllm_fa2_C.varlen_fwd(
        q,
        k,
        v,
        out,
        cu_seqlens_q_spec,
        cu_seqlens_q_spec,  # unused when paged; satisfies int32/device check
        seqused_k_spec,
        None,
        block_table_spec,
        None,  # alibi_slopes
        1,  # max_seqlen_q
        max_seqlen_k,
        0.0,  # dropout_p
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        s_aux,
        False,  # zero_tensors
        False,  # causal: handled by per-position seqused_k
        window_size[0],
        window_size[1],
        softcap,
        False,  # return_softmax
        None,  # gen
        None,  # num_splits (let the kernel pick via get_num_splits)
        False,  # is_mix_batch
        None,  # splits_per_seq
        None,  # work_list
        None,  # dynamic_causal
        None,  # bidir_range
        False,  # bidir_clamp
        1,  # spec_q_len
        0,  # num_sink_tokens
        split_seq_major,
    )
    # A row without visible keys (graph padding past cu_seqlens_q[-1], or a
    # request whose kv_len is below its q_len) attends to no value, so its
    # output is zero. XE2's single-split decode skips such rows instead of
    # writing them.
    return out.masked_fill_((seqused_k_spec == 0).view(-1, 1, 1), 0)


def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _as_int32_device_tensor(x, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.int32)
    return torch.tensor(x, device=device, dtype=torch.int32)


def _normalize_descale_tensor(
    descale: Optional[torch.Tensor],
    name: str,
) -> Optional[torch.Tensor]:
    if descale is None:
        return None

    assert descale.dtype in (torch.float32, torch.bfloat16, torch.float16), \
        f"{name} must be a float32 or bfloat16 or float16 scalar tensor view"
    # Same rule as is_single_value_broadcast_tensor in paged_decode_xe2.cpp.
    # Do not look at the storage: the tensor may share it with other weights.
    assert descale.numel() > 0 and all(
        s == 0 for n, s in zip(descale.shape, descale.stride())
        if n > 1), f"{name} must be view of single scalar tensor"

    if descale.dtype == torch.float32:
        return descale

    descale_scalar = descale.flatten()[0].to(dtype=torch.float32)
    return descale_scalar if descale.ndim == 0 else descale_scalar.expand(
        descale.shape)


def _kv_tile_from_block_size(block_size: int) -> int:
    # Mirror of paged_decode_utils.hpp::dispatch_by_page_size /
    # flash_api.cpp get_num_splits() / TileShapeQK<1>.
    # Supported block sizes: any positive multiple of 16. The previously
    # supported sizes keep their tile (multiples of 64 -> 64, 32 -> 32); every
    # other multiple of 16 (16, 48, 80, 96, 112, 160, ...) uses the _16 tile.
    if block_size % 64 == 0:
        return 64
    if block_size == 32:
        return 32
    return 16


def _min_blocks_for_split(kv_tile: int, tuned_cri: bool = False) -> int:
    # Mirror of XeFMHAFwdSplitKVKernel::kMinBlocksForSplit /
    # paged_decode_tuning::kMinTilesForSplit (4 on tuned 64-token CRI tiles).
    if tuned_cri and kv_tile == 64:
        return 4
    return 32 if kv_tile <= 64 else 128


def _infer_num_xe_cores(device: torch.device) -> int:
    # Prefer runtime query; fall back to 20 (Xe2/BMG default).
    try:
        props = torch.xpu.get_device_properties(device)
    except Exception:
        return 20
    subslice_count = getattr(props, "gpu_subslice_count", None)
    if subslice_count is not None and int(subslice_count) > 0:
        return int(subslice_count)
    slices = (getattr(props, "gpu_slices", None)
              or getattr(props, "num_slices", None)
              or getattr(props, "slices", None))
    subslices = (getattr(props, "gpu_subslices_per_slice", None)
                 or getattr(props, "num_subslices_per_slice", None)
                 or getattr(props, "subslices_per_slice", None))
    if slices is not None and subslices is not None:
        return max(1, int(slices) * int(subslices))
    return 20


def build_decode_split_plan(
    kv_lens,
    kv_tile: int,
    num_kv_splits: int,
    num_xe_cores: int,
    num_heads_kv: int,
    window_size_left: int = -1,
    head_size: int = 128,
    head_major: bool = False,
):
    """Produce (splits_per_seq, work_list) for the compact-grid decode kernel.

    Inputs
    ------
    kv_lens         : per-seq KV length in tokens (list or tensor).
                      A device tensor is copied to host on the eager path;
                      under XPUGraph capture a device tensor is rejected —
                      D2H sync is unsafe while capturing.
    kv_tile         : KV tile width in tokens (must equal the kernel's
                      get<1>(TileShapeQK{})).
    num_kv_splits   : global cap on per-seq split count (buffer dim).
    num_xe_cores    : Xe-core count used for the target-WG heuristic.
    num_heads_kv    : KV heads (workload is sliced across heads_kv heads).
    window_size_left: sliding-window size (-1 = unlimited). Tiles before the
                      window are skipped by the kernel, which offsets every
                      work item by its own `k_block0`, so the plan must only
                      partition the tiles that are actually inside the window.

    Returns
    -------
    splits_per_seq  : int32 cpu tensor [batch], 0 for empty rows (kv <= 0)
                      and >= 1 otherwise.
    work_list       : int32 cpu tensor [total_wgs, 4] of
                      (seq_idx, kv_tile_start, kv_tile_count, split_idx).

    Guarantees
    ----------
    - sum(splits_per_seq) == work_list.size(0) == total_wgs
    - For every emitted work item, kv_tile_count >= 1
    - Empty rows (kv_lens[i] <= 0) get splits_per_seq[i] == 0 and no work items
    - For each non-empty seq, the work items partition [0, kv_tiles) once
    - splits_per_seq[i] <= num_kv_splits (so Oaccum/softmax_lse_accum
      buffer indexing is safe)
    - splits_per_seq[i] folds in {single-split heuristic, balanced
      assignment, hard cap}; the kernel never needs to second-guess it.
    """
    if isinstance(kv_lens, torch.Tensor):
        if kv_lens.device.type != "cpu" and _is_xpu_capturing():
            raise RuntimeError(
                "build_decode_split_plan requires host-side kv_lens "
                f"(CPU tensor or list); got tensor on {kv_lens.device}. "
                "Pass host_kv_lens on CPU (or a Python list). Device→host "
                "sync is forbidden under XPUGraph capture.")
        kv_lens_list = kv_lens.to(dtype=torch.int32, device="cpu").tolist()
    else:
        kv_lens_list = [int(v) for v in kv_lens]

    # Mirror the kernel's k_block0: for decode all packed GQA heads sit at
    # position kv_len - 1, so a left window of W makes tiles before
    # (kv_len - 1 - W) / kv_tile unreachable. work_list tile indices are
    # relative to k_block0, matching `kv_split_offset = k_block0 + tile_start`.
    def _windowed_tiles(kv: int) -> int:
        if kv <= 0:
            return 0
        total = (kv + kv_tile - 1) // kv_tile
        if window_size_left >= 0:
            k_block0 = max(kv - 1 - window_size_left, 0) // kv_tile
            total -= k_block0
        return max(1, total)

    tiles_per_seq = [_windowed_tiles(kv) for kv in kv_lens_list]
    total_tiles = sum(tiles_per_seq)

    # Target: on 32-core CRI tuned buckets ((96, 128] and (192, 256] at
    # kv_tile == 64), head_size <= 128 (or dense head-major caches with
    # num_heads_kv > 2) scales to 4 streams per Xe core; head-major with
    # num_heads_kv <= 2 targets 2 streams per Xe core to avoid D=256 split-K
    # reduction overhead; strided/packed head_size > 128 caps target streams at
    # ~1.25x Xe cores to avoid DRAM tRAS bank thrashing.
    tuned_cri = (num_xe_cores >= 32 and kv_tile == 64
                 and ((96 < head_size <= 128) or (192 < head_size <= 256)))
    if tuned_cri:
        if head_size <= 128 or (head_major and num_heads_kv > 2):
            target_streams = num_xe_cores * 4
        elif head_major:
            target_streams = num_xe_cores * 2
        else:
            target_streams = (num_xe_cores * 5) // 4
    else:
        target_streams = num_xe_cores * 2
    min_wgs = max(1, target_streams // max(1, num_heads_kv))
    target_tiles_per_wg = max(4, total_tiles // min_wgs)

    # Mirror of the kernel's is_single_split heuristic: avoid split-reduce
    # for short sequences (numerical stability + overhead).
    min_blocks_for_split = _min_blocks_for_split(kv_tile, tuned_cri=tuned_cri)

    def _plan_splits(target: int):
        splits = [
            0 if n <= 0 else (1 if (n <= target or n < min_blocks_for_split
                                    or num_kv_splits <= 1) else min(
                                        (n + target - 1) // target,
                                        num_kv_splits, n))
            for n in tiles_per_seq
        ]
        max_load = max(
            ((n + s - 1) // s for n, s in zip(tiles_per_seq, splits) if s > 0),
            default=0,
        )
        return splits, sum(splits), max_load

    splits_per_seq, base_wgs, base_max_load = _plan_splits(target_tiles_per_wg)

    # Tighten target_tiles_per_wg to the longest sequence's post-split load so
    # slightly shorter sequences do not stay unsplit as stragglers, gated on a
    # strict drop in wgs * (max_load + 2) so lone outliers cannot double the
    # grid (invariant on uniform batches).
    if tiles_per_seq and num_kv_splits > 1:
        max_i = max(range(len(tiles_per_seq)), key=tiles_per_seq.__getitem__)
        max_tiles, max_splits = tiles_per_seq[max_i], splits_per_seq[max_i]
        if max_splits > 1:
            tight_target = max(4, (max_tiles + max_splits - 1) // max_splits)
            if tight_target < target_tiles_per_wg:
                t_splits, t_wgs, t_max = _plan_splits(tight_target)
                if t_wgs * (t_max + 2) < base_wgs * (base_max_load + 2):
                    splits_per_seq = t_splits

    work_items = []
    for i, (n_tiles, n_splits) in enumerate(zip(tiles_per_seq,
                                                splits_per_seq)):
        if n_splits <= 0:
            continue
        # Even partitioning: first `rem` splits get base+1 tiles, the rest
        # get base. Guarantees count >= 1 since 1 <= n_splits <= n_tiles.
        base, rem = divmod(n_tiles, n_splits)
        start = 0
        for s in range(n_splits):
            count = base + (1 if s < rem else 0)
            work_items.append([i, start, count, s])
            start += count

    splits_t = torch.tensor(splits_per_seq, dtype=torch.int32)
    work_t = torch.tensor(work_items, dtype=torch.int32).reshape(-1, 4)
    return splits_t, work_t


def is_head_major_kv_cache(k: torch.Tensor, v: torch.Tensor) -> bool:
    """Return True when paged K/V views ``[B, N, Hkv, D]`` store each KV head's
    page contiguously (e.g. ``lb2hnc``, ``2lbhnc``, ``lbhnc``, or ``lbhn2c``)
    rather than striding tokens across KV heads (token-major NHD)."""
    if k.ndim != 4 or v.ndim != 4:
        return False
    return ((k.stride(1) == k.size(-1) and v.stride(1) == v.size(-1))
            or (k.stride(2) > k.stride(1) and v.stride(2) > v.stride(1)))


def select_kv_cache_layout(
    *,
    is_fp8: bool,
    num_kv_heads: int,
    block_size: int,
    head_size: int = 128,
    head_size_v: Optional[int] = None,
    use_mla: bool = False,
    has_speculative_decode: bool = False,
) -> str:
    """Select the preferred physical KV cache layout for XE3 paged decode.

    Returns one of:
      - ``"lbhn2c"``: head-major packed ``[L, B, Hkv, N, 2 * D]``
        (``KVCacheLayout.LBHNC`` with default ``num_head_slots``)
      - ``"lb2hnc"``: head-major separate-plane ``[L, B, 2 * Hkv, N, D]``
        (``KVCacheLayout.LBHNC`` with ``num_head_slots = 2 * num_kv_heads``)
      - ``"nhd_packed"``: token-major packed ``[L, B, N, Hkv, 2 * D]``
        (``KVCacheLayout.LBNHC``, default)

    Selection is governed by ``packed_row_bytes = 2 * head_size * elem_bytes``
    relative to the 512 B ``kPackedKVPrefetch`` threshold (for symmetric
    non-MLA caches with ``num_kv_heads >= 2``, ``block_size in (32, 64)``, and
    ``packed_row_bytes <= 512``; all other cases default to ``"nhd_packed"``):
      - FP8 KV (1 B/elem):
        * ``packed_row_bytes == 512`` (``head_size == 256``) without
          speculative decoding: ``"lbhn2c"`` (512 B packed [K, V] rows match
          full DRAM/L2 burst width with ``kPackedKVPrefetch``).
        * Remaining FP8 cases with ``packed_row_bytes <= 512`` (``D < 256``
          such as ``D <= 128``, or speculative decoding where multi-Q-tile
          ``Q*K`` extends packed V L1 lifetime): ``"lb2hnc"``.
      - 16-bit KV (BF16/FP16, 2 B/elem):
        * ``packed_row_bytes <= 512`` (``D <= 128``) and token-major stride
          ``num_kv_heads * packed_row_bytes > 1024`` (e.g. ``D=128`` with
          ``Hkv >= 4``): ``"lbhn2c"``.
        * Token-major stride <= 1 KiB (or ``packed_row_bytes > 512``, e.g.
          ``D=256`` where ``kPackedKVPrefetch`` is disabled): ``"nhd_packed"``.
    """
    if head_size_v is None:
        head_size_v = head_size
    if (use_mla or head_size <= 0 or head_size != head_size_v
            or num_kv_heads < 2 or block_size not in (32, 64)):
        return "nhd_packed"

    elem_bytes = 1 if is_fp8 else 2
    packed_row_bytes = 2 * head_size * elem_bytes
    if packed_row_bytes > 512:
        return "nhd_packed"

    if is_fp8:
        if packed_row_bytes == 512 and not has_speculative_decode:
            return "lbhn2c"
        return "lb2hnc"

    if num_kv_heads * packed_row_bytes > 1024:
        return "lbhn2c"
    return "nhd_packed"


# Backward-compat shim: previously this returned only splits_per_seq.
def compute_splits_per_seq(
    kv_lens,
    kv_tile: int,
    num_kv_splits: int = 32,
    num_xe_cores: int = 20,
    num_heads_kv: int = 2,
) -> torch.Tensor:
    splits, _ = build_decode_split_plan(
        kv_lens, kv_tile, num_kv_splits, num_xe_cores, num_heads_kv)
    return splits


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
                   dtype: torch.dtype = torch.bfloat16,
                   return_softmax_lse: bool = False,
                   num_sink_tokens: int = 0,
                   bidir_range: Optional[torch.Tensor] = None,
                   bidir_clamp: bool = False):
    num_seqs = len(query_lens)
    block_tables = block_tables.cpu().numpy()
    if is_paged:
        _, block_size, num_kv_heads, head_size = key_cache.shape
        v_head_size = value_cache.shape[-1]
    else:
        _, num_kv_heads, head_size = key_cache.shape
        v_head_size = value_cache.shape[-1]

    if is_fp8_query:
        query = (query.to(torch.float32) * q_descale).to(dtype)

    outputs: list[torch.Tensor] = []
    lse_list: list[torch.Tensor] = []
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

        if is_fp8kv:
            k = (k.to(torch.float32) * k_descale).to(dtype)
            v = (v.to(torch.float32) * v_descale).to(dtype)
        attn = torch.einsum("qhd,khd->hqk", q, k).float()
        empty_mask = torch.ones(query_len, kv_len).to(attn.device)
        mask = torch.triu(empty_mask, diagonal=kv_len - query_len + 1).bool()
        # A query inside a bidirectional range also sees every key of the range.
        bidir_keep = None
        if bidir_range is not None:
            ranges = bidir_range[start_idx:start_idx + query_len].to(
                attn.device)
            q_pos = torch.arange(kv_len - query_len,
                                 kv_len,
                                 device=attn.device)
            k_pos = torch.arange(kv_len, device=attn.device)
            in_range = (ranges[:, 0] <= q_pos) & (q_pos <= ranges[:, 1])
            bidir_keep = (in_range[:, None] & (k_pos >= ranges[:, :1]) &
                          (k_pos <= ranges[:, 1:]))
            mask &= ~bidir_keep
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
            # Attention-sink tokens stay visible left of the window.
            mask_left[:, :num_sink_tokens] = False
            if bidir_keep is None:
                mask_local = mask_right | mask_left
            elif bidir_clamp:
                mask_local = (mask_right & ~bidir_keep) | mask_left
            else:
                mask_local = (mask_right | mask_left) & ~bidir_keep
            attn.masked_fill_(mask_local, float("-inf"))
        if soft_cap is not None:
            attn = soft_cap * torch.tanh(attn / soft_cap)
        if casual:
            attn.masked_fill_(mask, float("-inf"))
        if sink is not None:
            sink_expanded = sink.to(attn.dtype).view(sink.size()[0], 1,
                                      1).expand(attn.size()[0],
                                                attn.size()[1], 1)
            attn = torch.cat([attn, sink_expanded], dim=-1)
        if return_softmax_lse:
            # lse shape: [heads, query_len], matching the CUDA/upstream
            # FlashAttention (nheads, total_q) convention natively.
            lse = torch.logsumexp(attn, dim=-1)
            lse_list.append(lse)
        attn = torch.softmax(attn, dim=-1).to(v.dtype)
        if sink is not None:
            attn = attn[..., :-1]
        out = torch.einsum("hqk,khd->qhd", attn, v)

        outputs.append(out)
        start_idx += query_len
        start_idx_kv += kv_len

    out_tensor = torch.cat(outputs, dim=0)
    if return_softmax_lse:
        return out_tensor, torch.cat(lse_list, dim=1).float()
    return out_tensor


def flash_attn_varlen_func(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    cu_seqlens_k=None,  # only used for non-paged prefill
    seqused_k=None,
    q_v=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size: Optional[list[int]] = None,
    softcap=0.0,  # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    return_softmax_lse=False,
    out=None,
    # FA3 Only
    scheduler_metadata=None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    num_splits: int = 0,
    # Version selector
    fa_version: int = DEFAULT_FA_VERSION,
    s_aux: Optional[torch.Tensor] = None,
    num_splits_kv: Optional[int] = None,
    is_mix_batch: bool = True,
    host_kv_lens: Optional[torch.Tensor] = None,
    dynamic_causal: Optional[torch.Tensor] = None,
    bidir_range: Optional[torch.Tensor] = None,
    bidir_clamp: bool = False,
    split_seq_major: bool = False,
    num_decodes: Optional[int] = None,
    num_decode_tokens: Optional[int] = None,
    num_sink_tokens: int = 0,
    uniform_q_len: Optional[bool] = None,
):
    """
    FlashAttention interface for variable-length sequences, with optional
    paged KV cache support.

    Args:
        q, k, v: Query, key, value tensors.
        max_seqlen_q: Maximum query sequence length in the batch.
        cu_seqlens_q: Cumulative sequence lengths for queries.
        max_seqlen_k: Maximum key/value sequence length in the batch.
        cu_seqlens_k: Cumulative sequence lengths for keys/values when not
            using paged KV cache.
        seqused_k: Number of tokens used per sequence when using paged KV.
        host_kv_lens: Optional **host-side** (CPU tensor or list) per-seq KV
            lengths. If provided, this function uploads them as seqused_k and
            may build a decode split plan. Device tensors are rejected by the
            split planner (no D2H under XPUGraph capture).
        num_decodes / num_decode_tokens: Optional host-side counts for a
            mixed batch whose first ``num_decodes`` sequences are uniform
            spec decodes (``num_decode_tokens / num_decodes`` tokens each,
            the rest prefills). The decode part then takes the spec-decode
            path and only the prefills go through chunk prefill.
        block_table: Optional block table for paged KV cache.
        num_splits: Backend-specific split parameter (non-KV specific),
            typically used to control work partitioning in some FA versions.
        num_splits_kv: Optional number of splits applied to KV **blocks**
            when using paged KV cache. This is forwarded to the underlying
            C++ FlashAttention op as its ``num_splits`` parameter; the split
            unit is KV blocks, not individual tokens or pages.
        dynamic_causal: Optional int32 tensor with one entry per sequence.
            Nonzero entries use causal masking and zero entries use
            bidirectional attention. When provided, it overrides ``causal``.
        bidir_range: Optional int32 ``[num_query_tokens, 2]`` tensor, such as
            vLLM's ``mm_prefix_query_range_tensor``. Row ``i`` holds the
            absolute inclusive key range ``[start, end]`` (e.g. an image of a
            multimodal prefix-LM) containing query token ``i``, or
            ``(-1, -1)``. Such queries also attend to every key of their
            range. Requires ``causal=True`` and no ``num_sink_tokens``; the
            spec-decode fast path is skipped.
        bidir_clamp: Keep the ranges inside the sliding window (Gemma 4)
            instead of letting them extend it.
        split_seq_major: Paged decode with KV splits only. Order the split
            grid sequence-major (all splits of a sequence adjacent) instead of
            split-major. Useful when the batch is padded with empty sequences
            (e.g. CUDA-graph padding) so the active work-groups stay
            contiguous. Has no effect when there is a single split or a
            work list is used. Also forwarded to the speculative-decode
            fast path. XE3P (CRI / NVL_P) paged decode kernel only; on other
            devices it is ignored with a one-time warning.
        num_sink_tokens: StreamingLLM attention-sink tokens. With a sliding
            window (``window_size``), the first ``num_sink_tokens`` KV
            positions of every sequence stay visible in addition to the
            window; positions in both are counted once. Ignored without a
            window. Independent of ``s_aux`` (a learned per-head sink logit),
            and both can be combined. Only supported for paged decode
            (``max_seqlen_q == 1``) on XE3.
        uniform_q_len: Optional hint indicating whether every request in the
            batch is guaranteed to have the same query length equal to
            ``max_seqlen_q`` (with ``q.shape[0] == batch * max_seqlen_q``).
            Speculative decode reads per-request query lengths directly from
            device ``cu_seqlens_q`` without host sync either way, so ragged or
            graph-padded verify batches never depend on ``q.shape[0] //
            batch``.
    """
    if host_kv_lens is not None:
        if seqused_k is not None:
            raise ValueError("Provide only one of host_kv_lens and seqused_k")
        seqused_k = _as_int32_device_tensor(host_kv_lens, q.device)

    assert cu_seqlens_k is not None or seqused_k is not None, \
        "cu_seqlens_k or seqused_k must be provided"

    assert cu_seqlens_k is None or seqused_k is None, \
        "cu_seqlens_k and seqused_k cannot be provided at the same time"
    assert block_table is None or seqused_k is not None, \
        "when enable block_table, seqused_k is needed"
    assert block_table is not None or cu_seqlens_k is not None, \
        "when block_table is disabled, cu_seqlens_k is needed"

    if num_sink_tokens < 0:
        raise ValueError("num_sink_tokens must be >= 0")

    if bidir_range is not None:
        if not causal:
            raise ValueError("bidir_range requires causal=True")
        if dynamic_causal is not None:
            raise ValueError(
                "bidir_range cannot be combined with dynamic_causal")

    capturing = _is_xpu_capturing()
    if capturing and out is None:
        # Warn instead of raising: existing capture callers (including
        # upstream's graph-replay tests) capture without a preallocated
        # `out` and rely on the graph memory pool for the allocation.
        # Raising here aborted capture mid-region and leaked the capture
        # state into every later test in the process (the XPU generator
        # stayed in capturing mode, failing all subsequent randn calls).
        _logger.warning(
            "flash_attn_varlen_func: under XPUGraph capture without a "
            "preallocated `out` tensor; the primary output will be "
            "allocated inside the captured region. Pass `out` for "
            "capture-safe allocation.")

    if softmax_scale is None:
        softmax_scale = q.shape[-1]**(-0.5)
    q_descale = _normalize_descale_tensor(q_descale, "q_descale")
    k_descale = _normalize_descale_tensor(k_descale, "k_descale")
    v_descale = _normalize_descale_tensor(v_descale, "v_descale")
    # custom op does not support non-tuple input
    real_window_size: tuple[int, int]
    if window_size is None:
        real_window_size = (-1, -1)
    else:
        assert len(window_size) == 2
        real_window_size = (window_size[0], window_size[1])
    if (dynamic_causal is not None and real_window_size[1] == 0):
        real_window_size = (real_window_size[0], real_window_size[0])
    # Like varlen_fwd: without a sliding window every token is visible, so
    # sinks are a no-op and must not disable spec decode or split planning.
    if real_window_size == (-1, -1):
        num_sink_tokens = 0
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]

    if fa_version == 2:
        if num_splits > 1:
            raise NotImplementedError("FA2 does not support num_splits > 1")
        if scheduler_metadata is not None:
            raise NotImplementedError(
                "FA2 does not support scheduler_metadata")
        if (k_descale is not None
                and v_descale is None) or (k_descale is None
                                           and v_descale is not None):
            raise NotImplementedError(
                "FA2 only supports both KV cache descaled")

        batch = cu_seqlens_q.numel() - 1
        # Speculative-decoding fast path conditions.
        # TODO: We could also support the case where q_descale is not None.
        spec_eligible = (block_table is not None and causal
                         and dynamic_causal is None and bidir_range is None
                         and num_sink_tokens == 0 and not return_softmax_lse
                         and softcap == 0.0 and alibi_slopes is None
                         and q_v is None and q_descale is None
                         and scheduler_metadata is None
                         and seqused_k is not None)
        # Mixed batch (e.g. 1 prefill + 3 spec decodes): the caller orders
        # decodes first and passes host-side counts, so the uniform decode
        # head of the batch can take the spec-decode path below while the
        # remaining sequences go through chunk prefill. No device sync.
        if (spec_eligible and num_decodes is not None
                and num_decode_tokens is not None
                and 0 < num_decodes < batch
                and num_decode_tokens % num_decodes == 0
                and 1 < num_decode_tokens // num_decodes
                <= _SPEC_DECODE_MAX_QLEN):
            dec_seqs, dec_tokens = num_decodes, num_decode_tokens
            if out is None:
                # Contiguous rows with V's head size (MLA's V is narrower).
                out = torch.empty(
                    (q.shape[0], q.shape[1], v.shape[-1]),
                    dtype=torch.half if q.element_size() == 1 else q.dtype,
                    device=q.device)
            common = dict(dropout_p=dropout_p, softmax_scale=softmax_scale,
                          causal=causal, window_size=window_size,
                          softcap=softcap, q_descale=q_descale,
                          k_descale=k_descale, v_descale=v_descale,
                          fa_version=fa_version, s_aux=s_aux)
            flash_attn_varlen_func(q[:dec_tokens],
                                   k,
                                   v,
                                   dec_tokens // dec_seqs,
                                   cu_seqlens_q[:dec_seqs + 1],
                                   max_seqlen_k,
                                   seqused_k=seqused_k[:dec_seqs],
                                   block_table=block_table[:dec_seqs],
                                   out=out[:dec_tokens],
                                   split_seq_major=split_seq_major,
                                   uniform_q_len=True,
                                   **common)
            # seqused_k already holds any host_kv_lens; pass only one of them.
            flash_attn_varlen_func(
                q[dec_tokens:],
                k,
                v,
                max_seqlen_q,
                cu_seqlens_q[dec_seqs:] - dec_tokens,
                max_seqlen_k,
                seqused_k=seqused_k[dec_seqs:],
                block_table=block_table[dec_seqs:],
                out=out[dec_tokens:],
                num_splits_kv=num_splits_kv,
                is_mix_batch=is_mix_batch,
                **common)
            return out

        # Compute per-seq splits and work_list on host, upload to device.
        # Only enable for decode (max_seqlen_q == 1) with paged KV cache,
        # multi-seq batches, and global num_splits_kv > 1.
        # build_decode_split_plan refuses device tensors only while
        # capturing; on the eager path it copies them to host itself.
        splits_per_seq_dev = None
        work_list_dev = None
        if (block_table is not None and host_kv_lens is not None
                and num_splits_kv is not None and num_splits_kv > 1
                and max_seqlen_q == 1 and num_sink_tokens == 0):
            block_size = k.size(1)
            kv_tile = _kv_tile_from_block_size(block_size)
            num_xe_cores = _infer_num_xe_cores(q.device)
            num_heads_kv = k.size(2)
            # Mirror flash_api.cpp: any window bound enables local masking,
            # and an unbounded left edge is normalized to max_seqlen_k.
            if real_window_size[0] != -1 or real_window_size[1] != -1:
                eff_window_left = (max_seqlen_k if real_window_size[0] == -1
                                   else real_window_size[0])
            else:
                eff_window_left = -1
            splits_cpu, work_list_cpu = build_decode_split_plan(
                host_kv_lens,
                kv_tile=kv_tile,
                num_kv_splits=num_splits_kv,
                num_xe_cores=num_xe_cores,
                num_heads_kv=num_heads_kv,
                window_size_left=eff_window_left,
                head_size=q.size(-1),
                head_major=is_head_major_kv_cache(k, v),
            )
            if work_list_cpu.numel() > 0:
                splits_per_seq_dev = splits_cpu.to(
                    device=q.device, non_blocking=True)
                work_list_dev = work_list_cpu.to(
                    device=q.device, non_blocking=True)

        use_spec_decode = False
        try:
            # Speculative-decoding fast path: redirect small, causal,
            # paged query batches to the split-K decode kernel. See the
            # comment on _SPEC_DECODE_MAX_QLEN above for the rationale.
            use_spec_decode = (spec_eligible and batch > 0
                               and q.shape[0] > 0
                               and 1 < max_seqlen_q <= _SPEC_DECODE_MAX_QLEN)
            if use_spec_decode:
                is_uniform = (uniform_q_len is True
                              and q.shape[0] == batch * max_seqlen_q)
                return _spec_decode_varlen_fwd(
                    q,
                    k,
                    v,
                    out,
                    cu_seqlens_q,
                    seqused_k,
                    block_table,
                    max_seqlen_k,
                    k_descale,
                    v_descale,
                    softmax_scale,
                    s_aux,
                    real_window_size,
                    softcap,
                    q_descale,
                    split_seq_major=split_seq_major,
                    max_seqlen_q=max_seqlen_q,
                    uniform_q_len=is_uniform,
                )

            out, softmax_lse = torch.ops._vllm_fa2_C.varlen_fwd(
                q,
                k,
                v,
                out,
                cu_seqlens_q,
                # cu_seqlens_k is unused when seqused_k/block_table is given;
                # reuse cu_seqlens_q to satisfy the int32/device check.
                cu_seqlens_q if cu_seqlens_k is None else cu_seqlens_k,
                seqused_k,
                None,
                block_table,
                alibi_slopes,
                max_seqlen_q,
                max_seqlen_k,
                dropout_p,
                q_descale,
                k_descale,
                v_descale,
                softmax_scale,
                s_aux,
                False,
                causal,
                real_window_size[0],
                real_window_size[1],
                softcap,
                return_softmax_lse,
                None,
                num_splits_kv,
                is_mix_batch,
                splits_per_seq_dev,
                work_list_dev,
                dynamic_causal,
                bidir_range,
                bidir_clamp,
                1,  # spec_q_len
                num_sink_tokens,
                split_seq_major,
            )
        except RuntimeError as e:
            if "not compiled" not in str(e) or dynamic_causal is not None:
                raise
            # Missing AOT shape: fail closed by default. Opt into the slow
            # PyTorch path with VLLM_XPU_ATTN_ALLOW_FALLBACK=1 (eager only;
            # XPUGraph capture always refuses). When fallback is allowed,
            # emit the notice once per unique missing config and write
            # it straight to stderr.
            #
            # Spec-decode-eligible batches are the exception: they keep
            # the upstream fallback even by default. The fast path is an
            # optimization layered on decode, speculative verification
            # downstream already guards correctness, and the fallback's
            # padded-row preservation is what verification relies on
            # (see test_spec_decode_varlen_kernel_error upstream).
            msg = (
                "XPU kernel not compiled for this config, falling back "
                "to PyTorch reference attention. Performance will be "
                "significantly degraded.\n"
                "To fix: rebuild with the config line shown above.\n"
                "If this is unexpected, report at: "
                "https://github.com/vllm-project/vllm-xpu-kernels/issues/364\n"
                f"Original error: {e}")
            if _should_fail_closed() and not use_spec_decode:
                raise RuntimeError(
                    "Fail-closed attention (default): refusing PyTorch "
                    "attention fallback. Set VLLM_XPU_ATTN_ALLOW_FALLBACK=1 "
                    "to opt in for eager debug only (ignored under "
                    "XPUGraph capture). " + msg) from e
            if str(e) not in _warned_missing_configs:
                _warned_missing_configs.add(str(e))
                _logger.warning(msg)
                print("[vllm_xpu_kernels] " + msg, file=sys.stderr,
                      flush=True)
            fallback_out, softmax_lse = _fallback_varlen_attn(
                q, k, v, cu_seqlens_q, cu_seqlens_k, seqused_k,
                block_table, softmax_scale, causal,
                real_window_size, softcap,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                s_aux=s_aux,
                return_softmax_lse=return_softmax_lse,
                num_sink_tokens=num_sink_tokens,
                bidir_range=bidir_range,
                bidir_clamp=bidir_clamp,
            )
            if out is None and fallback_out.shape[0] == q.shape[0]:
                out = fallback_out
            else:
                if out is None:
                    out = fallback_out.new_empty(
                        (q.shape[0], *fallback_out.shape[1:]))
                num_valid_tokens = fallback_out.shape[0]
                out[:num_valid_tokens].copy_(fallback_out)
                out[num_valid_tokens:].zero_()
    else:
        raise NotImplementedError("not support yet")
    return (out, softmax_lse) if return_softmax_lse else (out)


def _fallback_varlen_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    block_table: Optional[torch.Tensor],
    scale: float,
    causal: bool,
    window_size: tuple[int, int],
    softcap: float,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    s_aux: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
    num_sink_tokens: int = 0,
    bidir_range: Optional[torch.Tensor] = None,
    bidir_clamp: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """PyTorch reference fallback when XPU kernel is not compiled."""
    cu_q = cu_seqlens_q.cpu().tolist()
    num_seqs = len(cu_q) - 1
    query_lens = [cu_q[i + 1] - cu_q[i] for i in range(num_seqs)]

    # The kernel API accepts k/v_descale as (num_seqs, num_kv_heads) views of
    # a single scalar (all strides == 0).  ref_paged_attn expects a scalar
    # that broadcasts with (kv_len, num_kv_heads, head_size).
    if k_descale is not None:
        k_descale = k_descale.flatten()[0]
    if v_descale is not None:
        v_descale = v_descale.flatten()[0]
    if q_descale is not None:
        q_descale = q_descale.flatten()[0]

    _fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2,
                   torch.float8_e4m3fnuz, torch.float8_e5m2fnuz)
    # Determine if KV cache is FP8 and needs dequantization
    is_fp8kv = k_descale is not None and k.dtype in _fp8_dtypes
    # Determine if the query is FP8 and needs dequantization
    is_fp8_query = q.dtype in _fp8_dtypes
    # Infer the compute dtype from query (if query is also fp8, fall back to
    # float16 as the compute type)
    compute_dtype = torch.float16 if is_fp8_query else q.dtype

    is_paged = block_table is not None and seqused_k is not None

    if is_paged:
        kv_lens = seqused_k.cpu().tolist()
        result = ref_paged_attn(
            query=q,
            key_cache=k,
            value_cache=v,
            query_lens=query_lens,
            kv_lens=kv_lens,
            block_tables=block_table,
            scale=scale,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            soft_cap=softcap if softcap > 0.0 else None,
            is_paged=True,
            casual=causal,
            sink=s_aux,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            is_fp8kv=is_fp8kv,
            is_fp8_query=is_fp8_query,
            dtype=compute_dtype,
            return_softmax_lse=return_softmax_lse,
            num_sink_tokens=num_sink_tokens,
            bidir_range=bidir_range,
            bidir_clamp=bidir_clamp,
        )
    else:
        cu_k = cu_seqlens_k.cpu().tolist()
        kv_lens = [cu_k[i + 1] - cu_k[i] for i in range(num_seqs)]
        result = ref_paged_attn(
            query=q,
            key_cache=k,
            value_cache=v,
            query_lens=query_lens,
            kv_lens=kv_lens,
            block_tables=torch.zeros((num_seqs, 1), dtype=torch.int32,
                                     device=q.device),
            scale=scale,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
            soft_cap=softcap if softcap > 0.0 else None,
            is_paged=False,
            casual=causal,
            sink=s_aux,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            is_fp8kv=is_fp8kv,
            is_fp8_query=is_fp8_query,
            dtype=compute_dtype,
            return_softmax_lse=return_softmax_lse,
            num_sink_tokens=num_sink_tokens,
            bidir_range=bidir_range,
            bidir_clamp=bidir_clamp,
        )

    if return_softmax_lse:
        return result[0], result[1]
    return result, None
