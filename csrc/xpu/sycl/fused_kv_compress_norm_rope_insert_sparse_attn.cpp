// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// SYCL port of the DeepSeek-V4 sparse-attention KV insert kernel (fp8mix
// output).
//
// cr=4: one work-group per token gathers the 8-position window with an online
// softmax, then applies RMSNorm, RoPE and the fp8 quantized cache store.
// cr=128: a split kernel pools the 128-position window into an fp32 scratch;
// the last split of each token then applies RMSNorm, RoPE and the store.
//
// Data layout contract: fp8 NOPE + bf16 rope tail + UE8M0 scales.

#include "ops.h"
#include "utils.h"

#include <ATen/DeviceGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <type_traits>
#include "sycl_launch.h"

// File-local constants, at global scope rather than inside `namespace vllm`:
// both the kernel class and the host-side validation need them, and a
// `vllm::` prefix would make TU-local values look like shared project symbols.
namespace {
constexpr float kE4m3FnMax = 448.0f;
constexpr float kUe8m0ExpBias = 127.0f;
constexpr float kQuantAbsmaxFloor = 1.0e-4f;
// Cache layout: 512-wide head, NOPE quantized in 64-element blocks.
constexpr int kSparseHeadSize = 512;
constexpr int kSparseQuantBlock = 64;
// Elements a work-item owns, and therefore the granularity at which the NOPE
// payload is written. Must match the kernel's PER_WI.
constexpr int kSparseStoreQuad = 4;
}  // namespace

namespace vllm {

// cr=128 work is sparse (one token in 128 closes a window) and the per-token
// work is heavy, so the cr=128 kernels launch a bounded number of slots instead
// of one work-group per token: each slot owns a contiguous token range, picks
// out its boundary tokens with a sub-group bitmask and processes only those.
constexpr int kC128Ratio = 128;

// Launch shape for the cr=128 kernels, tuned on CRI (VLLMZ-3510):
// - up to 8192 tokens (decode / serving-size prefill) the job is latency
//   bound: few slots keep the empty-launch cost low, and each boundary token
//   is split along the head to spread its window load. Up to 128 tokens
//   (decode batches, where most calls have no boundary) the last split also
//   stores the token, making the call a single launch; per-token counters,
//   which return to zero on their own, find the last split. Beyond that, the
//   slot storing inline serializes calls in which neighbouring tokens close a
//   window (CRI, 32 such tokens of 256: 56 against 40 us), so the separate
//   store below is used;
// - above that the job is bandwidth bound (~1 boundary per 128 tokens, 512
//   KiB of state each): ~1 boundary per 8 slots, and one work-group reads a
//   whole state row once slots alone fill the device.
// Without fusion a second kernel stores: storing inline stalls the next
// window's loads, which costs more than the extra launch once boundaries are
// many. Up to kC128SmallTokens it runs one work-group per token, so a call in
// which many tokens close a window (e.g. equal-length requests) stores them in
// parallel instead of serially per slot.
// Off CRI (e.g. BMG), the 2-split pool and the fused store are slow once a call
// has more than a few tokens. Up to 32 tokens each boundary token is split 16
// ways over 8 slots, which keeps the boundary-free calls cheap, and up to 24
// tokens the store is fused (BMG, no boundary in 16 tokens: 1.7 against 2.4
// us; every token a boundary: 37 against 31). Beyond that it is split 8 ways
// over one slot per 8 tokens, so that calls in which many tokens close a
// window keep the device busy.
// From 129 to kC128CompactTokens tokens, the scan of contiguous slots costs
// more than the window pooling in a call that closes few windows (decode
// batches; BMG, no boundary in 1024 tokens: 10.6 against 2.8 us for the
// per-token kernel). There each of kC128CompactGroups work-groups finds all
// boundary tokens of the call and they share out the (token, split) items,
// with the store fused. On BMG, once more than kNonCriDeferTokens tokens close
// a window, the inline store stalls the next window's loads, so those tokens
// are listed for a store kernel that follows (and exits at once when the list
// is empty). 1024 tokens, BMG: no boundary 2.5 us, one 10.7 (per-token kernel
// 51), all 1517 (1280); CRI: 1.9, 9.2 (49), 469 (530).
struct C128LaunchShape {
  int64_t slots;
  int64_t splits;
  bool fuse_store;
  bool compact = false;
  // compact only: with more boundary tokens than this, their store is deferred
  // to a separate kernel; negative never defers.
  int defer_limit = -1;
};

constexpr int64_t kC128SmallTokens = 8192;
constexpr int64_t kC128CompactTokens = 1024;

inline C128LaunchShape c128_launch_shape(int64_t num_tokens, bool is_cri) {
  constexpr int64_t kFusedTokens = 128;
  constexpr int64_t kC128CompactGroups = 64;
  constexpr int kNonCriDeferTokens = 8;
  if (num_tokens > kFusedTokens && num_tokens <= kC128CompactTokens) {
    return {
        kC128CompactGroups,
        is_cri ? 2 : 8,
        true,
        true,
        is_cri ? -1 : kNonCriDeferTokens};
  }
  constexpr int64_t kSmallTokens = kC128SmallTokens;
  constexpr int64_t kSmallSlots = 32;
  constexpr int64_t kTokensPerSlot = 16;
  constexpr int64_t kLargeSlots = 16384;
  constexpr int64_t kNonCriManySlotTokens = 8;
  constexpr int64_t kNonCriFusedTokens = 24;
  constexpr int64_t kNonCriFewTokens = 32;
  constexpr int64_t kNonCriFewSlots = 8;
  constexpr int64_t kNonCriTokensPerSlot = 8;
  if (!is_cri && num_tokens > kNonCriManySlotTokens &&
      num_tokens <= kSmallTokens) {
    if (num_tokens <= kNonCriFewTokens) {
      return {kNonCriFewSlots, 16, num_tokens <= kNonCriFusedTokens};
    }
    return {
        (num_tokens + kNonCriTokensPerSlot - 1) / kNonCriTokensPerSlot,
        8,
        false};
  }
  if (num_tokens <= kSmallTokens) {
    return {
        std::min(num_tokens, kSmallSlots),
        num_tokens <= 8 ? 16 : 2,
        num_tokens <= kFusedTokens};
  }
  const int64_t slots = std::min(num_tokens / kTokensPerSlot, kLargeSlots);
  return {slots, slots < kLargeSlots ? 2 : 1, false};
}

inline bool is_c128_boundary(
    int64_t t,
    const int64_t* slot_mapping,
    const int64_t* positions,
    const int64_t* kv_slot_mapping) {
  // All three loads are issued before any test.
  const int64_t slot = slot_mapping[t];
  const int64_t position = positions[t];
  const int64_t kv_slot = kv_slot_mapping[t];
  return (slot >= 0) & (position >= 0) & ((position + 1) % kC128Ratio == 0) &
         (kv_slot >= 0);
}

constexpr int kC128ScanWidth = 32;

// Bit k is set iff token base + k (k < kC128ScanWidth) is a boundary token.
// Every sub-group of a work-group reads the same tokens and gets the same mask,
// so looping over its bits is uniform across the work-group.
inline uint32_t c128_boundary_mask(
    sycl::sub_group sg,
    int64_t base,
    int64_t hi,
    const int64_t* slot_mapping,
    const int64_t* positions,
    const int64_t* kv_slot_mapping) {
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int64_t t = base + lane;
  const bool hit =
      t < hi && is_c128_boundary(t, slot_mapping, positions, kv_slot_mapping);
  return sycl::reduce_over_group(
      sg, hit ? (1u << lane) : 0u, sycl::bit_or<uint32_t>());
}

// The boundary tokens of a whole call of at most kC128CompactTokens tokens, as
// found by every work-group on its own: lane c of each sub-group holds the mask
// of chunk c (tokens [32 c, 32 c + 32)) and the number of boundary tokens in
// earlier chunks. Up to kC128RedundantChunks chunks every sub-group scans all
// of them, so no barrier precedes the exit of a call without boundaries;
// beyond that the sub-groups share the scan through SLM.
struct C128Compact {
  uint32_t mask;
  uint32_t start;
  uint32_t total;
};

constexpr int kC128RedundantChunks = 4;

inline C128Compact c128_compact(
    sycl::nd_item<1> it,
    int64_t num_tokens,
    const int64_t* slot_mapping,
    const int64_t* positions,
    const int64_t* kv_slot_mapping) {
  constexpr int kMaxChunks = kC128CompactTokens / kC128ScanWidth;
  static_assert(kMaxChunks <= kC128ScanWidth);
  struct masks_t {
    uint32_t v[kMaxChunks];
  };
  const auto sg = it.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int num_chunks =
      static_cast<int>((num_tokens + kC128ScanWidth - 1) / kC128ScanWidth);
  uint32_t mask = 0;
  if (num_chunks <= kC128RedundantChunks) {
    bool hit[kC128RedundantChunks];
#pragma unroll
    for (int c = 0; c < kC128RedundantChunks; ++c) {
      // Clamped rather than guarded, so all loads are in flight at once.
      const int64_t t = static_cast<int64_t>(c) * kC128ScanWidth + lane;
      hit[c] = is_c128_boundary(
                   sycl::min(t, num_tokens - 1),
                   slot_mapping,
                   positions,
                   kv_slot_mapping) &
               (t < num_tokens);
    }
#pragma unroll
    for (int c = 0; c < kC128RedundantChunks; ++c) {
      if (c < num_chunks) {
        const uint32_t m = sycl::reduce_over_group(
            sg, hit[c] ? (1u << lane) : 0u, sycl::bit_or<uint32_t>());
        if (lane == c) mask = m;
      }
    }
  } else {
    auto& masks = *sycl::ext::oneapi::group_local_memory_for_overwrite<masks_t>(
        it.get_group());
    const int num_groups =
        static_cast<int>(it.get_local_range(0)) / kC128ScanWidth;
    for (int c = static_cast<int>(it.get_local_id(0)) / kC128ScanWidth;
         c < num_chunks;
         c += num_groups) {
      const uint32_t m = c128_boundary_mask(
          sg,
          static_cast<int64_t>(c) * kC128ScanWidth,
          num_tokens,
          slot_mapping,
          positions,
          kv_slot_mapping);
      if (lane == 0) masks.v[c] = m;
    }
    sycl::group_barrier(it.get_group());
    mask = lane < num_chunks ? masks.v[lane] : 0u;
  }
  const uint32_t count = sycl::popcount(mask);
  const uint32_t start =
      sycl::exclusive_scan_over_group(sg, count, sycl::plus<uint32_t>());
  const uint32_t total =
      sycl::group_broadcast(sg, start + count, kC128ScanWidth - 1);
  return {mask, start, total};
}

// The token of boundary b (b < total) of a c128_compact() result.
inline int
c128_compact_token(sycl::sub_group sg, const C128Compact& c, uint32_t b) {
  const int lane = static_cast<int>(sg.get_local_linear_id());
  // Empty chunks share the start of the next one.
  const int owner = sycl::reduce_over_group(
      sg, c.start <= b ? lane : 0, sycl::maximum<int>());
  uint32_t m = sycl::select_from_group(sg, c.mask, owner);
  for (uint32_t r = b - sycl::select_from_group(sg, c.start, owner); r != 0;
       --r)
    m &= m - 1;
  return owner * kC128ScanWidth + sycl::ctz(m);
}

// Runtime-parameterized fp8mix kernel: compress_ratio, overlap and
// rope_head_dim are plain arguments, so one instantiation covers every layer
// shape.
// WT is the RMSNorm weight scalar type (float or bfloat16); it is upcast to
// fp32 per-element inside the kernel.
// FROM_SCRATCH: the pooled head was already produced by the cr=128 gather
// kernel; read it from `compressed` instead of gathering the window here.
template <typename WT, bool FROM_SCRATCH = false>
class sparse_kv_insert_fp8mix_generic_kernel {
 public:
  static constexpr int HEAD_SIZE = kSparseHeadSize;
  static constexpr int WG_SIZE = 128;
  static constexpr int SG_SIZE = 32;
  static constexpr int PER_WI = HEAD_SIZE / WG_SIZE;  // 4
  static constexpr int QUANT_BLOCK = kSparseQuantBlock;
  using wi_vec_t = sycl::vec<float, PER_WI>;
  static constexpr float FP8_MAX = kE4m3FnMax;
  static constexpr float INV_FP8_MAX = 1.0f / FP8_MAX;
  static constexpr float NEG_LARGE = -1.0e30f;

  using bf16_t = sycl::ext::oneapi::bfloat16;
  using fp8_t = at::Float8_e4m3fn;

  // The PER_WI quantized bytes a work-item produces, stored as one unit.
  // A byte array with explicit alignment rather than a packed integer, so no
  // byte-order assumption is made.
  struct alignas(PER_WI) fp8_quad {
    uint8_t v[PER_WI];
  };

  // Block ids covering one gather range, staged in SLM (see the prefetch in
  // operator()). The range spans n_gather = (1 + overlap) * compress_ratio
  // consecutive positions, so it touches at most n_gather blocks (the bound is
  // reached only at state_cache block size 1). The host restricts the op to
  // cr=4/overlap=1 and cr=128/overlap=0, so n_gather is 8 or 128 and this
  // bound always holds — no fallback path is needed.
  static constexpr int MAX_BT_PREFETCH = 128;

  // Only the block ids need to cross work-items. The per-token metadata is
  // re-read by every work-item (same address, so the loads coalesce) and the
  // normalized head stays in registers (see the quantization phase).
  struct local_mem_t {
    int32_t blocks[MAX_BT_PREFETCH];
  };

  sparse_kv_insert_fp8mix_generic_kernel(
      const float* state_cache,
      int64_t state_cache_stride0,
      int64_t state_cache_stride1,
      int state_width,
      const int32_t* token_to_req,
      const int64_t* positions,
      const int64_t* slot_mapping,
      const int32_t* block_table,
      int64_t block_table_stride0,
      int state_cache_block_size,
      const WT* rms_w,
      float rms_eps,
      const float* cos_sin_cache,
      int64_t cos_sin_stride0,
      uint8_t* k_cache,
      const int64_t* kv_slot_mapping,
      int kv_cache_block_size,
      int64_t kv_block_stride,
      int token_stride,
      int scale_dim,
      int compress_ratio,
      int overlap,
      int rope_head_dim,
      const float* compressed = nullptr,
      int64_t num_tokens = 0,
      int64_t tokens_per_slot = 0,
      const int32_t* deferred = nullptr)
      : state_cache_(state_cache),
        state_cache_stride0_(state_cache_stride0),
        state_cache_stride1_(state_cache_stride1),
        state_width_(state_width),
        token_to_req_(token_to_req),
        positions_(positions),
        slot_mapping_(slot_mapping),
        block_table_(block_table),
        block_table_stride0_(block_table_stride0),
        state_cache_block_size_(state_cache_block_size),
        rms_w_(rms_w),
        rms_eps_(rms_eps),
        cos_sin_cache_(cos_sin_cache),
        cos_sin_stride0_(cos_sin_stride0),
        k_cache_(k_cache),
        kv_slot_mapping_(kv_slot_mapping),
        kv_cache_block_size_(kv_cache_block_size),
        kv_block_stride_(kv_block_stride),
        token_stride_(token_stride),
        scale_dim_(scale_dim),
        compress_ratio_(compress_ratio),
        overlap_(overlap),
        rope_head_dim_(rope_head_dim),
        compressed_(compressed),
        num_tokens_(num_tokens),
        tokens_per_slot_(tokens_per_slot),
        deferred_(deferred) {}

  [[sycl::reqd_sub_group_size(SG_SIZE)]] void
  operator()(sycl::nd_item<1> it) const {
    if constexpr (FROM_SCRATCH) {
      static_assert(SG_SIZE == kC128ScanWidth);
      if (deferred_ != nullptr) {
        // The boundary tokens whose store the cr=128 pool kernel deferred.
        const int n = deferred_[0];
        for (int b = it.get_group(0); b < n; b += it.get_group_range(0)) {
          const int token = deferred_[1 + b];
          process(it, token, it.get_local_id(0), positions_[token]);
        }
        return;
      }
      // One token range per work-group; see c128_boundary_mask().
      const int64_t lo = it.get_group(0) * tokens_per_slot_;
      const int64_t hi = sycl::min(lo + tokens_per_slot_, num_tokens_);
      for (int64_t base = lo; base < hi; base += kC128ScanWidth) {
        const auto sg = it.get_sub_group();
        uint32_t mask = c128_boundary_mask(
            sg, base, hi, slot_mapping_, positions_, kv_slot_mapping_);
        const int64_t lane_pos = positions_[sycl::min(
            base + static_cast<int64_t>(sg.get_local_linear_id()), hi - 1)];
        while (mask != 0) {
          const int k = sycl::ctz(mask);
          process(
              it,
              static_cast<int>(base) + k,
              it.get_local_id(0),
              sycl::select_from_group(sg, lane_pos, k));
          mask &= mask - 1;
        }
      }
    } else {
      process(it, it.get_group(0), it.get_local_id(0));
    }
  }

  // Normalizes, rotates, quantizes and stores one token. Work-items lid <
  // WG_SIZE own PER_WI channels each; a larger caller work-group (the cr=128
  // gather kernel) passes the rest too, and they only join the collectives.
  void process(
      sycl::nd_item<1> it,
      int token,
      int lid,
      int64_t boundary_position = -1) const {
    const bool head_wi = lid < WG_SIZE;
    const int dim_base = (lid % WG_SIZE) * PER_WI;

    int64_t position;
    int64_t kv_slot_idx;
    [[maybe_unused]] int32_t req_idx = 0;
    if constexpr (FROM_SCRATCH) {
      // The caller found `token` with c128_boundary_mask(), so it is a
      // boundary at boundary_position: no metadata round trip before the loads.
      position = boundary_position;
      kv_slot_idx = kv_slot_mapping_[token];
    } else {
      // Uniform addresses across the work-group, so these coalesce to one
      // cache line each; SLM staging would only add a barrier.
      const int64_t slot_id = slot_mapping_[token];
      position = positions_[token];
      kv_slot_idx = kv_slot_mapping_[token];
      req_idx = token_to_req_[token];

      const bool should_store =
          (slot_id >= 0) && (position >= 0) &&
          (((position + 1) % static_cast<int64_t>(compress_ratio_)) == 0) &&
          (kv_slot_idx >= 0);

      // Uniform across the work-group, so the whole group returns together,
      // before touching SLM. At 1/cr density this skips most of the work.
      if (!should_store) return;
    }

    float ckv[PER_WI];
    if constexpr (FROM_SCRATCH) {
      const wi_vec_t v = *reinterpret_cast<const wi_vec_t*>(
          compressed_ + static_cast<int64_t>(token) * HEAD_SIZE + dim_base);
#pragma unroll
      for (int j = 0; j < PER_WI; ++j) {
        ckv[j] = v[j];
      }
    } else {
      gather_window(it, lid, dim_base, position, req_idx, ckv);
    }

    // ========================================================================
    // PHASE 2: RMSNorm (sum of squares reduced across the whole work-group)
    // ========================================================================

    // Issued before the reduction: it does not depend on the reduced value, and
    // reduce_over_group's barriers would otherwise fence this load after it.
    float w[PER_WI];
#pragma unroll
    for (int j = 0; j < PER_WI; ++j) {
      w[j] = static_cast<float>(rms_w_[dim_base + j]);
    }

    // RoPE cos/sin, loaded here for the same reason. should_store gives
    // position == m * cr - 1, so (position / cr) * cr reduces to
    // position + 1 - cr; no 64-bit div/mul needed.
    const int nope_head_dim = HEAD_SIZE - rope_head_dim_;
    const int nope_pairs = nope_head_dim / 2;
    const int half_rope = rope_head_dim_ / 2;
    const int64_t compressed_pos =
        position + 1 - static_cast<int64_t>(compress_ratio_);
    const float* rope_base = cos_sin_cache_ + compressed_pos * cos_sin_stride0_;
    float cv[PER_WI / 2], sv[PER_WI / 2];
#pragma unroll
    for (int p = 0; p < PER_WI / 2; ++p) {
      // pair_idx < HEAD_SIZE / 2 == nope_pairs + half_rope, so a non-negative
      // rope_pair_local is already below half_rope.
      const int rope_pair_local = (dim_base / 2) + p - nope_pairs;
      cv[p] = rope_pair_local >= 0 ? rope_base[rope_pair_local] : 1.f;
      sv[p] =
          rope_pair_local >= 0 ? rope_base[half_rope + rope_pair_local] : 0.f;
    }

    float ps = 0.f;
#pragma unroll
    for (int j = 0; j < PER_WI; ++j) {
      ps += ckv[j] * ckv[j];
    }
    if (!head_wi) ps = 0.f;
    const float ss =
        sycl::reduce_over_group(it.get_group(), ps, sycl::plus<float>());
    const float inv =
        sycl::rsqrt(ss / static_cast<float>(HEAD_SIZE) + rms_eps_);

    float normed[PER_WI];
#pragma unroll
    for (int j = 0; j < PER_WI; ++j) {
      normed[j] = ckv[j] * inv * w[j];
    }

    // ========================================================================
    // PHASE 3: GPT-J RoPE on the tail pairs (each pair is work-item local)
    // ========================================================================
#pragma unroll
    for (int p = 0; p < PER_WI / 2; ++p) {
      if ((dim_base / 2) + p >= nope_pairs) {
        const float even = normed[p * 2];
        const float odd = normed[p * 2 + 1];
        normed[p * 2] = even * cv[p] - odd * sv[p];
        normed[p * 2 + 1] = odd * cv[p] + even * sv[p];
      }
    }

    // ========================================================================
    // PHASE 4: FP8 quantization and KV cache write
    // ========================================================================
    // Nothing crosses work-items here, so the result stays in registers. The
    // quant path is defined on bf16-rounded inputs, hence the round-trip.
    bf16_t nb[PER_WI];
#pragma unroll
    for (int j = 0; j < PER_WI; ++j) {
      nb[j] = static_cast<bf16_t>(normed[j]);
    }

    const int64_t kv_block = kv_slot_idx / kv_cache_block_size_;
    const int64_t kv_pos = kv_slot_idx % kv_cache_block_size_;
    uint8_t* block_base = k_cache_ + kv_block * kv_block_stride_;
    uint8_t* fp8_ptr = block_base + kv_pos * token_stride_;
    uint8_t* scale_ptr =
        block_base + kv_cache_block_size_ * token_stride_ + kv_pos * scale_dim_;

    // 16 WIs per 64-element quant block; the last block may be short.
    constexpr int WIS_PER_BLOCK = QUANT_BLOCK / PER_WI;  // 16
    const int scale_blocks = (nope_head_dim + QUANT_BLOCK - 1) / QUANT_BLOCK;
    const int total_quant_wis = scale_blocks * WIS_PER_BLOCK;

    // Sub-group collectives below run unpredicated (they require converged
    // control flow); only the memory accesses are guarded. Lanes outside the
    // NOPE range feed the identity 0 into the max and drop the broadcast.
    const bool active = lid < total_quant_wis;
    // Equals PER_WI * lid == dim_base for active lanes: each lane quantizes
    // exactly what it computed, so nb[] can be read directly.
    const int b = active ? (lid / WIS_PER_BLOCK) : 0;
    // rope_head_dim % PER_WI == 0 (host-checked), so a work-item's elements are
    // either all NOPE or all rope tail — no per-element masking on either side.
    const bool in_nope = dim_base < nope_head_dim;

    auto sg = it.get_sub_group();
    const int sg_lid = static_cast<int>(sg.get_local_linear_id());
    const int half_leader =
        (sg_lid / WIS_PER_BLOCK) * WIS_PER_BLOCK;  // 0 or 16 inside subgroup

    float block_absmax = 0.f;
    if (in_nope) {
#pragma unroll
      for (int j = 0; j < PER_WI; ++j) {
        block_absmax =
            sycl::max(block_absmax, sycl::fabs(static_cast<float>(nb[j])));
      }
    }

    // 16-lane reduction inside the half-subgroup (all lanes participate).
#pragma unroll
    for (int mask = WIS_PER_BLOCK / 2; mask > 0; mask >>= 1) {
      const float other = sycl::permute_group_by_xor(sg, block_absmax, mask);
      block_absmax = sycl::max(block_absmax, other);
    }

    float inv_scale_local = 0.f;
    if (active && sg_lid == half_leader) {
      block_absmax = sycl::max(block_absmax, kQuantAbsmaxFloor);
      const float raw_scale = block_absmax * INV_FP8_MAX;
      const float exponent = sycl::ceil(sycl::log2(raw_scale));
      inv_scale_local = sycl::exp2(-exponent);

      float encoded = exponent + kUe8m0ExpBias;
      encoded = sycl::clamp(encoded, 0.f, 255.f);
      scale_ptr[b] = static_cast<uint8_t>(encoded);
    }

    const float inv_scale =
        sycl::select_from_group(sg, inv_scale_local, half_leader);

    if (head_wi && in_nope) {
      // One 4-byte store per work-item, so the sub-group emits a single block
      // write instead of PER_WI scattered byte writes.
      fp8_quad quad;
#pragma unroll
      for (int j = 0; j < PER_WI; ++j) {
        float x = static_cast<float>(nb[j]) * inv_scale;
        x = sycl::clamp(x, -FP8_MAX, FP8_MAX);
        quad.v[j] = sycl::bit_cast<uint8_t>(static_cast<fp8_t>(x));
      }
      *reinterpret_cast<fp8_quad*>(fp8_ptr + dim_base) = quad;
    }

    // Pad the scale bytes past the real quant blocks with zero.
    for (int i = scale_blocks + lid; i < scale_dim_; i += WG_SIZE) {
      scale_ptr[i] = static_cast<uint8_t>(0);
    }

    // Rope tail, stored by exactly the work-items in_nope excludes, so the two
    // phases cover the head once.
    if (head_wi && !in_nope) {
      auto* rope_dst = reinterpret_cast<bf16_t*>(fp8_ptr + nope_head_dim) +
                       (dim_base - nope_head_dim);
#pragma unroll
      for (int j = 0; j < PER_WI; ++j) {
        rope_dst[j] = nb[j];
      }
    }
  }

 private:
  // Gathers the compression window and returns the softmax-pooled head
  // slice of this work-item in ckv.
  void gather_window(
      sycl::nd_item<1> it,
      int lid,
      int dim_base,
      int64_t position,
      int32_t req_idx,
      float (&ckv)[PER_WI]) const {
    auto& smem =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<local_mem_t>(
            it.get_group());

    const int64_t n_gather = static_cast<int64_t>(1 + overlap_) *
                             static_cast<int64_t>(compress_ratio_);
    const int64_t start = position - n_gather + 1;

    // ========================================================================
    // PHASE 0: Block-table prefetch
    // ========================================================================
    // Fetch the whole contiguous block-id window cooperatively. Otherwise every
    // gather iteration runs a serial block_table -> state_cache dependent load.
    const int64_t first_pos = start > 0 ? start : 0;
    const int64_t bt_row = static_cast<int64_t>(req_idx) * block_table_stride0_;
    const int64_t logical_lo = first_pos / state_cache_block_size_;
    const int64_t logical_hi = position / state_cache_block_size_;
    const int64_t bt_count = logical_hi - logical_lo + 1;
    for (int64_t i = lid; i < bt_count; i += WG_SIZE) {
      smem.blocks[i] = block_table_[bt_row + logical_lo + i];
    }
    sycl::group_barrier(it.get_group());

    // ========================================================================
    // PHASE 1: Gather + online softmax compression
    // ========================================================================

    float m_run[PER_WI], s_run[PER_WI], acc[PER_WI];
#pragma unroll
    for (int j = 0; j < PER_WI; ++j) {
      m_run[j] = NEG_LARGE;
      s_run[j] = 0.f;
      acc[j] = 0.f;
    }

    // Positions before 0 are inert: they leave m_run at NEG_LARGE, so the first
    // in-range score underflows their alpha to 0. Skipping them is bit-exact.
    const int64_t first_idx = start < 0 ? -start : 0;

    // gather_pos advances by 1, so carry the block index instead of a 64-bit
    // div/mod per iteration. logical_lo == first_pos / bs, hence blk starts 0.
    int64_t blk = 0;
    int64_t pos_in_block = first_pos % state_cache_block_size_;

    for (int64_t gather_idx = first_idx; gather_idx < n_gather; ++gather_idx) {
      const int head_offset = (gather_idx >= compress_ratio_) ? HEAD_SIZE : 0;

      const float* row =
          state_cache_ +
          static_cast<int64_t>(smem.blocks[blk]) * state_cache_stride0_ +
          pos_in_block * state_cache_stride1_;

      // One 16-byte vector load per work-item makes the sub-group read one
      // contiguous block. The host validates the alignment this needs.
      const int h = dim_base + head_offset;
      const wi_vec_t score_v =
          *reinterpret_cast<const wi_vec_t*>(row + state_width_ + h);
      const wi_vec_t kv_v = *reinterpret_cast<const wi_vec_t*>(row + h);

#pragma unroll
      for (int j = 0; j < PER_WI; ++j) {
        const float score = score_v[j];
        const float kv = kv_v[j];
        const float new_m = sycl::max(m_run[j], score);
        const float alpha = sycl::exp(m_run[j] - new_m);
        const float p = sycl::exp(score - new_m);
        s_run[j] = s_run[j] * alpha + p;
        acc[j] = acc[j] * alpha + p * kv;
        m_run[j] = new_m;
      }

      if (++pos_in_block == state_cache_block_size_) {
        pos_in_block = 0;
        ++blk;
      }
    }

#pragma unroll
    for (int j = 0; j < PER_WI; ++j) {
      ckv[j] = (s_run[j] > 0.f) ? (acc[j] / s_run[j]) : 0.f;
    }
  }

  const float* state_cache_;
  int64_t state_cache_stride0_;
  int64_t state_cache_stride1_;
  int state_width_;
  const int32_t* token_to_req_;
  const int64_t* positions_;
  const int64_t* slot_mapping_;
  const int32_t* block_table_;
  int64_t block_table_stride0_;
  int state_cache_block_size_;
  const WT* rms_w_;
  float rms_eps_;
  const float* cos_sin_cache_;
  int64_t cos_sin_stride0_;
  uint8_t* k_cache_;
  const int64_t* kv_slot_mapping_;
  int kv_cache_block_size_;
  int64_t kv_block_stride_;
  int token_stride_;
  int scale_dim_;
  int compress_ratio_;
  int overlap_;
  int rope_head_dim_;
  const float* compressed_;
  int64_t num_tokens_;
  int64_t tokens_per_slot_;
  const int32_t* deferred_;
};

// cr=128: softmax-weighted pooling of the 128-position window, then RMSNorm,
// RoPE and the store. Walking the window serially costs one memory round trip
// per position, and one work-group cannot do the 128 x 512 pooling quickly
// even with the data in cache. So each token is split over NUM_SPLITS
// work-groups along the head, and each work-group over NUM_GROUPS sub-groups
// along the window; every work-item issues all of its loads up front. Each
// split writes its tile to an fp32 scratch row. With FUSE_STORE, the last
// split to finish the token (per-token counter) runs the store kernel's
// per-token tail on it; otherwise a FROM_SCRATCH store kernel follows.
template <typename WT, int NUM_SPLITS_, bool FUSE_STORE, bool COMPACT = false>
class sparse_kv_compress_c128_kernel {
 public:
  static constexpr int HEAD_SIZE = kSparseHeadSize;
  static constexpr int RATIO = kC128Ratio;
  static constexpr int NUM_SPLITS = NUM_SPLITS_;
  static constexpr int TILE = HEAD_SIZE / NUM_SPLITS;
  static constexpr int SG_SIZE = 32;
  static constexpr int PER_WI = TILE / SG_SIZE;
  static constexpr int NUM_GROUPS = 16;
  static constexpr int PER_GROUP = RATIO / NUM_GROUPS;  // 8
  static constexpr int WG_SIZE = SG_SIZE * NUM_GROUPS;  // 512
  using vec_t = sycl::vec<float, PER_WI>;
  // The host only guarantees 16-byte alignment of the state rows.
  static constexpr int LOAD = PER_WI < 4 ? PER_WI : 4;
  using load_t = sycl::vec<float, LOAD>;
  using store_kernel_t = sparse_kv_insert_fp8mix_generic_kernel<WT, true>;

  static_assert(SG_SIZE == kC128ScanWidth);
  static_assert(store_kernel_t::SG_SIZE == SG_SIZE);
  static_assert(store_kernel_t::WG_SIZE <= WG_SIZE);

  struct local_mem_t {
    // Per-group softmax partials (max, sum, weighted sum) for the tile.
    float part[NUM_GROUPS][3][TILE];
    bool last_split;
  };

  sparse_kv_compress_c128_kernel(
      const float* state_cache,
      int64_t state_cache_stride0,
      int64_t state_cache_stride1,
      int state_width,
      const int32_t* token_to_req,
      const int64_t* positions,
      const int64_t* slot_mapping,
      const int32_t* block_table,
      int64_t block_table_stride0,
      int state_cache_block_size,
      const int64_t* kv_slot_mapping,
      int64_t num_tokens,
      int64_t tokens_per_slot,
      float* compressed,
      uint32_t* split_counters,
      store_kernel_t store,
      int defer_limit = -1,
      int32_t* deferred = nullptr)
      : state_cache_(state_cache),
        state_cache_stride0_(state_cache_stride0),
        state_cache_stride1_(state_cache_stride1),
        state_width_(state_width),
        token_to_req_(token_to_req),
        positions_(positions),
        slot_mapping_(slot_mapping),
        block_table_(block_table),
        block_table_stride0_(block_table_stride0),
        state_cache_block_size_(state_cache_block_size),
        kv_slot_mapping_(kv_slot_mapping),
        num_tokens_(num_tokens),
        tokens_per_slot_(tokens_per_slot),
        compressed_(compressed),
        split_counters_(split_counters),
        store_(store),
        defer_limit_(defer_limit),
        deferred_(deferred) {}

  [[sycl::reqd_sub_group_size(SG_SIZE)]] void
  operator()(sycl::nd_item<1> it) const {
    if constexpr (COMPACT) {
      run_compacted(it);
    } else {
      run_slots(it);
    }
  }

 private:
  // Every work-group finds all boundary tokens of the call, then takes work
  // items (boundary, split) round-robin, so neighbouring boundaries go to
  // different work-groups and a call without boundaries costs one scan.
  void run_compacted(sycl::nd_item<1> it) const {
    const C128Compact c = c128_compact(
        it, num_tokens_, slot_mapping_, positions_, kv_slot_mapping_);
    // With many boundary tokens, storing inline holds up the next window's
    // loads: list them for the store kernel that follows instead.
    const bool defer =
        defer_limit_ >= 0 && c.total > static_cast<uint32_t>(defer_limit_);
    if (deferred_ != nullptr && it.get_group(0) == 0) {
      if (it.get_local_id(0) == 0) deferred_[0] = defer ? c.total : 0;
      if (defer) {
        const auto sg = it.get_sub_group();
        for (uint32_t b = it.get_local_id(0) / SG_SIZE; b < c.total;
             b += NUM_GROUPS) {
          const int token = c128_compact_token(sg, c, b);
          if (sg.get_local_linear_id() == 0) deferred_[1 + b] = token;
        }
      }
    }
    if (c.total == 0) return;
    auto& smem =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<local_mem_t>(
            it.get_group());
    const uint32_t items = c.total * NUM_SPLITS;
    for (uint32_t w = it.get_group(0); w < items; w += it.get_group_range(0)) {
      const int token =
          c128_compact_token(it.get_sub_group(), c, w / NUM_SPLITS);
      pool(
          it,
          smem,
          token,
          static_cast<int>(w % NUM_SPLITS),
          positions_[token],
          token_to_req_[token],
          !defer);
    }
  }

  void run_slots(sycl::nd_item<1> it) const {
    const int slot = it.get_group(0) / NUM_SPLITS;
    const int split = it.get_group(0) % NUM_SPLITS;
    auto& smem =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<local_mem_t>(
            it.get_group());

    const int64_t lo = slot * tokens_per_slot_;
    const int64_t hi = sycl::min(lo + tokens_per_slot_, num_tokens_);
    const auto sg = it.get_sub_group();
    for (int64_t base = lo; base < hi; base += kC128ScanWidth) {
      uint32_t mask = c128_boundary_mask(
          sg, base, hi, slot_mapping_, positions_, kv_slot_mapping_);
      // Fetched with the scan so pool() starts at the block-table load.
      const int64_t t = sycl::min(
          base + static_cast<int64_t>(sg.get_local_linear_id()), hi - 1);
      const int64_t lane_pos = positions_[t];
      const int32_t lane_req = token_to_req_[t];
      while (mask != 0) {
        const int k = sycl::ctz(mask);
        pool(
            it,
            smem,
            static_cast<int>(base) + k,
            split,
            sycl::select_from_group(sg, lane_pos, k),
            sycl::select_from_group(sg, lane_req, k));
        mask &= mask - 1;
      }
    }
  }

  static vec_t load(const float* p) {
    vec_t v;
#pragma unroll
    for (int k = 0; k < PER_WI; k += LOAD) {
      const load_t part = *reinterpret_cast<const load_t*>(p + k);
#pragma unroll
      for (int j = 0; j < LOAD; ++j)
        v[k + j] = part[j];
    }
    return v;
  }

  void pool(
      sycl::nd_item<1> it,
      local_mem_t& smem,
      int token,
      int split,
      int64_t position,
      int32_t req,
      bool store_inline = true) const {
    const int lid = it.get_local_id(0);
    const int grp = lid / SG_SIZE;
    const int lane = lid % SG_SIZE;

    // position + 1 is a positive multiple of RATIO, so the window
    // [start, position] never reaches below 0.
    const int64_t start = position - RATIO + 1;
    const int bs = state_cache_block_size_;
    const int32_t* bt_row = block_table_ +
                            static_cast<int64_t>(req) * block_table_stride0_ +
                            start / bs;
    const int first_off = static_cast<int>(start % bs) + grp * PER_GROUP;
    const int col = split * TILE + lane * PER_WI;

    vec_t score[PER_GROUP], kv[PER_GROUP];
#pragma unroll
    for (int u = 0; u < PER_GROUP; ++u) {
      const int off = first_off + u;
      const float* row =
          state_cache_ +
          static_cast<int64_t>(bt_row[off / bs]) * state_cache_stride0_ +
          static_cast<int64_t>(off % bs) * state_cache_stride1_;
      score[u] = load(row + state_width_ + col);
      kv[u] = load(row + col);
    }

#pragma unroll
    for (int j = 0; j < PER_WI; ++j) {
      float m = score[0][j];
#pragma unroll
      for (int u = 1; u < PER_GROUP; ++u)
        m = sycl::max(m, score[u][j]);
      float s = 0.f, a = 0.f;
#pragma unroll
      for (int u = 0; u < PER_GROUP; ++u) {
        const float p = sycl::exp(score[u][j] - m);
        s += p;
        a += p * kv[u][j];
      }
      const int c = lane * PER_WI + j;
      smem.part[grp][0][c] = m;
      smem.part[grp][1][c] = s;
      smem.part[grp][2][c] = a;
    }
    sycl::group_barrier(it.get_group());

    if (lid < TILE) {
      float m = smem.part[0][0][lid];
#pragma unroll
      for (int g = 1; g < NUM_GROUPS; ++g)
        m = sycl::max(m, smem.part[g][0][lid]);
      float s = 0.f, a = 0.f;
#pragma unroll
      for (int g = 0; g < NUM_GROUPS; ++g) {
        const float w = sycl::exp(smem.part[g][0][lid] - m);
        s += smem.part[g][1][lid] * w;
        a += smem.part[g][2][lid] * w;
      }
      compressed_
          [static_cast<int64_t>(token) * HEAD_SIZE + split * TILE + lid] =
              a / s;
    }

    sycl::group_barrier(it.get_group());
    if constexpr (FUSE_STORE) {
      if (!store_inline) return;
      if constexpr (NUM_SPLITS > 1) {
        // Count this split in. The barrier above orders the tile against the
        // counter update, whose device-scope acq_rel makes every split's tile
        // visible to whichever one arrives last. A device-scope barrier would
        // fence in every sub-group, which on BMG doubles the cost of a call in
        // which many tokens close a window.
        if (lid == 0) {
          sycl::atomic_ref<
              uint32_t,
              sycl::memory_order::acq_rel,
              sycl::memory_scope::device,
              sycl::access::address_space::global_space>
              counter(split_counters_[token]);
          const bool last = counter.fetch_add(1u) == NUM_SPLITS - 1;
          // Leave the counter at zero for the next call.
          if (last) counter.store(0u, sycl::memory_order::relaxed);
          smem.last_split = last;
        }
        sycl::group_barrier(it.get_group());
        if (!smem.last_split) {
          return;
        }
      }
      store_.process(it, token, lid, position);
      // The next token overwrites part[] and last_split.
      sycl::group_barrier(it.get_group());
    }
  }

  const float* state_cache_;
  int64_t state_cache_stride0_;
  int64_t state_cache_stride1_;
  int state_width_;
  const int32_t* token_to_req_;
  const int64_t* positions_;
  const int64_t* slot_mapping_;
  const int32_t* block_table_;
  int64_t block_table_stride0_;
  int state_cache_block_size_;
  const int64_t* kv_slot_mapping_;
  int64_t num_tokens_;
  int64_t tokens_per_slot_;
  float* compressed_;
  uint32_t* split_counters_;
  store_kernel_t store_;
  int defer_limit_;
  int32_t* deferred_;
};

}  // namespace vllm

namespace {

constexpr const char* kOpName =
    "fused_kv_compress_norm_rope_insert_sparse_attn";

// Per-token split counters for the fused cr=128 store when the caller passes
// no workspace: one buffer per device and stream, so that concurrent streams
// cannot share counters. Zeroed once; the last split of a token clears its
// counter (see sparse_kv_compress_c128_kernel). Sized for the largest fused
// call up front and never reallocated, so that a captured XPU graph keeps a
// valid address.
uint32_t* c128_split_counters(const at::Device& device, int64_t num_tokens) {
  TORCH_CHECK(
      num_tokens <= vllm::kC128CompactTokens,
      kOpName,
      ": no fused cr=128 launch covers ",
      num_tokens,
      " tokens");
  static std::mutex mutex;
  static std::map<std::pair<int, int64_t>, torch::Tensor> buffers;
  const auto stream = c10::xpu::getCurrentXPUStream(device.index());
  std::lock_guard<std::mutex> lock(mutex);
  auto& buffer = buffers[{device.index(), stream.id()}];
  if (!buffer.defined()) {
    buffer = torch::zeros(
        {vllm::kC128CompactTokens}, torch::dtype(torch::kInt32).device(device));
  }
  return reinterpret_cast<uint32_t*>(buffer.data_ptr<int32_t>());
}

}  // namespace
void fused_kv_compress_norm_rope_insert_sparse_attn(
    const torch::Tensor& state_cache,
    const torch::Tensor& token_to_req_indices,
    const torch::Tensor& positions,
    const torch::Tensor& slot_mapping,
    const torch::Tensor& block_table,
    const torch::Tensor& rms_norm_weight,
    double rms_norm_eps,
    const torch::Tensor& cos_sin_cache,
    torch::Tensor& k_cache,
    const torch::Tensor& kv_slot_mapping,
    int64_t kv_cache_block_size,
    int64_t compress_ratio,
    int64_t overlap,
    int64_t rope_head_dim,
    int64_t token_stride,
    int64_t scale_dim,
    int64_t kv_block_stride,
    const std::optional<torch::Tensor>& workspace) {
  CHECK_DEVICE(state_cache);
  CHECK_DEVICE(token_to_req_indices);
  CHECK_DEVICE(positions);
  CHECK_DEVICE(slot_mapping);
  CHECK_DEVICE(block_table);
  CHECK_DEVICE(rms_norm_weight);
  CHECK_DEVICE(cos_sin_cache);
  CHECK_DEVICE(k_cache);
  CHECK_DEVICE(kv_slot_mapping);
  TORCH_CHECK(
      state_cache.device() == token_to_req_indices.device() &&
          state_cache.device() == positions.device() &&
          state_cache.device() == slot_mapping.device() &&
          state_cache.device() == block_table.device() &&
          state_cache.device() == rms_norm_weight.device() &&
          state_cache.device() == cos_sin_cache.device() &&
          state_cache.device() == k_cache.device() &&
          state_cache.device() == kv_slot_mapping.device(),
      kOpName,
      ": all tensors must be on the same XPU device");
  // Bind all queue lookups and device allocations to the input tensor's device,
  // regardless of the ambient current device, before vllmGetQueue() is called.
  const at::DeviceGuard device_guard(state_cache.device());
  TORCH_CHECK(
      state_cache.dtype() == torch::kFloat32,
      kOpName,
      " SYCL: state_cache must be fp32");
  TORCH_CHECK(k_cache.dtype() == torch::kUInt8, "k_cache must be uint8");
  TORCH_CHECK(
      rms_norm_weight.scalar_type() == torch::kFloat32 ||
          rms_norm_weight.scalar_type() == torch::kBFloat16,
      kOpName,
      ": rms_norm_weight must be float32 or bfloat16");
  TORCH_CHECK(cos_sin_cache.dtype() == torch::kFloat32);
  TORCH_CHECK(positions.dtype() == torch::kInt64);
  TORCH_CHECK(slot_mapping.dtype() == torch::kInt64);
  TORCH_CHECK(kv_slot_mapping.dtype() == torch::kInt64);
  TORCH_CHECK(token_to_req_indices.dtype() == torch::kInt32);
  TORCH_CHECK(block_table.dtype() == torch::kInt32);
  TORCH_CHECK(
      block_table.dim() == 2,
      kOpName,
      ": block_table must be rank-2 [num_reqs, max_blocks], got dim=",
      block_table.dim());
  TORCH_CHECK(
      block_table.stride(1) == 1,
      kOpName,
      ": block_table must be contiguous in its block dimension");
  TORCH_CHECK(state_cache.dim() == 3);
  TORCH_CHECK(
      k_cache.dim() == 3,
      kOpName,
      ": k_cache must be rank-3 [num_blocks, block_size, payload], got dim=",
      k_cache.dim());
  TORCH_CHECK(
      k_cache.size(-1) >= token_stride + scale_dim,
      kOpName,
      ": k_cache last dim too small, got ",
      k_cache.size(-1),
      ", required >= token_stride + scale_dim = ",
      token_stride,
      " + ",
      scale_dim,
      " = ",
      (token_stride + scale_dim));
  TORCH_CHECK(
      k_cache.stride(2) == 1,
      kOpName,
      ": k_cache must be byte-contiguous on last dim, got stride(2)=",
      k_cache.stride(2));
  TORCH_CHECK(
      k_cache.stride(1) >= token_stride,
      kOpName,
      ": unsupported k_cache layout. Need stride(1) >= token_stride so each "
      "token payload has enough contiguous bytes, got stride(1)=",
      k_cache.stride(1),
      ", token_stride=",
      token_stride);
  // Only the two layer shapes vLLM actually builds are supported. The kernel
  // relies on this: its SLM block-table prefetch is sized for
  // n_gather = (1 + overlap) * compress_ratio <= 128, and it has no fallback
  // for a wider gather window.
  TORCH_CHECK(
      (compress_ratio == 4 && overlap == 1) ||
          (compress_ratio == 128 && overlap == 0),
      kOpName,
      ": unsupported (compress_ratio, overlap). Only (4, 1) and (128, 0) are "
      "supported, got (",
      compress_ratio,
      ", ",
      overlap,
      ")");
  TORCH_CHECK(
      rope_head_dim >= 0 && rope_head_dim <= kSparseHeadSize &&
          (rope_head_dim % kSparseStoreQuad == 0),
      kOpName,
      ": rope_head_dim must be a multiple of ",
      kSparseStoreQuad,
      " and in [0, ",
      kSparseHeadSize,
      "]");
  TORCH_CHECK(token_stride > 0, kOpName, ": token_stride must be > 0");
  TORCH_CHECK(scale_dim > 0, kOpName, ": scale_dim must be > 0");
  const int64_t nope_head_dim = kSparseHeadSize - rope_head_dim;
  const int64_t required_scale_blocks =
      (nope_head_dim + kSparseQuantBlock - 1) / kSparseQuantBlock;
  TORCH_CHECK(
      scale_dim >= required_scale_blocks,
      kOpName,
      ": scale_dim too small for NOPE quant blocks");
  TORCH_CHECK(
      token_stride >= nope_head_dim + rope_head_dim * 2,
      kOpName,
      ": token_stride too small for fp8+rope payload");
  TORCH_CHECK(
      kv_cache_block_size > 0, kOpName, ": kv_cache_block_size must be > 0");
  TORCH_CHECK(
      kv_block_stride >= kv_cache_block_size * (token_stride + scale_dim),
      kOpName,
      ": kv_block_stride too small for mixed layout");
  TORCH_CHECK(
      kv_block_stride == k_cache.stride(0),
      kOpName,
      ": kv_block_stride must match k_cache.stride(0), got kv_block_stride=",
      kv_block_stride,
      ", k_cache.stride(0)=",
      k_cache.stride(0));
  // Optional per-token split counters for the fused cr=128 store; without it
  // the op keeps its own. The caller zeroes it once and must not share it with
  // a concurrent call; the op leaves it zero.
  if (workspace.has_value()) {
    TORCH_CHECK(
        workspace->device() == state_cache.device() &&
            workspace->scalar_type() == torch::kInt32 &&
            workspace->is_contiguous(),
        kOpName,
        ": workspace must be a contiguous int32 tensor on the op's device");
  }

  const int64_t num_tokens = positions.numel();
  if (num_tokens == 0) return;

  const int state_width = static_cast<int>(state_cache.size(-1) / 2);
  const int state_block_size = static_cast<int>(state_cache.size(1));

  // The gather reads row[state_width + head_offset + h] and row[head_offset +
  // h] with h in [0, HEAD_SIZE) and head_offset in {0, HEAD_SIZE}, where the
  // second (head_offset == HEAD_SIZE) segment is only accessed when overlap
  // == 1. Each half of the row (kv / score) must therefore hold (1 + overlap)
  // HEAD_SIZE segments, i.e. state_width >= HEAD_SIZE * (1 + overlap). Validate
  // here so a mismatched caller layout fails cleanly instead of reading out of
  // bounds on the device.
  const int64_t required_state_width =
      static_cast<int64_t>(kSparseHeadSize) * (1 + overlap);
  TORCH_CHECK(
      static_cast<int64_t>(state_width) >= required_state_width,
      kOpName,
      ": state_cache last dim too small. Need size(-1) >= 2 * HEAD_SIZE * (1 + "
      "overlap) = ",
      2 * required_state_width,
      " (HEAD_SIZE=",
      kSparseHeadSize,
      ", overlap=",
      overlap,
      "), got size(-1)=",
      state_cache.size(-1));

  auto* sc = state_cache.data_ptr<float>();
  auto* tr = token_to_req_indices.data_ptr<int32_t>();
  auto* pos = positions.data_ptr<int64_t>();
  auto* sm = slot_mapping.data_ptr<int64_t>();
  auto* bt = block_table.data_ptr<int32_t>();
  auto* cs = cos_sin_cache.data_ptr<float>();
  auto* kc = k_cache.data_ptr<uint8_t>();
  auto* kvs = kv_slot_mapping.data_ptr<int64_t>();

  auto& q = vllm::xpu::vllmGetQueue();
  const float eps = static_cast<float>(rms_norm_eps);

  constexpr int64_t kVecFloats = 4;
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(sc) % (kVecFloats * sizeof(float)) == 0 &&
          state_cache.stride(0) % kVecFloats == 0 &&
          state_cache.stride(1) % kVecFloats == 0 &&
          state_cache.stride(2) == 1 &&
          static_cast<int64_t>(state_width) % kVecFloats == 0,
      kOpName,
      ": state_cache must be 16-byte aligned for the vectorized gather. Need "
      "the data pointer 16B-aligned and stride(0), stride(1), size(-1)/2 all "
      "multiples of ",
      kVecFloats,
      ", got stride(0)=",
      state_cache.stride(0),
      ", stride(1)=",
      state_cache.stride(1),
      ", size(-1)=",
      state_cache.size(-1));

  // Each work-item writes its NOPE bytes as one kSparseStoreQuad-wide store,
  // so every token payload must start on that boundary.
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(kc) % kSparseStoreQuad == 0 &&
          kv_block_stride % kSparseStoreQuad == 0 &&
          token_stride % kSparseStoreQuad == 0,
      kOpName,
      ": k_cache data pointer, kv_block_stride and token_stride must all be ",
      kSparseStoreQuad,
      "-byte aligned for the vectorized NOPE store, got kv_block_stride=",
      kv_block_stride,
      ", token_stride=",
      token_stride);

  // The RMSNorm weight dtype is the only thing that differs between the two
  // branches, so the launches live in generic lambdas and everything else is
  // captured. Threading 20+ positional arguments through a helper instead
  // would make a misordered argument invisible at the call site.
  const auto make_store = [&](const auto* rw,
                              auto from_scratch,
                              const float* compressed,
                              int64_t tokens_per_slot = 0,
                              const int32_t* deferred = nullptr) {
    using WT = std::remove_const_t<std::remove_pointer_t<decltype(rw)>>;
    return vllm::sparse_kv_insert_fp8mix_generic_kernel<
        WT,
        decltype(from_scratch)::value>{
        sc,
        state_cache.stride(0),
        state_cache.stride(1),
        state_width,
        tr,
        pos,
        sm,
        bt,
        block_table.stride(0),
        state_block_size,
        rw,
        eps,
        cs,
        cos_sin_cache.stride(0),
        kc,
        kvs,
        static_cast<int>(kv_cache_block_size),
        kv_block_stride,
        static_cast<int>(token_stride),
        static_cast<int>(scale_dim),
        static_cast<int>(compress_ratio),
        static_cast<int>(overlap),
        static_cast<int>(rope_head_dim),
        compressed,
        num_tokens,
        tokens_per_slot,
        deferred};
  };

  // cr=128: kernels over num_slots contiguous token ranges; see
  // sparse_kv_compress_c128_kernel and c128_launch_shape().
  const auto launch_c128 = [&](const auto* rw) {
    using WT = std::remove_const_t<std::remove_pointer_t<decltype(rw)>>;
    const vllm::C128LaunchShape shape = vllm::c128_launch_shape(
        num_tokens, vllm::xpu::is_cri(state_cache.get_device()));
    const int64_t tokens_per_slot =
        (num_tokens + shape.slots - 1) / shape.slots;
    torch::Tensor compressed =
        torch::empty({num_tokens, kSparseHeadSize}, state_cache.options());
    float* scratch = compressed.data_ptr<float>();
    // See c128_launch_shape() for the store grid.
    const int64_t store_tokens_per_wg =
        num_tokens <= vllm::kC128SmallTokens ? 1 : tokens_per_slot;
    const auto store =
        make_store(rw, std::true_type{}, scratch, store_tokens_per_wg);
    // Boundary tokens whose store the compact kernel deferred.
    torch::Tensor deferred;
    if (shape.compact && shape.defer_limit >= 0) {
      deferred = torch::empty(
          {num_tokens + 1},
          torch::dtype(torch::kInt32).device(state_cache.device()));
    }
    int32_t* deferred_ptr =
        deferred.defined() ? deferred.data_ptr<int32_t>() : nullptr;
    const auto launch = [&](auto splits, auto fuse_store, auto compact) {
      using K = vllm::sparse_kv_compress_c128_kernel<
          WT,
          decltype(splits)::value,
          decltype(fuse_store)::value,
          decltype(compact)::value>;
      uint32_t* counters = nullptr;
      if constexpr (decltype(fuse_store)::value) {
        counters =
            workspace.has_value() && workspace->numel() >= num_tokens
                ? reinterpret_cast<uint32_t*>(workspace->data_ptr<int32_t>())
                : c128_split_counters(state_cache.device(), num_tokens);
      }
      // compact: one work-group per slot, sharing out all splits.
      const int64_t groups =
          decltype(compact)::value ? shape.slots : shape.slots * K::NUM_SPLITS;
      vllm::xpu::sycl_kernel_submit(
          q,
          sycl::nd_range<1>(groups * K::WG_SIZE, K::WG_SIZE),
          K{sc,
            state_cache.stride(0),
            state_cache.stride(1),
            state_width,
            tr,
            pos,
            sm,
            bt,
            block_table.stride(0),
            state_block_size,
            kvs,
            num_tokens,
            tokens_per_slot,
            scratch,
            counters,
            store,
            shape.defer_limit,
            deferred_ptr});
    };
    if (shape.compact) {
      if (shape.splits == 8) {
        launch(
            std::integral_constant<int, 8>{},
            std::true_type{},
            std::true_type{});
      } else {
        launch(
            std::integral_constant<int, 2>{},
            std::true_type{},
            std::true_type{});
      }
      if (deferred_ptr != nullptr) {
        const auto deferred_store =
            make_store(rw, std::true_type{}, scratch, 0, deferred_ptr);
        constexpr int WG = decltype(deferred_store)::WG_SIZE;
        vllm::xpu::sycl_kernel_submit(
            q,
            sycl::nd_range<1>(std::min(num_tokens, shape.slots) * WG, WG),
            deferred_store);
      }
      return;
    }
    if (shape.fuse_store) {
      if (shape.splits == 16) {
        launch(
            std::integral_constant<int, 16>{},
            std::true_type{},
            std::false_type{});
      } else {
        launch(
            std::integral_constant<int, 2>{},
            std::true_type{},
            std::false_type{});
      }
      return;
    }
    // One split holds 16 channels x 8 positions x 2 per work-item, which only
    // fits CRI's register file; elsewhere (max 256 GRF) it spills.
    if (shape.splits == 16) {
      launch(
          std::integral_constant<int, 16>{},
          std::false_type{},
          std::false_type{});
    } else if (shape.splits == 8) {
      launch(
          std::integral_constant<int, 8>{},
          std::false_type{},
          std::false_type{});
    } else if (
        shape.splits == 2 || !vllm::xpu::is_cri(state_cache.get_device())) {
      launch(
          std::integral_constant<int, 2>{},
          std::false_type{},
          std::false_type{});
    } else {
      launch(
          std::integral_constant<int, 1>{},
          std::false_type{},
          std::false_type{});
    }
    constexpr int WG = decltype(store)::WG_SIZE;
    vllm::xpu::sycl_kernel_submit(
        q,
        sycl::nd_range<1>(
            (num_tokens + store_tokens_per_wg - 1) / store_tokens_per_wg * WG,
            WG),
        store);
  };

  // The bandwidth-bound cr=128 launch shapes (above kC128SmallTokens) are tuned
  // for CRI; on smaller devices such as BMG they reach less than half the
  // bandwidth of the per-token kernel, so those devices keep it there.
  const bool c128_slots =
      compress_ratio == 128 && (num_tokens <= vllm::kC128SmallTokens ||
                                vllm::xpu::is_cri(state_cache.get_device()));

  const auto dispatch = [&](const auto* rw) {
    if (c128_slots) {
      launch_c128(rw);
      return;
    }
    const auto k = make_store(rw, std::false_type{}, nullptr);
    constexpr int WG = decltype(k)::WG_SIZE;
    vllm::xpu::sycl_kernel_submit(q, sycl::nd_range<1>(num_tokens * WG, WG), k);
  };

  if (rms_norm_weight.scalar_type() == torch::kBFloat16) {
    using bf16_t = sycl::ext::oneapi::bfloat16;
    dispatch(
        reinterpret_cast<const bf16_t*>(
            rms_norm_weight.data_ptr<at::BFloat16>()));
  } else {
    dispatch(rms_norm_weight.data_ptr<float>());
  }
}
