// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Portions derived from FlashKDA (https://github.com/MoonshotAI/FlashKDA),
// Copyright (c) 2026 MoonshotAI
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include <cute/tensor.hpp>

#include "../kda_common.hpp"

// FlashKDA-style KDA prefill for Xe2 (chunk size 16), for the bounded sigmoid
// gate and the unbounded softplus gate.
//
// FlashKDA works in the log2 domain on 16-token tiles. With the bounded gate
// every token decays each key channel by at most |lower_bound| nats, so the
// cumulative log2-decay G of a tile stays within 16 * |lower_bound| * log2(e)
// (about 115 at -5) and both 2^G and 2^-G fit the bf16/fp32 exponent range,
// so nothing is clamped and no sequence has to be recomputed token by token.
//
// Only the intra-tile pair matrices L and M need 2^(G_i - G_j) as the product
// 2^G_i * 2^-G_j; every other operand below scales by 2^(<= 0) and merely
// underflows towards zero, harmlessly. So gates without that bound (softplus,
// or a bound below -5) keep the factorized form for every (tile, head) whose
// decay stays within the -5 bound's range, and compute L and M of the other
// tiles pairwise as sum_c k_i k_j 2^min(G_i - G_j, 0), like FLA's unbounded
// diagonal sub-chunks (`chunk_kda_fwd_kernel_intra_token_parallel`): the
// `exact` kernel below. Real Kimi-Linear prefills exceed the range in about
// 44% of (tile, head) pairs, through a few channels each.
//
// Per (tile, head), with the gate g2 = lower_bound * log2(e) *
// sigmoid(exp(A_log) * (raw_gate + dt_bias)) (or -exp(A_log) * log2(e) *
// softplus(raw_gate + dt_bias)), G its inclusive cumsum over the tile and
// Gamma = G of the last valid row:
//   Qt = q_hat * 2^G * scale        Kt = k_hat * 2^G
//   Kh = k_hat * 2^-G               Kr = k_hat * 2^(Gamma - G)
//   L  = StrictTril(Kt Kh^T) * diag(beta) (rows)
//   INV' = (I + L)^-1 * diag(beta)  M = Tril(Qt Kh^T)
//   Gm = 2^Gamma
// and per tile, in order, with the fp32 state S[value][key]:
//   X = Kt S^T, U = INV' (V - X), O = Qt S^T + M U,
//   S = S diag(Gm) + U^T Kr.
//
// Launches (`flash_kda_xe2`): the tile order once, then K1 and K2 per
// segment of global tiles:
//   layout  numbers the tiles of all sequences round robin (local tile
//           index first), so a segment advances every sequence.
//   K1      one sub-group per (tile, head), fully parallel; writes Qt, Kt, Kr,
//           INV' | M and Gm into the workspace. Without the -5 bound it also
//           flags the (tile, head) pairs out of the factorized range and
//           leaves their INV' | M to
//   exact   (unbounded gates only) one sub-group per (tile, head); rebuilds
//           L and M of the flagged pairs elementwise, then INV' | M.
//   K2      one work-group per (sequence, head), sequential over the
//           sequence's tiles. A sub-group keeps 16 value rows of the fp32
//           state in registers, as two 8-row DPAS atoms in C layout, so a
//           head spreads over 8 sub-groups (4 at head_dim 64). The tile
//           operands come straight from block-2D loads in DPAS B layout,
//           prefetched two tiles ahead.
//
// Tail rows of a tile are zero in Qt/Kt/Kr and in the rows and columns of
// INV' and M, so K2 needs no predication except for V and the output.

namespace kda_flash_xe2 {

constexpr int chunk = 16;
constexpr int sub_group_size = 16;
// Value rows one K2 sub-group keeps in registers: one 8-row DPAS atom.
constexpr int slice_rows = 8;
// INV' and M side by side.
constexpr int im_width = 2 * chunk;
constexpr float log2e = 1.4426950408889634f;
// The widest log2-decay range of a tile the factorized L and M handle: what
// the -5 bound allows, so 2^-G stays below 2^115.4.
constexpr float factorized_range_log2 = chunk * 5.0f * log2e;
// Per-token log2-decay floor of the unbounded gates: 2^-1024 is zero in fp32
// many times over, so the floor changes no representable weight, but it keeps
// a tile's cumsum below 2^14 in magnitude, where fp32 still resolves the
// differences G_i - G_j of the tokens after a huge decay to about 1e-3. The
// gate is floored in nats, before the conversion to log2 could overflow.
constexpr float unbounded_step_floor = -1024.0f;
constexpr float unbounded_step_floor_nats = unbounded_step_floor / log2e;

#ifdef __SYCL_DEVICE_ONLY__
template <typename E, int N>
using vec = E __attribute__((ext_vector_type(N)));
#else
template <typename E, int N>
struct vec {
  E data[N];
  E& operator[](int i) { return data[i]; }
  const E& operator[](int i) const { return data[i]; }
};
#endif

// DPAS 8x16x16 bf16 -> fp32 operands as one lane holds them:
//   A (8 x 16)        element i of lane l is A[i][l]
//   B (16 x 16, VNNI) dword j of lane n packs B[2j][n] and B[2j + 1][n]
//   C (8 x 16)        element i of lane n is C[i][n]
using AVec = vec<uint16_t, 8>;
using BVec = vec<uint32_t, 8>;
using BVec2 = vec<uint32_t, 16>;
using CVec = vec<float, 8>;

struct Params {
  uint16_t* out;
  int64_t out_stride;
  const uint16_t* q;
  int64_t q_stride;
  const uint16_t* k;
  int64_t k_stride;
  const uint16_t* v;
  int64_t v_stride;
  const uint16_t* gate;
  int64_t gate_stride;
  kda::RawBeta beta;
  const float* a_log;      // [heads]
  const float* dt_bias;    // [heads * dim] or null
  float lower_bound_log2;  // unused by the softplus gate
  float lower_bound;       // nats; only the checked gates use it
  float scale;
  bool l2norm;
  const int* cu_seqlens;  // sanitized
  // Tile order (see `layout_kernel`): tiles[num_seqs], tile_offset[max_tiles
  // + 1], seq_rank[num_seqs] and ranked_seq[num_seqs].
  const int* tiles;
  const int* tile_offset;
  const int* seq_rank;
  const int* ranked_seq;
  int max_tiles;
  int num_seqs;
  int num_heads;
  // Dense fp32 [num_seqs, heads, dim (value), dim (key)].
  float* state;
  int64_t state_stride;
  bool has_initial_state;
  kda::PrefillCheckpoints checkpoints;
  // Workspace for the global tiles [tile_begin, tile_end): (tile, head) pair
  // ws = (tile - tile_begin) * num_heads + head.
  uint16_t* qt;  // [ws][16][dim]
  uint16_t* kt;  // [ws][16][dim]
  uint16_t* kr;  // [ws][16][dim]
  uint16_t* im;  // [ws][16][32]: INV' | M
  float* gm;     // [ws][dim]
  // [ws]: nonzero where K1 left INV' | M to the exact kernel. Null for gates
  // in [-5, 0), which never leave the factorized range.
  int* exact_tiles;
  int tile_begin;
  int tile_end;
  int num_tokens;
};

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

// Round to nearest even with the hardware conversion; the generic SYCL
// bfloat16 conversion branches on NaN for every element.
inline uint16_t to_bf16(float x) { return cutlass::bfloat16_t(x).raw(); }

inline float from_bf16(uint16_t bits) {
  return sycl::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

// Calls f(std::integral_constant<int, I>{}) for I = 0 .. N - 1, so register
// arrays are always indexed with constants.
template <int... Is, class F>
inline void static_for_impl(std::integer_sequence<int, Is...>, F&& f) {
  (f(std::integral_constant<int, Is>{}), ...);
}

template <int N, class F>
inline void static_for(F&& f) {
  static_for_impl(std::make_integer_sequence<int, N>{}, f);
}

// f(r) for r = 0 .. N - 1, unrolled with constant indices or as a plain loop
// (less code) when the body does not index registers by r.
template <int N, bool Unrolled, class F>
inline void for_rows(F&& f) {
  if constexpr (Unrolled) {
    static_for<N>(f);
  } else {
    for (int r = 0; r < N; ++r) {
      f(r);
    }
  }
}

inline AVec to_a(const CVec& c) {
  AVec a;
#pragma unroll
  for (int i = 0; i < slice_rows; ++i) {
    a[i] = to_bf16(c[i]);
  }
  return a;
}

// The high part of a hi/lo split: `c` truncated to bf16. Unlike rounding to
// nearest, truncation never carries a finite fp32 value above the largest
// finite bf16 (up to FLT_MAX) to inf, which would make the low part -inf and
// the products inf - inf = NaN. It costs the same as the conversion, and the
// low part absorbs the larger residual. NaN stays NaN in the low part.
inline AVec to_a_hi(const CVec& c) {
  AVec a;
#pragma unroll
  for (int i = 0; i < slice_rows; ++i) {
    a[i] = static_cast<uint16_t>(sycl::bit_cast<uint32_t>(c[i]) >> 16);
  }
  return a;
}

// The bf16 rounding error of `c` given its high part `hi`: hi + lo carries
// about 16 significant bits of the fp32 value into a DPAS A operand.
inline AVec to_a_lo(const CVec& c, const AVec& hi) {
  AVec lo;
#pragma unroll
  for (int i = 0; i < slice_rows; ++i) {
    lo[i] = to_bf16(c[i] - from_bf16(hi[i]));
  }
  return lo;
}

using Dpas = cute::XE_DPAS_TT<8, float, cute::bfloat16_t>;

// c += A B, with B the `BOffset`-byte slice of a (possibly wider) B vector.
template <int BOffset = 0, class B>
inline void dpas(CVec& c, const AVec& a, const B& b) {
#ifdef __SYCL_DEVICE_ONLY__
  Dpas::template fma<BOffset>(c, a, b, c);
#else
  (void)c, (void)a, (void)b;
#endif
}

// c = A B.
template <int BOffset = 0, class B>
inline void dpas_zero(CVec& c, const AVec& a, const B& b) {
#ifdef __SYCL_DEVICE_ONLY__
  Dpas::template fma<BOffset>(c, a, b);
#else
  (void)c, (void)a, (void)b;
#endif
}

template <typename E>
inline auto global_ptr(E* ptr) {
  return sycl::ext::oneapi::experimental::static_address_cast<
             sycl::access::address_space::global_space>(ptr)
      .get_decorated();
}

// Sub-group block messages: element e of lane l is ptr[16 * e + l].
template <class V, typename E>
inline V block_load(const E* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  return __spirv_SubgroupBlockReadINTEL<V>(global_ptr(ptr));
#else
  (void)ptr;
  return V{};
#endif
}

template <class V, typename E>
inline void block_store(E* ptr, const V& value) {
#ifdef __SYCL_DEVICE_ONLY__
  __spirv_SubgroupBlockWriteINTEL(global_ptr(ptr), value);
#else
  (void)ptr, (void)value;
#endif
}

template <typename E>
inline auto local_ptr(E* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  return sycl::ext::oneapi::experimental::static_address_cast<
             sycl::access::address_space::local_space>(ptr)
      .get_decorated();
#else
  return ptr;
#endif
}

template <class V, typename E>
inline void block_store_local(E* ptr, const V& value) {
#ifdef __SYCL_DEVICE_ONLY__
  __spirv_SubgroupBlockWriteINTEL(local_ptr(ptr), value);
#else
  (void)ptr, (void)value;
#endif
}

// Makes `value` look redefined once `dep` is computed, so the compiler cannot
// hoist work that reads `value` above the producer of `dep`. K2 uses it to
// keep the streamed B operands of a tile from all being loaded up front,
// which would not fit the 256 registers next to the state.
template <class T, class Dep>
inline void order_after(T& value, const Dep& dep) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("" : "+rw"(value) : "rw"(dep));
#else
  (void)value, (void)dep;
#endif
}

// Block-2D surface descriptor; widths and pitches in bytes, `block_w` in
// elements of the message's data size.
inline int* block2d_payload(
    const void* base,
    int width_bytes,
    int height,
    int pitch_bytes,
    int block_w,
    int block_h,
    int blocks) {
#ifdef __SYCL_DEVICE_ONLY__
  return __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(base),
      width_bytes - 1,
      height - 1,
      pitch_bytes - 1,
      0,
      0,
      block_w,
      block_h,
      blocks);
#else
  (void)base, (void)width_bytes, (void)height, (void)pitch_bytes;
  (void)block_w, (void)block_h, (void)blocks;
  return nullptr;
#endif
}

inline void block2d_set_base(int* payload, const void* base) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBase(
      payload, reinterpret_cast<long>(base));
#else
  (void)payload, (void)base;
#endif
}

inline void block2d_set_y(int* payload, int y) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payload, y);
#else
  (void)payload, (void)y;
#endif
}

inline void block2d_set_x(int* payload, int x) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(payload, x);
#else
  (void)payload, (void)x;
#endif
}

// A 16-row x 8-dword block, transposed: lane n gets row n, dword j its
// columns 2j, 2j + 1, i.e. the B operand of `A @ rows^T`. Cached in L1, where
// K2's prefetches put the tile.
inline void load_rows_t(const int* payload, BVec& dst) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("lsc_load_block2d.ugm.ca.ca (M1, 1) %0:d32.8x16tn flat[%1+(0,0)]"
               : "=rw"(dst)
               : "rw.u"(payload));
#else
  (void)payload, (void)dst;
#endif
}

// Two 16 x 16 bf16 blocks, VNNI: the B operands of `A @ rows` for two
// adjacent 16-column blocks.
inline void load_rows_vnni(const int* payload, BVec2& dst) {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile(
      "lsc_load_block2d.ugm.ca.ca (M1, 1) %0:d16.2x16x16nt flat[%1+(0,0)]"
      : "=rw"(dst)
      : "rw.u"(payload));
#else
  (void)payload, (void)dst;
#endif
}

// 16 token rows of a 64-byte column of a `[tokens, heads * dim]` activation.
using PrefetchRows = cute::XE_PREFETCH_2D<32, chunk, 16>;

// Surface over the `head` slice of a row-strided activation: the base is
// aligned down to 64 bytes and the remainder moved into x (`x0`, in dwords).
template <int D>
inline int* rows_payload(
    const uint16_t* base,
    int64_t stride,
    int64_t head_off,
    int num_tokens,
    int& x0) {
  const auto addr = reinterpret_cast<uintptr_t>(base + head_off);
  const int skew = static_cast<int>(addr & 63);
  x0 = skew / 4;
  return block2d_payload(
      reinterpret_cast<const void*>(addr - skew),
      skew + D * 2,
      num_tokens,
      static_cast<int>(stride * 2),
      16,
      chunk,
      1);
}

// ---------------------------------------------------------------------------
// Tile order. The tiles of all sequences are numbered round robin, by local
// tile index first and sequence second. The sequences are ranked once by
// decreasing tile count (ties in any order), so those with more than j tiles
// are exactly the first cnt[j] ranks, and tile j of sequence n is global tile
//   off[j] + rank(n),  cnt[j] = #{m : tiles_m > j},
//   off[j] = sum_{j' < j} cnt[j'].
// A segment of consecutive global tiles thus advances every sequence of the
// batch by about the same number of tiles, so K2 runs all sequences in
// parallel even when a long prefill takes several segments. Both directions
// are O(1) lookups (rank, and the sequence of a rank) plus a binary search
// over the local tile index, whatever the batch size. The order only places
// tiles in the workspace and segments; results do not depend on it.
// ---------------------------------------------------------------------------

constexpr int layout_work_group_size = 1024;

// One work-group: tiles[n], rank[n] and ranked[rank[n]] = n for n < num_seqs
// (sequences without tiles have no rank), cnt[j] for j < max_tiles and
// off[j] for j <= max_tiles (off[max_tiles] is the number of tiles); `ties`
// is max_tiles of scratch. `max_tiles` bounds every sequence's tile count.
inline void layout_kernel(
    int* tiles,
    int* cnt,
    int* off,
    int* rank,
    int* ranked,
    int* ties,
    const int* cu_seqlens,
    int num_seqs,
    int max_tiles,
    sycl::nd_item<1> item) {
  constexpr int W = layout_work_group_size;
  using atomic = sycl::atomic_ref<
      int,
      sycl::memory_order::relaxed,
      sycl::memory_scope::work_group,
      sycl::access::address_space::global_space>;
  const auto group = item.get_group();
  const int lid = static_cast<int>(item.get_local_id(0));
  for (int j = lid; j < max_tiles; j += W) {
    cnt[j] = 0;
    ties[j] = 0;
  }
  sycl::group_barrier(group);
  // Sequence n counts towards cnt[0 .. tiles_n - 1]: mark its last tile here
  // and take suffix sums below.
  for (int n = lid; n < num_seqs; n += W) {
    const int t = (cu_seqlens[n + 1] - cu_seqlens[n] + chunk - 1) / chunk;
    tiles[n] = t;
    if (t > 0) {
      atomic(cnt[t - 1]).fetch_add(1);
    }
  }
  sycl::group_barrier(group);
  int carry = 0;
  for (int top = (max_tiles + W - 1) / W * W - 1; top >= 0; top -= W) {
    const int j = top - lid;
    const int v = j < max_tiles ? cnt[j] : 0;
    const int sum =
        sycl::inclusive_scan_over_group(group, v, sycl::plus<int>()) + carry;
    if (j < max_tiles) {
      cnt[j] = sum;
    }
    carry = sycl::group_broadcast(group, sum, W - 1);
  }
  sycl::group_barrier(group);
  // Ranks by decreasing tile count: the cnt[t] sequences with more tiles
  // come first, then the ones with exactly t in claim order.
  for (int n = lid; n < num_seqs; n += W) {
    const int t = tiles[n];
    if (t > 0) {
      const int r =
          (t < max_tiles ? cnt[t] : 0) + atomic(ties[t - 1]).fetch_add(1);
      rank[n] = r;
      ranked[r] = n;
    }
  }
  if (lid == 0) {
    off[0] = 0;
  }
  carry = 0;
  for (int base = 0; base < max_tiles; base += W) {
    const int j = base + lid;
    const int v = j < max_tiles ? cnt[j] : 0;
    const int sum =
        sycl::inclusive_scan_over_group(group, v, sycl::plus<int>()) + carry;
    if (j < max_tiles) {
      off[j + 1] = sum;
    }
    carry = sycl::group_broadcast(group, sum, W - 1);
  }
}

// ---------------------------------------------------------------------------
// K1: one sub-group per (tile, head). Lane l owns channels 16 e + l.
//
// The A operands of Kt and Qt (lane = channel, element = row) are assembled
// in registers as the rows are produced. Kh goes through SLM once, where lane
// n reads its own 16-channel row segments: the B operand of `@ Kh^T`.
// ---------------------------------------------------------------------------

template <int D>
struct K1Shape {
  static constexpr int lane_channels = D / sub_group_size;
  // bf16 SLM row pitch of Kh; the padding spreads the 16 lanes' row reads
  // over the banks.
  static constexpr int kh_pitch = D + 8;
  static constexpr int slm_bytes = chunk * kh_pitch * 2;
};

// The (tile, head) of a K1 or exact-kernel sub-group.
struct TileRef {
  int seq;
  int head;
  int t0;     // first token
  int valid;  // tokens of the tile inside the sequence
  int64_t ws;
};

// False when the sub-group maps past the tiles of the segment.
inline bool resolve_tile(const Params& p, sycl::nd_item<1> item, TileRef& t) {
  const int num_heads = p.num_heads;
  const int group = static_cast<int>(item.get_group(0));
  t.head = group % num_heads;
  const int tile = p.tile_begin + group / num_heads;
  if (tile >= sycl::min(p.tile_offset[p.max_tiles], p.tile_end)) {
    return false;
  }
  // Local tile j: the last one whose first global tile is at or before
  // `tile`.
  int lo = 0;
  int hi = p.max_tiles - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (p.tile_offset[mid] <= tile) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int j = lo;
  // The sequences with more than j tiles hold the first ranks.
  const int seq = p.ranked_seq[tile - p.tile_offset[j]];
  t.seq = seq;
  t.t0 = p.cu_seqlens[seq] + j * chunk;
  t.valid = sycl::min(chunk, p.cu_seqlens[seq + 1] - t.t0);
  t.ws = static_cast<int64_t>(tile - p.tile_begin) * num_heads + t.head;
  return true;
}

// softplus(x) = max(x, 0) + log1p(2^(-|x| log2 e)) from two hardware
// transcendentals: log(1 + y) is accurate to a few fp32 ulps of y for
// y >= 1/16, and below that the series keeps the small negative-logit tail
// (1 + y == 1 in fp32 for y < 2^-24) that `log1p` exists for. Above x = 20
// the log term is below fp32 resolution of x, as in the reference's
// threshold.
inline float fast_softplus(float x) {
  const float y = sycl::native::exp2(-sycl::fabs(x) * log2e);
  const float series =
      y * (1.0f - y * (0.5f - y * (1.0f / 3 - y * (0.25f - y * 0.2f))));
  const float log_term = y > 0.0625f ? sycl::native::log(1.0f + y) : series;
  return sycl::fmax(x, 0.0f) + log_term;
}

// Log2-domain gate step of channel 16 e + lane. Bounds in [-5, 0):
// lb2 * sigmoid(a * (x + b)) = lb2 / (1 + 2^z), z = -a * log2(e) * (x + b).
// For exp(A_log) above FLT_MAX / log2(e) (A_log > ~88.4) that coefficient
// overflows (a zero logit would give z = inf * 0 = NaN, and clamping it
// changes unsaturated gates of tiny logits), so k1_kernel runs those heads
// with the nats-first form of the checked gates below instead.
// The checked gates (`Floor`) evaluate lb * sigmoid(a * (x + b)) or
// -a * softplus(x + b) in nats, apply `unbounded_step_floor`, and only then
// convert to log2, so neither a finite exp(A_log) nor a finite bound
// overflows on the way. The floor is a select that lets NaN through, like
// the token-serial kernel.
// The largest exp(A_log) whose log2-domain coefficient exp(A_log) * log2(e)
// is finite. Compared against directly: fast math folds isinf() to false.
constexpr float max_log2_coef_a = std::numeric_limits<float>::max() / log2e;

template <int V, bool Softplus, bool Floor>
struct GateStep {
  static_assert(Floor || !Softplus, "the softplus gate is unbounded");
  float coef;
  float lb2;
  float a;
  float lb;
  float bias[V];

  GateStep(const Params& p, int head, int lane) {
    a = sycl::exp(p.a_log[head]);
    coef = -a * log2e;
    lb2 = p.lower_bound_log2;
    lb = p.lower_bound;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      bias[e] = p.dt_bias == nullptr
                    ? 0.0f
                    : p.dt_bias
                          [static_cast<int64_t>(head) * V * sub_group_size +
                           sub_group_size * e + lane];
    }
  }

  float operator()(uint16_t raw, int e) const {
    const float x = from_bf16(raw) + bias[e];
    if constexpr (Floor) {
      float g;
      if constexpr (Softplus) {
        g = -a * fast_softplus(x);
      } else {
        g = lb * kda_gate::native_sigmoid(a * x);
      }
      g = g < unbounded_step_floor_nats ? unbounded_step_floor_nats : g;
      return g * log2e;
    } else {
      const float z = coef * x;
      return lb2 * sycl::native::recip(1.0f + sycl::native::exp2(z));
    }
  }
};

// Stores INV' | M of a tile from L and M by columns: lane j holds L[i][j]
// (i > j, row i scaled by beta_i) and M[i][j] (i >= j).
inline void store_inverse(
    const Params& p,
    int64_t ws,
    const float (&l_col)[chunk],
    const float (&m_col)[chunk],
    float beta_lane,
    int lane) {
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  // Column `lane` of (I + L)^-1 by forward substitution in fp32:
  // x[r] = delta(r, lane) - sum_{e < r} L[r][e] x[e], L[r][e] from lane e.
  float x[chunk];
#pragma unroll
  for (int r = 0; r < chunk; ++r) {
    float acc = r == lane ? 1.0f : 0.0f;
#pragma unroll
    for (int e = 0; e < r; ++e) {
      acc -= sycl::group_broadcast(sg, l_col[r], e) * x[e];
    }
    x[r] = acc;
  }

  // INV' = INV diag(beta) scales column `lane` by its beta (zero for tail
  // columns). One block store covers four rows: element 2m is INV' row
  // 4j + m, element 2m + 1 is M row 4j + m.
  uint16_t* const im_tile = p.im + ws * chunk * im_width;
#pragma unroll
  for (int j = 0; j < chunk / 4; ++j) {
    vec<uint16_t, 8> rows;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      rows[2 * m] = to_bf16(x[4 * j + m] * beta_lane);
      rows[2 * m + 1] = to_bf16(m_col[4 * j + m]);
    }
    block_store(im_tile + 4 * j * im_width, rows);
  }
}

// `Softplus` selects the gate; `Checked` (every gate but bounds in [-5, 0))
// flags the (tile, head) pairs whose decay leaves the factorized range in
// `exact_tiles` and leaves their INV' | M to `exact_kernel`.
template <int D, bool Softplus, bool Checked, class Gate>
inline void k1_tile(
    const Params& p,
    uint16_t* kh,
    sycl::sub_group sg,
    const TileRef& t,
    const Gate& gate_step) {
  constexpr int V = K1Shape<D>::lane_channels;
  constexpr int pitch = K1Shape<D>::kh_pitch;
  using Row = vec<uint16_t, V>;
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int t0 = t.t0;
  const int valid = t.valid;
  const int64_t ws = t.ws;
  const int64_t head_off = static_cast<int64_t>(t.head) * D;
  auto row_of = [&](const uint16_t* base, int64_t stride, int r) {
    return base + static_cast<int64_t>(t0 + r) * stride + head_off;
  };

  // Every row of the tile is read twice (gate pass and main pass), so the
  // whole tile is prefetched first and only its first load waits for memory.
  {
    const uint16_t* inputs[3] = {p.gate, p.q, p.k};
    const int64_t strides[3] = {p.gate_stride, p.q_stride, p.k_stride};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      int x0;
      int* pl =
          rows_payload<D>(inputs[i], strides[i], head_off, p.num_tokens, x0);
      block2d_set_y(pl, t0);
#pragma unroll
      for (int c = 0; c < D * 2 / 64; ++c) {
        block2d_set_x(pl, x0 + 16 * c);
        PrefetchRows::copy(pl);
      }
    }
  }

  // Gamma first: Kr needs 2^(Gamma - G) for every row.
  float gamma[V];
#pragma unroll
  for (int e = 0; e < V; ++e) {
    gamma[e] = 0.0f;
  }
  // The softplus rows are long, so they keep the row loops rolled to stay in
  // the instruction cache; the bounded ones unroll them.
  constexpr bool unrolled = !Softplus;
  for_rows<chunk, unrolled>([&](auto r_c) {
    const int r = r_c;
    const Row g =
        block_load<Row>(row_of(p.gate, p.gate_stride, sycl::min(r, valid - 1)));
    const float live = r < valid ? 1.0f : 0.0f;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      gamma[e] += live * gate_step(g[e], e);
    }
  });
  float gm[V];
#pragma unroll
  for (int e = 0; e < V; ++e) {
    gm[e] = sycl::native::exp2(gamma[e]);
  }
  // G only decreases, so the tile's range is -Gamma.
  bool exact = false;
  if constexpr (Checked) {
    float range = 0.0f;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      range = sycl::fmax(range, -gamma[e]);
    }
    exact = sycl::reduce_over_group(sg, range, sycl::maximum<float>()) >
            factorized_range_log2;
    if (lane == 0) {
      p.exact_tiles[ws] = exact ? 1 : 0;
    }
  }

  float beta_lane = 0.0f;
  if (lane < valid) {
    beta_lane =
        kda_gate::native_beta_from_logit(p.beta.load(t0 + lane, t.head));
  }

  const int64_t tile_off = ws * chunk * D;
  AVec kt_a[2][V];
  AVec qt_a[2][V];
  float cum[V];
#pragma unroll
  for (int e = 0; e < V; ++e) {
    cum[e] = 0.0f;
  }
  for_rows<chunk, unrolled>([&](auto r_c) {
    const int r = r_c;
    // Tail rows reread the last valid row and are zeroed through their
    // factors, so they never touch padding.
    const bool live = r < valid;
    const int row = sycl::min(r, valid - 1);
    const Row qr = block_load<Row>(row_of(p.q, p.q_stride, row));
    const Row kr = block_load<Row>(row_of(p.k, p.k_stride, row));
    const Row gr = block_load<Row>(row_of(p.gate, p.gate_stride, row));
    float qv[V];
    float kv[V];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      qv[e] = from_bf16(qr[e]);
      kv[e] = from_bf16(kr[e]);
      q_sq += qv[e] * qv[e];
      k_sq += kv[e] * kv[e];
    }
    float q_mul = p.scale;
    float k_mul = 1.0f;
    if (p.l2norm) {
      q_sq = sycl::reduce_over_group(sg, q_sq, sycl::plus<float>());
      k_sq = sycl::reduce_over_group(sg, k_sq, sycl::plus<float>());
      q_mul *= sycl::rsqrt(q_sq + kda::l2norm_eps);
      k_mul = sycl::rsqrt(k_sq + kda::l2norm_eps);
    }
    // Multiplying keeps the row branch-free.
    const float live_f = live ? 1.0f : 0.0f;
    q_mul *= live_f;
    k_mul *= live_f;

    Row qt_row;
    Row kt_row;
    Row kr_row;
    Row kh_row;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      cum[e] += live_f * gate_step(gr[e], e);
      const float decay = sycl::native::exp2(cum[e]);
      // An exact tile's 2^-G may overflow; its Kh is never read.
      const float inv_decay = sycl::native::exp2(-cum[e]);
      const float kn = kv[e] * k_mul;
      const float kh_v = kn * inv_decay;
      qt_row[e] = to_bf16(qv[e] * q_mul * decay);
      kt_row[e] = to_bf16(kn * decay);
      kr_row[e] = to_bf16(kn * sycl::native::exp2(gamma[e] - cum[e]));
      kh_row[e] = to_bf16(kh_v);
      if constexpr (unrolled) {
        constexpr int rc = decltype(r_c)::value;
        kt_a[rc / slice_rows][e][rc % slice_rows] = kt_row[e];
        qt_a[rc / slice_rows][e][rc % slice_rows] = qt_row[e];
      }
    }
    block_store_local(kh + r * pitch, kh_row);
    block_store(p.qt + tile_off + r * D, qt_row);
    block_store(p.kt + tile_off + r * D, kt_row);
    block_store(p.kr + tile_off + r * D, kr_row);
  });
  {
    vec<uint32_t, V> bits;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      bits[e] = sycl::bit_cast<uint32_t>(gm[e]);
    }
    block_store(reinterpret_cast<uint32_t*>(p.gm + ws * D), bits);
  }
  if (exact) {
    return;
  }
  if constexpr (!unrolled) {
    // The rolled loop cannot index the A operands by row; each lane reads
    // back its own stores instead (the tile is still in L1). Carrying them
    // through the softplus rows would spill anyway.
    static_for<chunk>([&](auto r_c) {
      constexpr int r = decltype(r_c)::value;
      const Row kt_row = block_load<Row>(p.kt + tile_off + r * D);
      const Row qt_row = block_load<Row>(p.qt + tile_off + r * D);
#pragma unroll
      for (int e = 0; e < V; ++e) {
        kt_a[r / slice_rows][e][r % slice_rows] = kt_row[e];
        qt_a[r / slice_rows][e][r % slice_rows] = qt_row[e];
      }
    });
  }
  sycl::group_barrier(sg);

  // C1 = Kt Kh^T, C2 = Qt Kh^T; one B operand per 16-channel block.
  CVec c1[2];
  CVec c2[2];
  // Row `lane` of Kh, 16 channels per key block: 16-byte aligned halves.
  const auto* const kh_lane =
      local_ptr(reinterpret_cast<const vec<uint32_t, 4>*>(kh + lane * pitch));
#pragma unroll
  for (int kb = 0; kb < V; ++kb) {
    const vec<uint32_t, 4> lo = kh_lane[2 * kb];
    const vec<uint32_t, 4> hi = kh_lane[2 * kb + 1];
    BVec b;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      b[j] = lo[j];
      b[j + 4] = hi[j];
    }
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      if (kb == 0) {
        dpas_zero(c1[a], kt_a[a][kb], b);
        dpas_zero(c2[a], qt_a[a][kb], b);
      } else {
        dpas(c1[a], kt_a[a][kb], b);
        dpas(c2[a], qt_a[a][kb], b);
      }
    }
  }

  // Lane j holds column j: L[i][j] (i > j, row i scaled by beta_i) and
  // M[i][j] (i >= j).
  float l_col[chunk];
  float m_col[chunk];
#pragma unroll
  for (int i = 0; i < chunk; ++i) {
    const float beta_i = sycl::group_broadcast(sg, beta_lane, i);
    const float c1v = c1[i / slice_rows][i % slice_rows];
    const float c2v = c2[i / slice_rows][i % slice_rows];
    l_col[i] = i > lane ? c1v * beta_i : 0.0f;
    m_col[i] = i >= lane ? c2v : 0.0f;
  }
  store_inverse(p, ws, l_col, m_col, beta_lane, lane);
}

template <int D, bool Softplus, bool Checked>
inline void k1_kernel(const Params& p, uint16_t* kh, sycl::nd_item<1> item) {
  static_assert(Checked || !Softplus, "the softplus gate is unbounded");
  constexpr int V = K1Shape<D>::lane_channels;
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  TileRef t;
  if (!resolve_tile(p, item, t)) {
    return;
  }
  if constexpr (!Checked) {
    // Heads whose exp(A_log) * log2(e) overflows form the gate in nats
    // first, as the checked gates do (see GateStep); a uniform branch per
    // sub-group, so the other heads keep their code and bits.
    if (sycl::exp(p.a_log[t.head]) > max_log2_coef_a) {
      k1_tile<D, Softplus, Checked>(
          p, kh, sg, t, GateStep<V, false, true>(p, t.head, lane));
      return;
    }
  }
  k1_tile<D, Softplus, Checked>(
      p, kh, sg, t, GateStep<V, Softplus, Checked>(p, t.head, lane));
}

// ---------------------------------------------------------------------------
// Exact kernel: one sub-group per (tile, head) K1 flagged. Rebuilds the
// tile's rows (normalized q and k, the log2 cumsum G) into SLM in fp32 and
// computes, with lane j owning column j,
//   L[i][j] = beta_i sum_c k_i[c] k_j[c] 2^(G_i[c] - G_j[c])   (i > j)
//   M[i][j] =        sum_c q_i[c] k_j[c] 2^(G_i[c] - G_j[c])   (i >= j)
// pairwise, so no exponent is ever positive: FLA's formulation of its
// diagonal sub-chunks for unbounded gates. Row i is read as a broadcast, row
// j by its own lane.
// ---------------------------------------------------------------------------

template <int D>
struct ExactShape {
  // fp32 SLM row pitch of G, k and q; the padding spreads the lanes' own-row
  // reads over the banks.
  static constexpr int pitch = D + 4;
  static constexpr int slm_floats = 3 * chunk * pitch;
};

template <int D, bool Softplus>
inline void exact_kernel(const Params& p, float* slm, sycl::nd_item<1> item) {
  constexpr int V = D / sub_group_size;
  constexpr int pitch = ExactShape<D>::pitch;
  using Row = vec<uint16_t, V>;
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  TileRef t;
  if (!resolve_tile(p, item, t) || p.exact_tiles[t.ws] == 0) {
    return;
  }
  const int valid = t.valid;
  const int64_t head_off = static_cast<int64_t>(t.head) * D;
  auto row_of = [&](const uint16_t* base, int64_t stride, int r) {
    return base + static_cast<int64_t>(t.t0 + r) * stride + head_off;
  };
  const GateStep<V, Softplus, true> gate_step(p, t.head, lane);
  float* const gs = slm;
  float* const ks = gs + chunk * pitch;
  float* const qs = ks + chunk * pitch;

  // The same rows as K1: tail rows reread the last valid row and are zeroed.
  float cum[V];
#pragma unroll
  for (int e = 0; e < V; ++e) {
    cum[e] = 0.0f;
  }
  for (int r = 0; r < chunk; ++r) {
    const int row = sycl::min(r, valid - 1);
    const Row qr = block_load<Row>(row_of(p.q, p.q_stride, row));
    const Row kr = block_load<Row>(row_of(p.k, p.k_stride, row));
    const Row gr = block_load<Row>(row_of(p.gate, p.gate_stride, row));
    float qv[V];
    float kv[V];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      qv[e] = from_bf16(qr[e]);
      kv[e] = from_bf16(kr[e]);
      q_sq += qv[e] * qv[e];
      k_sq += kv[e] * kv[e];
    }
    float q_mul = p.scale;
    float k_mul = 1.0f;
    if (p.l2norm) {
      q_sq = sycl::reduce_over_group(sg, q_sq, sycl::plus<float>());
      k_sq = sycl::reduce_over_group(sg, k_sq, sycl::plus<float>());
      q_mul *= sycl::rsqrt(q_sq + kda::l2norm_eps);
      k_mul = sycl::rsqrt(k_sq + kda::l2norm_eps);
    }
    const float live_f = r < valid ? 1.0f : 0.0f;
    q_mul *= live_f;
    k_mul *= live_f;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      cum[e] += live_f * gate_step(gr[e], e);
      const int c = r * pitch + sub_group_size * e + lane;
      gs[c] = cum[e];
      ks[c] = kv[e] * k_mul;
      qs[c] = qv[e] * q_mul;
    }
  }
  sycl::group_barrier(sg);

  float l_acc[chunk];
  float m_acc[chunk];
#pragma unroll
  for (int i = 0; i < chunk; ++i) {
    l_acc[i] = 0.0f;
    m_acc[i] = 0.0f;
  }
  for (int cb = 0; cb < D; cb += sub_group_size) {
    float gj[sub_group_size];
    float kj[sub_group_size];
#pragma unroll
    for (int c = 0; c < sub_group_size; ++c) {
      gj[c] = gs[lane * pitch + cb + c];
      kj[c] = ks[lane * pitch + cb + c];
    }
#pragma unroll
    for (int i = 0; i < chunk; ++i) {
      float l = 0.0f;
      float m = 0.0f;
#pragma unroll
      for (int c = 0; c < sub_group_size; ++c) {
        const int at = i * pitch + cb + c;
        // Columns j > i only get masked garbage; the clamp keeps it finite.
        // A select rather than fmin, so a NaN gate stays NaN.
        const float dg = gs[at] - gj[c];
        const float w = sycl::native::exp2(dg > 0.0f ? 0.0f : dg) * kj[c];
        l += ks[at] * w;
        m += qs[at] * w;
      }
      l_acc[i] += l;
      m_acc[i] += m;
    }
  }

  float beta_lane = 0.0f;
  if (lane < valid) {
    beta_lane =
        kda_gate::native_beta_from_logit(p.beta.load(t.t0 + lane, t.head));
  }
  float l_col[chunk];
  float m_col[chunk];
#pragma unroll
  for (int i = 0; i < chunk; ++i) {
    const float beta_i = sycl::group_broadcast(sg, beta_lane, i);
    l_col[i] = i > lane ? l_acc[i] * beta_i : 0.0f;
    m_col[i] = i >= lane ? m_acc[i] : 0.0f;
  }
  store_inverse(p, t.ws, l_col, m_col, beta_lane, lane);
}

// ---------------------------------------------------------------------------
// K2: one work-group per (sequence, head). A sub-group owns `Atoms`
// 8-row DPAS atoms of S, i.e. value rows v0 .. v0 + 8 Atoms - 1, kept as one C
// vector per (atom, 16-key block): element i of lane l of S[a][kb] is
// S[v0 + 8 a + i][16 kb + l]. Per tile, in the transposed form of FlashKDA's
// products:
//   X^T = S Kt^T, Y^T = S Qt^T          (A = bf16(S), B = Kt / Qt rows)
//   U^T = (V^T - X^T) INV'^T            (B = INV' rows)
//   O^T = Y^T + U^T M^T                 (B = M rows)
//   S   = S diag(Gm) + U^T Kr           (B = Kr, VNNI)
// so S keeps the state's [value][key] orientation and every A operand is a C
// vector converted to bf16 in place. Every sub-group reads the whole tile, so
// two atoms per sub-group halve the operand traffic of one.
// ---------------------------------------------------------------------------

// 8-row atoms per K2 sub-group. Two halve the operand traffic (and the
// threads) of one, and their 128 fp32 state registers still fit next to the
// streamed operands. With the checkpoint store in the tile loop they no
// longer do at head_dim 128, so that variant keeps one, and neither do the
// precise products' hi/lo operands.
template <int D, bool Ckpt, bool Precise>
constexpr int k2_atoms = (Ckpt || Precise) && D > 64 ? 1 : 2;

template <int D, int Atoms>
struct K2Shape {
  static constexpr int atoms = Atoms;
  static constexpr int key_blocks = D / chunk;
  static constexpr int rows = atoms * slice_rows;
  static constexpr int sub_groups = D / rows;
  static constexpr int work_group_size = sub_groups * sub_group_size;
};

// Key blocks of Kt and Qt in flight in step 1 (loaded NB - 1 ahead).
constexpr int k2_kb_buffers = 2;

// Tiles K2 prefetches ahead of the one it works on.
constexpr int k2_prefetch_distance = 2;

// The 2D prefetch unit: 32 rows of 64 bytes. A tile's Kt, Qt and Kr planes are
// two units each, INV' | M and Gm one each.
using Prefetch64 = cute::XE_PREFETCH_2D<32, 2 * chunk, 16>;
constexpr int prefetch_units = 8;

// Rows v0 .. v0 + 8 Atoms - 1 of a sub-group's state slice to row `row` of
// `sink`, `offset` elements in (the slice's first row): one block write per
// value row (element kb of lane l is key 16 kb + l) when the rows are 16-byte
// aligned, lane-wise stores otherwise.
template <int D, int Atoms, int KB>
inline void store_rows(
    const kda::StateSink& sink,
    int64_t row,
    int64_t offset,
    const CVec (&S)[Atoms][KB]) {
  auto store = [&](auto* base, auto bits) {
    using E = std::remove_pointer_t<decltype(base)>;
    E* const dst = base + row * sink.row_stride + offset;
    const bool blocks = reinterpret_cast<uintptr_t>(base) % 16 == 0 &&
                        sink.row_stride * sizeof(E) % 16 == 0;
#pragma unroll
    for (int a = 0; a < Atoms; ++a) {
#pragma unroll
      for (int i = 0; i < slice_rows; ++i) {
        E* const dst_row = dst + (a * slice_rows + i) * D;
        vec<E, KB> v;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
          v[kb] = bits(S[a][kb][i]);
        }
        if (blocks) {
          block_store(dst_row, v);
        } else {
          const int lane = static_cast<int>(
              sycl::ext::oneapi::this_work_item::get_sub_group()
                  .get_local_linear_id());
#pragma unroll
          for (int kb = 0; kb < KB; ++kb) {
            dst_row[kb * sub_group_size + lane] = v[kb];
          }
        }
      }
    }
  };
  switch (sink.dtype) {
    case kda::Dtype::bf16:
      store(
          static_cast<uint16_t*>(sink.ptr), [](float x) { return to_bf16(x); });
      break;
    case kda::Dtype::f16:
      store(static_cast<uint16_t*>(sink.ptr), [](float x) {
        return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(x));
      });
      break;
    default:
      store(static_cast<uint32_t*>(sink.ptr), [](float x) {
        return sycl::bit_cast<uint32_t>(x);
      });
  }
}

// `Precise` (the unbounded gates) splits each fp32 A operand (the state S,
// V - X and U) into bf16 hi + lo, as FlashInfer's KdaFusedTC does, so the
// products carry the fp32 state instead of its bf16 rounding.
template <int D, bool Ckpt, bool Precise>
inline void k2_kernel(const Params& p, sycl::nd_item<1> item) {
  using Shape = K2Shape<D, k2_atoms<D, Ckpt, Precise>>;
  constexpr int Atoms = Shape::atoms;
  constexpr int KB = Shape::key_blocks;
  constexpr int sub_groups = Shape::sub_groups;
  constexpr int rows = Shape::rows;
  constexpr int row_bytes = D * 2;
  constexpr int pairs = KB / 2;
  static_assert(KB % 2 == 0, "Kr is streamed two key blocks at a time");
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int sg_id = static_cast<int>(sg.get_group_linear_id());
  const int num_heads = p.num_heads;
  const int group = static_cast<int>(item.get_group(0));
  const int head = group % num_heads;
  const int seq = group / num_heads;

  // The sequence's local tiles in this segment: those whose global tile lies
  // in [tile_begin, tile_end). Global tiles grow with the local index.
  const int seq_tiles = p.tiles[seq];
  const int rank = seq_tiles > 0 ? p.seq_rank[seq] : 0;
  auto global_tile = [&](int j) { return p.tile_offset[j] + rank; };
  auto first_at = [&](int lo, int g) {
    int hi = seq_tiles;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (global_tile(mid) >= g) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    return lo;
  };
  const int j_lo = first_at(0, p.tile_begin);
  const int j_hi = first_at(j_lo, p.tile_end);
  if (j_lo >= j_hi) {
    return;
  }
  // An earlier segment already folded the sequence's tiles before j_lo into
  // the state.
  const int resumed = j_lo;
  const int seq_begin = p.cu_seqlens[seq];
  const int seq_end = p.cu_seqlens[seq + 1];
  const int bos = seq_begin + resumed * chunk;
  const int n_tiles = j_hi - j_lo;
  const int ckpt_tokens = p.checkpoints.resolve(seq, seq_end - seq_begin);
  // Sequence tile after which the checkpoint is taken, -1 for none.
  const int ckpt_tile = ckpt_tokens > 0 ? ckpt_tokens / chunk - 1 : -1;
  const int v0 = sg_id * rows;
  const int64_t head_off = static_cast<int64_t>(head) * D;
  const int64_t state_head =
      static_cast<int64_t>(head) * D * D + static_cast<int64_t>(v0) * D;
  float* const state = p.state + seq * p.state_stride + state_head;
  auto ws_of = [&](int lt) {
    return static_cast<int64_t>(global_tile(j_lo + lt) - p.tile_begin) *
               num_heads +
           head;
  };

  // The sub-groups of a work-group read the same tile operands; each
  // prefetches its share of the 8 units of a tile and of the 64-byte columns
  // of the tile's V rows.
  constexpr int units_per_sg = (prefetch_units + sub_groups - 1) / sub_groups;
  int* pf_pl[units_per_sg];
  const char* pf_plane[units_per_sg];
  int64_t pf_tile_bytes[units_per_sg];
  bool pf_on[units_per_sg];
#pragma unroll
  for (int j = 0; j < units_per_sg; ++j) {
    const int unit = sg_id + j * sub_groups;
    pf_on[j] = unit < prefetch_units;
    const char* plane = reinterpret_cast<const char*>(p.gm);
    int64_t bytes = D * 4;
    if (unit < 6) {
      const uint16_t* planes[3] = {p.kt, p.qt, p.kr};
      plane = reinterpret_cast<const char*>(planes[unit / 2]) +
              (unit % 2) * (chunk * row_bytes / 2);
      bytes = chunk * row_bytes;
    } else if (unit == 6) {
      plane = reinterpret_cast<const char*>(p.im);
      bytes = chunk * im_width * 2;
    }
    pf_plane[j] = plane;
    pf_tile_bytes[j] = bytes;
    const int unit_rows =
        sycl::min<int>(unit < 6 ? bytes / 2 : bytes, 2 * chunk * 64) / 64;
    pf_pl[j] = block2d_payload(plane, 64, unit_rows, 64, 16, 2 * chunk, 1);
  }
  // V rows: the surface base is aligned down to 64 bytes and the remainder
  // moved into x.
  constexpr int v_columns = D * 2 / 64;
  constexpr int v_columns_per_sg = (v_columns + sub_groups - 1) / sub_groups;
  int v_x0;
  int* const v_pl =
      rows_payload<D>(p.v, p.v_stride, head_off, p.num_tokens, v_x0);
  auto prefetch_tile = [&](int lt) {
#pragma unroll
    for (int j = 0; j < units_per_sg; ++j) {
      if (pf_on[j]) {
        block2d_set_base(pf_pl[j], pf_plane[j] + ws_of(lt) * pf_tile_bytes[j]);
        Prefetch64::copy(pf_pl[j]);
      }
    }
    block2d_set_y(v_pl, bos + lt * chunk);
#pragma unroll
    for (int j = 0; j < v_columns_per_sg; ++j) {
      const int column = sg_id + j * sub_groups;
      if (column < v_columns) {
        block2d_set_x(v_pl, v_x0 + 16 * column);
        PrefetchRows::copy(v_pl);
      }
    }
  };
  for (int lt = 0; lt < sycl::min(k2_prefetch_distance, n_tiles); ++lt) {
    prefetch_tile(lt);
  }

  CVec S[Atoms][KB];
  const bool load_state = resumed > 0 || p.has_initial_state;
#pragma unroll
  for (int a = 0; a < Atoms; ++a) {
#pragma unroll
    for (int i = 0; i < slice_rows; ++i) {
#pragma unroll
      for (int kb = 0; kb < KB; ++kb) {
        S[a][kb][i] =
            load_state
                ? state[(a * slice_rows + i) * D + kb * sub_group_size + lane]
                : 0.0f;
      }
    }
  }

  int* const kt_pl =
      block2d_payload(p.kt, row_bytes, chunk, row_bytes, 8, chunk, 1);
  int* const qt_pl =
      block2d_payload(p.qt, row_bytes, chunk, row_bytes, 8, chunk, 1);
  int* const kr_pl =
      block2d_payload(p.kr, row_bytes, chunk, row_bytes, chunk, chunk, 2);
  int* const im_pl =
      block2d_payload(p.im, im_width * 2, chunk, im_width * 2, 8, chunk, 1);

  // V^T of tile lt: lane t holds token t0 + t, values v0 .. v0 + rows - 1.
  // Tokens past the sequence reread its last token; step 2 zeroes them.
  // Rows are only 16-byte aligned, so V and O move in 16-byte pieces.
  using VPiece = vec<uint32_t, 4>;
  using VRow = VPiece[Atoms];
  auto load_v = [&](int lt, VRow& dst) {
    const int row = sycl::min(bos + lt * chunk + lane, seq_end - 1);
    const auto* src = reinterpret_cast<const VPiece*>(
        p.v + static_cast<int64_t>(row) * p.v_stride + head_off + v0);
#pragma unroll
    for (int a = 0; a < Atoms; ++a) {
      dst[a] = src[a];
    }
  };

  for (int lt = 0; lt < n_tiles; ++lt) {
    if (lt + k2_prefetch_distance < n_tiles) {
      prefetch_tile(lt + k2_prefetch_distance);
    }
    const int64_t ws = ws_of(lt);
    const int t0 = bos + lt * chunk;
    const int valid = sycl::min(chunk, seq_end - t0);
    const int64_t tile_off = ws * chunk * D;
    VRow v_bits;
    load_v(lt, v_bits);

    // Step 1: X^T = S Kt^T, Y^T = S Qt^T. The B operands stream in one key
    // block ahead, so only two of the 2 x KB blocks are live.
    block2d_set_base(kt_pl, p.kt + tile_off);
    block2d_set_base(qt_pl, p.qt + tile_off);
    BVec kt_f[k2_kb_buffers];
    BVec qt_f[k2_kb_buffers];
    auto load_kb = [&](auto kb_c) {
      constexpr int kb = decltype(kb_c)::value;
      block2d_set_x(kt_pl, 8 * kb);
      load_rows_t(kt_pl, kt_f[kb % k2_kb_buffers]);
      block2d_set_x(qt_pl, 8 * kb);
      load_rows_t(qt_pl, qt_f[kb % k2_kb_buffers]);
    };
    // With one atom, even and odd key blocks accumulate separately to halve
    // the dependent DPAS chain.
    constexpr int chains = Atoms == 1 ? 2 : 1;
    CVec x[Atoms][chains];
    CVec y[Atoms][chains];
    constexpr int NB = k2_kb_buffers;
    static_for<NB - 1>([&](auto kb_c) { load_kb(kb_c); });
    static_for<KB>([&](auto kb_c) {
      constexpr int kb = decltype(kb_c)::value;
      constexpr int c = kb % chains;
      if constexpr (kb + NB - 1 < KB) {
        if constexpr (kb > 0) {
          // Buffer (kb + NB - 1) % NB was last read by key block kb - 1.
          order_after(
              kt_f[(kb + NB - 1) % NB], x[Atoms - 1][(kb - 1) % chains]);
          order_after(
              qt_f[(kb + NB - 1) % NB], y[Atoms - 1][(kb - 1) % chains]);
        }
        load_kb(std::integral_constant<int, kb + NB - 1>{});
      }
      static_for<Atoms>([&](auto a_c) {
        constexpr int a = decltype(a_c)::value;
        const AVec av = Precise ? to_a_hi(S[a][kb]) : to_a(S[a][kb]);
        if constexpr (kb < chains) {
          dpas_zero(x[a][c], av, kt_f[kb % NB]);
          dpas_zero(y[a][c], av, qt_f[kb % NB]);
        } else {
          dpas(x[a][c], av, kt_f[kb % NB]);
          dpas(y[a][c], av, qt_f[kb % NB]);
        }
        if constexpr (Precise) {
          const AVec av_lo = to_a_lo(S[a][kb], av);
          dpas(x[a][c], av_lo, kt_f[kb % NB]);
          dpas(y[a][c], av_lo, qt_f[kb % NB]);
        }
      });
    });

    // V is first used here, so its load overlaps step 1.
#pragma unroll
    for (int a = 0; a < Atoms; ++a) {
      order_after(v_bits[a], x[Atoms - 1][0]);
    }
    BVec inv_f;
    BVec m_f;
    order_after(inv_f, x[Atoms - 1][0]);
    block2d_set_base(im_pl, p.im + ws * chunk * im_width);
    block2d_set_x(im_pl, 0);
    load_rows_t(im_pl, inv_f);
    block2d_set_x(im_pl, 8);
    load_rows_t(im_pl, m_f);

    // Steps 2-4: D^T = V^T - X^T (beta is folded into INV'), U^T = D^T INV'^T,
    // O^T = Y^T + U^T M^T. Tokens past the sequence are zero: INV' ignores
    // them, but they must stay finite.
    AVec au[Atoms];
    AVec au_lo[Atoms];
    static_for<Atoms>([&](auto a_c) {
      constexpr int a = decltype(a_c)::value;
      CVec d;
#pragma unroll
      for (int i = 0; i < slice_rows; ++i) {
        const uint32_t pair = v_bits[a][i / 2];
        const float vi = lane < valid
                             ? from_bf16(
                                   static_cast<uint16_t>(
                                       i % 2 == 0 ? pair & 0xffff : pair >> 16))
                             : 0.0f;
        float xi = x[a][0][i];
        if constexpr (chains == 2) {
          xi += x[a][1][i];
          y[a][0][i] += y[a][1][i];
        }
        d[i] = vi - xi;
      }
      CVec u;
      const AVec ad = Precise ? to_a_hi(d) : to_a(d);
      dpas_zero(u, ad, inv_f);
      if constexpr (Precise) {
        dpas(u, to_a_lo(d, ad), inv_f);
      }
      au[a] = Precise ? to_a_hi(u) : to_a(u);
      dpas(y[a][0], au[a], m_f);
      if constexpr (Precise) {
        au_lo[a] = to_a_lo(u, au[a]);
        dpas(y[a][0], au_lo[a], m_f);
      }
    });

    // Valid tokens only, so a tail tile never writes the next sequence.
    if (lane < valid) {
      auto* dst = reinterpret_cast<VPiece*>(
          p.out + static_cast<int64_t>(t0 + lane) * p.out_stride + head_off +
          v0);
#pragma unroll
      for (int a = 0; a < Atoms; ++a) {
        VPiece o;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          o[e] = static_cast<uint32_t>(to_bf16(y[a][0][2 * e])) |
                 static_cast<uint32_t>(to_bf16(y[a][0][2 * e + 1])) << 16;
        }
        dst[a] = o;
      }
    }

    // Step 5: S = S diag(Gm) + U^T Kr, Kr streamed one pair of key blocks
    // ahead.
    BVec2 kr_f[2];
    block2d_set_base(kr_pl, p.kr + tile_off);
    auto load_kr = [&](auto m_c) {
      constexpr int m = decltype(m_c)::value;
      block2d_set_x(kr_pl, 2 * chunk * m);
      load_rows_vnni(kr_pl, kr_f[m % 2]);
    };
    load_kr(std::integral_constant<int, 0>{});
    const vec<uint32_t, KB> gm_bits = block_load<vec<uint32_t, KB>>(
        reinterpret_cast<const uint32_t*>(p.gm + ws * D));
    static_for<pairs>([&](auto m_c) {
      constexpr int m = decltype(m_c)::value;
      if constexpr (m + 1 < pairs) {
        if constexpr (m > 0) {
          order_after(kr_f[(m + 1) % 2], S[Atoms - 1][2 * m - 1]);
        }
        load_kr(std::integral_constant<int, m + 1>{});
      }
      static_for<2>([&](auto h_c) {
        constexpr int h = decltype(h_c)::value;
        constexpr int kb = 2 * m + h;
        const float decay = sycl::bit_cast<float>(gm_bits[kb]);
        static_for<Atoms>([&](auto a_c) {
          constexpr int a = decltype(a_c)::value;
#pragma unroll
          for (int i = 0; i < slice_rows; ++i) {
            S[a][kb][i] *= decay;
          }
          dpas<h * sizeof(BVec)>(S[a][kb], au[a], kr_f[m % 2]);
          if constexpr (Precise) {
            dpas<h * sizeof(BVec)>(S[a][kb], au_lo[a], kr_f[m % 2]);
          }
        });
      });
    });

    if constexpr (Ckpt) {
      if (resumed + lt == ckpt_tile) {
        store_rows<D>(p.checkpoints.state, seq, state_head, S);
      }
    }
  }

#pragma unroll
  for (int a = 0; a < Atoms; ++a) {
#pragma unroll
    for (int i = 0; i < slice_rows; ++i) {
#pragma unroll
      for (int kb = 0; kb < KB; ++kb) {
        state[(a * slice_rows + i) * D + kb * sub_group_size + lane] =
            S[a][kb][i];
      }
    }
  }
}

}  // namespace kda_flash_xe2
