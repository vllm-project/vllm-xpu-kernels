// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Portions derived from FlashKDA (https://github.com/MoonshotAI/FlashKDA),
// Copyright (c) 2026 MoonshotAI
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

#include <cute/tensor.hpp>

#include "../kda_common.hpp"

// FlashKDA-style KDA prefill for Xe2 (chunk size 16, bounded sigmoid gate).
//
// FlashKDA works in the log2 domain on 16-token tiles. With the bounded gate
// every token decays each key channel by at most |lower_bound| nats, so the
// cumulative log2-decay G of a tile stays within 16 * |lower_bound| * log2(e)
// (about 115 at -5) and both 2^G and 2^-G fit the bf16/fp32 exponent range:
// unlike the 64-token pipeline (chunk_kda_kernels_xe2.hpp) nothing is clamped
// and no sequence has to be recomputed token by token.
//
// Per (tile, head), with the gate g2 = lower_bound * log2(e) *
// sigmoid(exp(A_log) * (raw_gate + dt_bias)), G its inclusive cumsum over the
// tile and Gamma = G of the last valid row:
//   Qt = q_hat * 2^G * scale        Kt = k_hat * 2^G
//   Kh = k_hat * 2^-G               Kr = k_hat * 2^(Gamma - G)
//   L  = StrictTril(Kt Kh^T) * diag(beta) (rows)
//   INV' = (I + L)^-1 * diag(beta)  M = Tril(Qt Kh^T)
//   Gm = 2^Gamma
// and per tile, in order, with the fp32 state S[value][key]:
//   X = Kt S^T, U = INV' (V - X), O = Qt S^T + M U,
//   S = S diag(Gm) + U^T Kr.
//
// Three launches per segment of global tiles (`flash_kda_xe2`):
//   prefix  prefix[n] = sum_{m < n} ceil(len_m / 16) (once per call)
//   K1      one sub-group per (tile, head), fully parallel; writes Qt, Kt, Kr,
//           INV' | M and Gm into the workspace.
//   K2      sequential over a sequence's tiles. A sub-group owns 8 value rows
//           of S in registers (the C layout of one 8-row DPAS atom), so every
//           product is a single M = 8 DPAS chain and a head's 128 rows spread
//           over 16 sub-groups, split over `Parts` work-groups. The tile
//           operands come straight from block-2D loads in DPAS B layout.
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
  const float* a_log;    // [heads]
  const float* dt_bias;  // [heads * dim] or null
  float lower_bound_log2;
  float scale;
  bool l2norm;
  const int* cu_seqlens;  // sanitized
  const int* prefix;      // [num_seqs + 1] tiles before each sequence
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
  int tile_begin;
  int tile_end;
};

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

inline uint16_t to_bf16(float x) {
  return sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(x));
}

inline float from_bf16(uint16_t bits) {
  return sycl::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}

inline AVec to_a(const CVec& c) {
  AVec a;
#pragma unroll
  for (int i = 0; i < slice_rows; ++i) {
    a[i] = to_bf16(c[i]);
  }
  return a;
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

inline void block2d_set_x(int* payload, int x) {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(payload, x);
#else
  (void)payload, (void)x;
#endif
}

// A 16-row x 8-dword block, transposed: lane n gets row n, dword j its
// columns 2j, 2j + 1, i.e. the B operand of `A @ rows^T`.
using LoadRowsT = cute::XE_LOAD_2D_TRANSPOSE<32, chunk, 8>;
// Two 16 x 16 bf16 blocks, VNNI: the B operands of `A @ rows` for two
// adjacent 16-column blocks.
using LoadRowsVnni = cute::XE_LOAD_2D_VNNI<16, chunk, 2 * chunk, chunk>;

// ---------------------------------------------------------------------------
// Tile prefix
// ---------------------------------------------------------------------------

constexpr int prefix_work_group_size = 256;

inline void prefix_kernel(
    int* prefix, const int* cu_seqlens, int num_seqs, sycl::nd_item<1> item) {
  const auto group = item.get_group();
  const int lane = static_cast<int>(item.get_local_id(0));
  int carry = 0;
  if (lane == 0) {
    prefix[0] = 0;
  }
  for (int base = 0; base < num_seqs; base += prefix_work_group_size) {
    const int n = base + lane;
    const int tiles =
        n < num_seqs ? (cu_seqlens[n + 1] - cu_seqlens[n] + chunk - 1) / chunk
                     : 0;
    const int sum =
        sycl::inclusive_scan_over_group(group, tiles, sycl::plus<int>()) +
        carry;
    if (n < num_seqs) {
      prefix[n + 1] = sum;
    }
    carry = sycl::group_broadcast(group, sum, prefix_work_group_size - 1);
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

template <int D>
inline void k1_kernel(const Params& p, uint16_t* kh, sycl::nd_item<1> item) {
  constexpr int V = K1Shape<D>::lane_channels;
  constexpr int pitch = K1Shape<D>::kh_pitch;
  using Row = vec<uint16_t, V>;
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int num_heads = p.num_heads;
  const int group = static_cast<int>(item.get_group(0));
  const int head = group % num_heads;
  const int tile = p.tile_begin + group / num_heads;
  if (tile >= sycl::min(p.prefix[p.num_seqs], p.tile_end)) {
    return;
  }
  // The sequence owning `tile`: the last one starting at or before it, which
  // is never empty because `tile < prefix[num_seqs]`.
  int lo = 0;
  int hi = p.num_seqs - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (p.prefix[mid] <= tile) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  const int t0 = p.cu_seqlens[lo] + (tile - p.prefix[lo]) * chunk;
  const int valid = sycl::min(chunk, p.cu_seqlens[lo + 1] - t0);
  const int64_t ws =
      static_cast<int64_t>(tile - p.tile_begin) * num_heads + head;
  const int64_t head_off = static_cast<int64_t>(head) * D;
  auto row_of = [&](const uint16_t* base, int64_t stride, int r) {
    return base + static_cast<int64_t>(t0 + r) * stride + head_off;
  };

  // Log2-domain gate step: lb2 * sigmoid(a * (x + b)) = lb2 / (1 + 2^z),
  // z = -a * log2(e) * (x + b).
  const float coef = -sycl::exp(p.a_log[head]) * log2e;
  float z_off[V];
#pragma unroll
  for (int e = 0; e < V; ++e) {
    z_off[e] = p.dt_bias == nullptr
                   ? 0.0f
                   : coef * p.dt_bias[head_off + sub_group_size * e + lane];
  }
  const float lb2 = p.lower_bound_log2;
  auto gate_step = [&](uint16_t raw, int e) {
    return lb2 * sycl::native::recip(
                     1.0f + sycl::native::exp2(
                                sycl::fma(coef, from_bf16(raw), z_off[e])));
  };

  // Gamma first: Kr needs 2^(Gamma - G) for every row.
  float gamma[V];
#pragma unroll
  for (int e = 0; e < V; ++e) {
    gamma[e] = 0.0f;
  }
  for (int r = 0; r < valid; ++r) {
    const Row g = block_load<Row>(row_of(p.gate, p.gate_stride, r));
#pragma unroll
    for (int e = 0; e < V; ++e) {
      gamma[e] += gate_step(g[e], e);
    }
  }
  float gm[V];
#pragma unroll
  for (int e = 0; e < V; ++e) {
    gm[e] = sycl::native::exp2(gamma[e]);
  }

  float beta_lane = 0.0f;
  if (lane < valid) {
    beta_lane = kda_gate::native_beta_from_logit(p.beta.load(t0 + lane, head));
  }

  const int64_t tile_off = ws * chunk * D;
  AVec kt_a[2][V];
  AVec qt_a[2][V];
  float cum[V];
#pragma unroll
  for (int e = 0; e < V; ++e) {
    cum[e] = 0.0f;
  }
#pragma unroll
  for (int r = 0; r < chunk; ++r) {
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
    q_mul = live ? q_mul : 0.0f;
    k_mul = live ? k_mul : 0.0f;

    Row qt_row;
    Row kt_row;
    Row kr_row;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      if (live) {
        cum[e] += gate_step(gr[e], e);
      }
      const float decay = sycl::native::exp2(cum[e]);
      const float inv_decay = sycl::native::exp2(-cum[e]);
      const float kn = kv[e] * k_mul;
      const float kh_v = kn * inv_decay;
      qt_row[e] = to_bf16(qv[e] * q_mul * decay);
      kt_row[e] = to_bf16(kn * decay);
      kr_row[e] = to_bf16(kh_v * gm[e]);
      kh[r * pitch + sub_group_size * e + lane] = to_bf16(kh_v);
      kt_a[r / slice_rows][e][r % slice_rows] = kt_row[e];
      qt_a[r / slice_rows][e][r % slice_rows] = qt_row[e];
    }
    block_store(p.qt + tile_off + r * D, qt_row);
    block_store(p.kt + tile_off + r * D, kt_row);
    block_store(p.kr + tile_off + r * D, kr_row);
  }
  {
    vec<uint32_t, V> bits;
#pragma unroll
    for (int e = 0; e < V; ++e) {
      bits[e] = sycl::bit_cast<uint32_t>(gm[e]);
    }
    block_store(reinterpret_cast<uint32_t*>(p.gm + ws * D), bits);
  }
  sycl::group_barrier(sg);

  // C1 = Kt Kh^T, C2 = Qt Kh^T; one B operand per 16-channel block.
  CVec c1[2];
  CVec c2[2];
  const uint32_t* const kh_lane =
      reinterpret_cast<const uint32_t*>(kh + lane * pitch);
#pragma unroll
  for (int kb = 0; kb < V; ++kb) {
    BVec b;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      b[j] = kh_lane[kb * (chunk / 2) + j];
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

// ---------------------------------------------------------------------------
// K2: one work-group per (sequence, head, part). Sub-group s of part p owns
// value rows v0 = 8 * (p * sub_groups + s) .. v0 + 7 of S, kept as one C
// vector per 16-key block: element i of lane l is S[v0 + i][16 kb + l].
// Per tile, in the transposed form of FlashKDA's products:
//   X^T = S Kt^T, Y^T = S Qt^T          (A = bf16(S), B = Kt / Qt rows)
//   U^T = (V^T - X^T) INV'^T            (B = INV' rows)
//   O^T = Y^T + U^T M^T                 (B = M rows)
//   S   = S diag(Gm) + U^T Kr           (B = Kr, VNNI)
// so S keeps the state's [value][key] orientation and every A operand is a C
// vector converted to bf16 in place.
// ---------------------------------------------------------------------------

template <int D, int Parts>
struct K2Shape {
  static constexpr int key_blocks = D / chunk;
  static constexpr int sub_groups = D / slice_rows / Parts;
  static constexpr int work_group_size = sub_groups * sub_group_size;
  static_assert(sub_groups * Parts * slice_rows == D);
};

template <int D, int Parts>
inline void k2_kernel(const Params& p, sycl::nd_item<1> item) {
  constexpr int KB = K2Shape<D, Parts>::key_blocks;
  constexpr int sub_groups = K2Shape<D, Parts>::sub_groups;
  constexpr int row_bytes = D * 2;
  static_assert(KB % 2 == 0, "Kr is loaded two key blocks at a time");
  auto sg = item.get_sub_group();
  const int lane = static_cast<int>(sg.get_local_linear_id());
  const int sg_id = static_cast<int>(sg.get_group_linear_id());
  const int num_heads = p.num_heads;
  const int group = static_cast<int>(item.get_group(0));
  const int part = group % Parts;
  const int head = (group / Parts) % num_heads;
  const int seq = group / Parts / num_heads;

  const int seq_tile0 = p.prefix[seq];
  const int tile_lo = sycl::max(seq_tile0, p.tile_begin);
  const int tile_hi = sycl::min(p.prefix[seq + 1], p.tile_end);
  if (tile_lo >= tile_hi) {
    return;
  }
  // An earlier segment already folded the sequence's tiles before tile_lo
  // into the state.
  const int resumed = tile_lo - seq_tile0;
  const int seq_begin = p.cu_seqlens[seq];
  const int seq_end = p.cu_seqlens[seq + 1];
  const int bos = seq_begin + resumed * chunk;
  const int n_tiles = tile_hi - tile_lo;
  const int ckpt_tokens = p.checkpoints.resolve(seq, seq_end - seq_begin);
  // Sequence tile after which the checkpoint is taken, -1 for none.
  const int ckpt_tile = ckpt_tokens > 0 ? ckpt_tokens / chunk - 1 : -1;
  const int v0 = (part * sub_groups + sg_id) * slice_rows;
  const int64_t head_off = static_cast<int64_t>(head) * D;
  const int64_t state_head =
      static_cast<int64_t>(head) * D * D + static_cast<int64_t>(v0) * D;
  float* const state = p.state + seq * p.state_stride + state_head;

  CVec S[KB];
  const bool load_state = resumed > 0 || p.has_initial_state;
#pragma unroll
  for (int i = 0; i < slice_rows; ++i) {
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      S[kb][i] = load_state ? state[i * D + kb * sub_group_size + lane] : 0.0f;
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

  for (int lt = 0; lt < n_tiles; ++lt) {
    const int64_t ws =
        static_cast<int64_t>(tile_lo - p.tile_begin + lt) * num_heads + head;
    const int t0 = bos + lt * chunk;
    const int valid = sycl::min(chunk, seq_end - t0);
    const int64_t tile_off = ws * chunk * D;

    BVec kt_f[KB];
    BVec qt_f[KB];
    block2d_set_base(kt_pl, p.kt + tile_off);
    block2d_set_base(qt_pl, p.qt + tile_off);
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      block2d_set_x(kt_pl, 8 * kb);
      LoadRowsT::copy(kt_pl, reinterpret_cast<uint32_t*>(&kt_f[kb]));
      block2d_set_x(qt_pl, 8 * kb);
      LoadRowsT::copy(qt_pl, reinterpret_cast<uint32_t*>(&qt_f[kb]));
    }
    // V^T: lane t holds token t0 + t, values v0 .. v0 + 7.
    const int v_row = sycl::min(lane, valid - 1);
    const vec<uint16_t, slice_rows> v_bits =
        *reinterpret_cast<const vec<uint16_t, slice_rows>*>(
            p.v + static_cast<int64_t>(t0 + v_row) * p.v_stride + head_off +
            v0);

    // Step 1: X^T = S Kt^T, Y^T = S Qt^T; even and odd key blocks accumulate
    // separately to halve the dependent DPAS chain.
    CVec x0, x1, y0, y1;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      const AVec a = to_a(S[kb]);
      CVec& x = kb % 2 == 0 ? x0 : x1;
      CVec& y = kb % 2 == 0 ? y0 : y1;
      if (kb < 2) {
        dpas_zero(x, a, kt_f[kb]);
        dpas_zero(y, a, qt_f[kb]);
      } else {
        dpas(x, a, kt_f[kb]);
        dpas(y, a, qt_f[kb]);
      }
    }

    BVec inv_f;
    BVec m_f;
    block2d_set_base(im_pl, p.im + ws * chunk * im_width);
    block2d_set_x(im_pl, 0);
    LoadRowsT::copy(im_pl, reinterpret_cast<uint32_t*>(&inv_f));
    block2d_set_x(im_pl, 8);
    LoadRowsT::copy(im_pl, reinterpret_cast<uint32_t*>(&m_f));
    BVec2 kr_f[KB / 2];
    block2d_set_base(kr_pl, p.kr + tile_off);
#pragma unroll
    for (int m = 0; m < KB / 2; ++m) {
      block2d_set_x(kr_pl, 2 * chunk * m);
      LoadRowsVnni::copy(kr_pl, reinterpret_cast<uint32_t*>(&kr_f[m]));
    }
    const vec<uint32_t, KB> gm_bits = block_load<vec<uint32_t, KB>>(
        reinterpret_cast<const uint32_t*>(p.gm + ws * D));

    // Step 2: D^T = V^T - X^T (beta is folded into INV'). Tokens past the
    // sequence are zero: INV' ignores them, but they must stay finite.
    CVec d;
#pragma unroll
    for (int i = 0; i < slice_rows; ++i) {
      const float vi = lane < valid ? from_bf16(v_bits[i]) : 0.0f;
      d[i] = vi - (x0[i] + x1[i]);
      y0[i] += y1[i];
    }

    // Step 3: U^T = D^T INV'^T.
    CVec u;
    dpas_zero(u, to_a(d), inv_f);
    const AVec au = to_a(u);

    // Step 4: O^T = Y^T + U^T M^T.
    dpas(y0, au, m_f);

    // Step 5: S = S diag(Gm) + U^T Kr.
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      const float decay = sycl::bit_cast<float>(gm_bits[kb]);
#pragma unroll
      for (int i = 0; i < slice_rows; ++i) {
        S[kb][i] *= decay;
      }
      if (kb % 2 == 0) {
        dpas<0>(S[kb], au, kr_f[kb / 2]);
      } else {
        dpas<sizeof(BVec)>(S[kb], au, kr_f[kb / 2]);
      }
    }

    if (resumed + lt == ckpt_tile) {
      const int64_t offset = state_head + lane;
#pragma unroll
      for (int i = 0; i < slice_rows; ++i) {
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
          p.checkpoints.state.store(
              seq, offset + i * D + kb * sub_group_size, S[kb][i]);
        }
      }
    }

    // Valid tokens only, so a tail tile never writes the next sequence.
    if (lane < valid) {
      vec<uint16_t, slice_rows> o;
#pragma unroll
      for (int i = 0; i < slice_rows; ++i) {
        o[i] = to_bf16(y0[i]);
      }
      *reinterpret_cast<vec<uint16_t, slice_rows>*>(
          p.out + static_cast<int64_t>(t0 + lane) * p.out_stride + head_off +
          v0) = o;
    }
  }

#pragma unroll
  for (int i = 0; i < slice_rows; ++i) {
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
      state[i * D + kb * sub_group_size + lane] = S[kb][i];
    }
  }
}

}  // namespace kda_flash_xe2
