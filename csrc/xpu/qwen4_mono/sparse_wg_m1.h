// SPDX-License-Identifier: Apache-2.0
// One-row sparse attention, WG-wide split-K, used by qsa_co_tiles (K3).
// Included after qsa_m1.h.
//
// stage (before the selection barrier of qsa_co_tiles): the KV page-table row
//   (request 0; other requests fall back to the global table) and Q, swizzled
//   into the DPAS A layout, are copied to `extra` SLM in the same load round
//   as the selection, so the KV loads follow the selection after one hop.
// tiles: keys [0, 2048) are cut into 128 chunks of 16; WG g owns chunks
//   g + 32 c (c = 0..3). Sub-group s = (c, slice) = (s / 8, s % 8) loads K and
//   V of chunk c for dims [32 slice, +32) (lane = key, 4 x 32 B per lane, all
//   issued before any use: 64 KB per Xe core in flight at once). Q.K^T partial
//   per slice by DPAS -> SLM; barrier; the softmax of (chunk c, head slice) is
//   one reduction per sub-group (bf16 hi / residual lo P, m, l -> SLM);
//   barrier; P.V by DPAS after an in-sub-group SLM transpose of V, scaled to
//   the WG max; the 4 chunks are summed in SLM -> one partial per WG
//   (acc[8][256], m, l) in w.partial[0][h][g] (tile slot g < 32).
//   Keys [2048, count) (at most 3) are not tiled: the WG that merges head
//   g / 4 scores them itself (fp32) and keeps score + V columns in SLM.
// merge: WG g owns head g/4, 64 columns; 512 threads = 64 columns x 8 slices
//   of 4 WG partials; the tail keys join the final sum.
#pragma once

namespace vllm::xpu::qwen4_mono {

constexpr int WgChunk = 16;
constexpr int WgSlices = 8;                                   // dim slices
constexpr int WgSliceDims = HeadDim / WgSlices;               // 32
constexpr int WgChunkGroups = Subgroups / WgSlices;           // 4 chunks per WG
constexpr int WgMainKeys = Groups * WgChunkGroups * WgChunk;  // 2048
constexpr int WgTailMax = 4;                             // keys merged directly
constexpr int WgKSteps = HeadDim / 16;                   // 16
constexpr int WgMergeCols = HeadDim / (Groups / Heads);  // 64
static_assert(SelectionWidth - 1 - WgMainKeys <= WgTailMax);
static_assert(WgSliceDims == 2 * Subgroup && Heads == WgSlices);
// `extra` SLM layout (dwords)
constexpr int WgPWords =
    2 * Heads * WgChunk / 2;  // 128 per chunk (bf16 hi, lo)
constexpr int WgPOffset = 0;  // P [c][hi|lo][head][key]
constexpr int WgMOffset =
    WgPOffset + WgChunkGroups * WgPWords;  // 512: m [c][head]
constexpr int WgLOffset =
    WgMOffset + WgChunkGroups * Heads;  // 544: l [c][head]
constexpr int WgReqOffset = WgLOffset + WgChunkGroups * Heads;  // 576
constexpr int WgTailSOffset = WgReqOffset + 4;            // 580: tail scores
constexpr int WgTailVOffset = WgTailSOffset + WgTailMax;  // 584: tail V [e][64]
constexpr int WgQOffset = 1024;                           // 1024 dwords
constexpr int WgPageOffset = WgQOffset + WgKSteps * Subgroup * 4;  // 2048
constexpr int WgPageCap = ExtraSlmFloats - WgPageOffset;           // 2048 pages
constexpr int WgRedFloats = WgChunkGroups * Heads * HeadDim;       // 8192 (slm)
constexpr int WgQkFloats =
    WgChunkGroups * WgSlices * Heads * WgChunk;            // 4096 (slm)
constexpr int WgStagePitch = Subgroup + 2;                 // V staging (slm)
constexpr int WgStageWords = Subgroup / 2 * WgStagePitch;  // 144 per sub-group
static_assert(
    WgTailVOffset + WgTailMax * WgMergeCols <= WgQOffset && WgPageCap > 0);
static_assert(
    WgRedFloats <= M1SelectionOffset &&
    WgQkFloats + Subgroups * WgStageWords <= M1SelectionOffset);

// 16 bf16 (32 B) of a row as one LSC d32x8 load per lane (the plain 32-byte
// memcpy of read_pairs becomes 8 dword messages, and the scheduler then sinks
// them next to their uses). Rows are at least 4-byte aligned (paged() requires
// strides % 4 elements); offsets used here are multiples of 16 elements.
#ifdef __SYCL_DEVICE_ONLY__
extern "C" SYCL_EXTERNAL UInt8 __builtin_IB_lsc_load_global_uint8(
    __attribute__((opencl_global)) const UInt8*, int, int);
#endif
inline UInt8 load_row16(const Bf16* ptr) {
#ifdef __SYCL_DEVICE_ONLY__
  const auto* g = reinterpret_cast<__attribute__((opencl_global)) const UInt8*>(
      reinterpret_cast<uintptr_t>(ptr));
  return __builtin_IB_lsc_load_global_uint8(g, 0, 0);
#else
  return read_pairs(ptr);
#endif
}

// Call by every work-item before the barrier that publishes the selection.
inline void sparse_stage_wg_m1(Item item, float* extra, const Step& p) {
  const int lid = item.get_local_linear_id();
  const auto& q = p.qsa;
  auto* ex = reinterpret_cast<int32_t*>(extra);
  const auto* query = reinterpret_cast<const uint32_t*>(p.work->query[0]);
  // A operand of k-step ks for lane l, word j: head 2j + l/8, dims 16 ks + 2 (l
  // % 8), +1
#pragma unroll
  for (int e = lid; e < WgKSteps * Subgroup * 4; e += Threads) {
    const int j = e % 4, l = (e / 4) % Subgroup, ks = e / (4 * Subgroup);
    ex[WgQOffset + e] =
        int32_t(query[(2 * j + l / 8) * (HeadDim / 2) + ks * 8 + l % 8]);
  }
  const int cols =
      q.kv_pages.requests > 0 ? sycl::min(q.kv_pages.columns, WgPageCap) : 0;
  for (int i = lid; i < cols; i += Threads)
    ex[WgPageOffset + i] = q.kv_pages.ids[i];
  // request 0 is cached unconditionally (no dependent load here); other
  // requests read the table from global memory in the tiles
  if (lid == 0) ex[WgReqOffset] = q.requests[0];
}

template <typename SelectionPtr>
inline void sparse_tiles_wg_m1(
    Item item,
    float* slm,
    float* extra,
    const Step& p,
    SelectionPtr selection,
    int count) {
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int sub = sg.get_group_linear_id();
  const int gid = item.get_group_linear_id();
  const int lid = item.get_local_linear_id();
  const auto& q = p.qsa;
  auto& w = *p.work;
  auto* ex = reinterpret_cast<int32_t*>(extra);
  auto* exu = reinterpret_cast<uint32_t*>(extra);
  auto* exf = extra;
  constexpr float Scale = 1.4426950408889634f / 16.f;
  const int req = ex[WgReqOffset];
  const int slice = sub % WgSlices, chunk = sub / WgSlices;
  const int dim0 = slice * WgSliceDims;
  const int main = sycl::min(count, WgMainKeys);
  const int tail = sycl::clamp(count - WgMainKeys, 0, WgTailMax);
  const int local_chunks = sycl::clamp(
      ((main + WgChunk - 1) / WgChunk - gid + Groups - 1) / Groups,
      0,
      WgChunkGroups);
  const bool req_ok = req >= 0 && req < q.kv_pages.requests;
  const auto row_of = [&](int i) -> const Bf16* {
    if (i >= count || !req_ok) return nullptr;
    const int pos = selection[i];
    if (pos < 0) return nullptr;
    const int idx = pos / q.kv.page_size;
    if (idx >= q.kv_pages.columns) return nullptr;
    const int page = req == 0 && idx < WgPageCap
                         ? ex[WgPageOffset + idx]
                         : q.kv_pages.ids[req * q.kv_pages.stride + idx];
    return cache_row(q.kv, page, pos % q.kv.page_size);
  };

  // ---- issue every load first: K, V of this (chunk, slice), then the tail
  // keys
  const bool live = chunk < local_chunks;
  const int key = (gid + Groups * chunk) * WgChunk + lane;
  const Bf16* row = live && key < main ? row_of(key) : nullptr;
  UInt8 k0{}, k1{}, v0w{}, v1w{};
  if (row) {
    k0 = load_row16(row + dim0);
    k1 = load_row16(row + dim0 + 16);
    v0w = load_row16(row + HeadDim + dim0);
    v1w = load_row16(row + HeadDim + dim0 + 16);
  }
  // tail key `sub` (< tail): K . q of the head this WG merges
  const int mhead = gid / (Groups / Heads),
            mcol0 = (gid % (Groups / Heads)) * WgMergeCols;
  const Bf16* trow = sub < tail ? row_of(WgMainKeys + sub) : nullptr;
  // branch-free (a valid dummy address when unused) so that nothing waits here
  const Bf16* dummy = w.query[0];
  const UInt8 tk = load_row16((trow ? trow : dummy) + 16 * lane);
  const UInt8 tq = load_row16(w.query[0] + mhead * HeadDim + 16 * lane);
  uint16_t tv[WgTailMax];
  bool tvok[WgTailMax];
#pragma unroll
  for (int e = 0; e < WgTailMax; ++e) {
    const Bf16* vr =
        lid < WgMergeCols && e < tail ? row_of(WgMainKeys + e) : nullptr;
    tvok[e] = vr != nullptr;
    tv[e] = *reinterpret_cast<const uint16_t*>(
        vr ? vr + HeadDim + mcol0 + lid : dummy);
  }
  UInt4 qa0, qa1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    qa0[j] = exu[WgQOffset + ((2 * slice) * Subgroup + lane) * 4 + j];
    qa1[j] = exu[WgQOffset + ((2 * slice + 1) * Subgroup + lane) * 4 + j];
  }

  // ---- Q.K^T partial of this dim slice -> SLM qk[chunk][slice][head][key]
  auto* qk = slm;
  if (live) {
    Float8 d{};
    mma(d, qa0, k0);
    mma(d, qa1, k1);
    auto* out = qk + ((chunk * WgSlices + slice) * Heads) * WgChunk;
#pragma unroll
    for (int h = 0; h < Heads; ++h)
      out[h * WgChunk + lane] = d[h];
  }
  // V (lane = key) -> DPAS B layout (lane = dim, dword = key pair) through a
  // private SLM block, before the barrier: it overlaps the slowest K arrival
  UInt8 b0{}, b1{};
  if (live) {
    auto* const values =
        reinterpret_cast<uint32_t*>(slm + WgQkFloats) + sub * WgStageWords;
    const int side = lane % 2;
    const int start = lane / 2 * WgStagePitch;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const UInt8 words = i ? v1w : v0w;
      if (i) sycl::group_barrier(sg);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint32_t other = sycl::permute_group_by_xor(sg, words[j], 1);
        values[start + 2 * j + side] =
            side == 0 ? (words[j] & 0xffffu) | (other << 16)
                      : (other >> 16) | (words[j] & 0xffff0000u);
      }
      sycl::group_barrier(sg);
#pragma unroll
      for (int j = 0; j < Subgroup / 2; ++j) {
        if (i)
          b1[j] = values[j * WgStagePitch + lane];
        else
          b0[j] = values[j * WgStagePitch + lane];
      }
    }
  }
  item.barrier(sycl::access::fence_space::local_space);

  // ---- softmax of (chunk, head = slice): P bf16 hi / residual lo in
  // [chunk][hi|lo][head][key] (dword pairs = DPAS A words), m, l in
  // [chunk][head]
  auto* pb = reinterpret_cast<uint16_t*>(exu + WgPOffset);
  auto* mf = exf + WgMOffset;
  auto* lf = exf + WgLOffset;
  if (live) {
    const int h = slice;
    float x[WgSlices];
#pragma unroll
    for (int t = 0; t < WgSlices; ++t)
      x[t] = qk[((chunk * WgSlices + t) * Heads + h) * WgChunk + lane];
    float sum = 0;
#pragma unroll
    for (int t = 0; t < WgSlices; ++t)
      sum += x[t];
    const bool valid = row != nullptr;
    const float sc = valid ? sum * Scale : -1.e30f;
    const float m = sycl::reduce_over_group(sg, sc, sycl::maximum<float>());
    const float e = valid ? sycl::native::exp2(sc - m) : 0.f;
    const float l = sycl::reduce_over_group(sg, e, sycl::plus<float>());
    const Bf16 hi(e);
    const Bf16 lo(e - float(hi));
    pb[((chunk * 2 + 0) * Heads + h) * WgChunk + lane] =
        sycl::bit_cast<uint16_t>(hi);
    pb[((chunk * 2 + 1) * Heads + h) * WgChunk + lane] =
        sycl::bit_cast<uint16_t>(lo);
    if (lane == 0) {
      mf[chunk * Heads + h] = m;
      lf[chunk * Heads + h] = l;
    }
  }
  item.barrier(sycl::access::fence_space::local_space);

  // ---- P.V of this (chunk, slice), scaled to the WG max (lane = head for m)
  float mloc[WgChunkGroups];
#pragma unroll
  for (int c = 0; c < WgChunkGroups; ++c)
    mloc[c] = mf[c * Heads + lane % Heads];
  float mx = -1.e30f;
#pragma unroll
  for (int c = 0; c < WgChunkGroups; ++c)
    mx = sycl::fmax(mx, c < local_chunks ? mloc[c] : -1.e30f);
  Float8 out0{}, out1{};
  if (live) {
    const float fr = sycl::native::exp2(mf[chunk * Heads + lane % Heads] - mx);
    const auto* pw = exu + WgPOffset;
    UInt4 hi, lo;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int hr = 2 * j + lane / 8;
      hi[j] = pw[((chunk * 2 + 0) * Heads + hr) * (WgChunk / 2) + lane % 8];
      lo[j] = pw[((chunk * 2 + 1) * Heads + hr) * (WgChunk / 2) + lane % 8];
    }
    mma(out0, hi, b0);
    mma(out1, hi, b1);
    mma(out0, lo, b0);
    mma(out1, lo, b1);
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
      const float f = sycl::select_from_group(sg, fr, h);
      out0[h] *= f;
      out1[h] *= f;
    }
  }
  // ---- the 4 chunks -> one WG partial (qk died at the softmax barrier, the
  // staging blocks at the first one)
  auto* red = slm;  // [chunk][head][HeadDim]
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
    auto* o = red + (chunk * Heads + h) * HeadDim + dim0 + lane;
    o[0] = out0[h];
    o[Subgroup] = out1[h];
  }
  // tail scores and V columns for the merge (read after the grid sync)
  if (trow) {
    float dot = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      dot += unpack(tq[j], 0) * unpack(tk[j], 0) +
             unpack(tq[j], 1) * unpack(tk[j], 1);
    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
    if (lane == 0) exf[WgTailSOffset + sub] = dot * Scale;
  } else if (sub < WgTailMax && lane == 0) {
    exf[WgTailSOffset + sub] = -1.e30f;
  }
  if (lid < WgMergeCols) {
#pragma unroll
    for (int e = 0; e < WgTailMax; ++e)
      exf[WgTailVOffset + e * WgMergeCols + lid] =
          tvok[e] ? float(sycl::bit_cast<Bf16>(tv[e])) : 0.f;
  }
  item.barrier(sycl::access::fence_space::local_space);
  {
    constexpr int Per = Heads * HeadDim / Threads;  // 4
    const int h = lid / (HeadDim / Per);
    const int d = (lid % (HeadDim / Per)) * Per;
    float mv[WgChunkGroups], lv[WgChunkGroups];
#pragma unroll
    for (int c = 0; c < WgChunkGroups; ++c) {
      mv[c] = mf[c * Heads + h];
      lv[c] = lf[c * Heads + h];
    }
    float m = -1.e30f, l = 0;
#pragma unroll
    for (int c = 0; c < WgChunkGroups; ++c)
      m = sycl::fmax(m, c < local_chunks ? mv[c] : -1.e30f);
#pragma unroll
    for (int c = 0; c < WgChunkGroups; ++c)
      l += c < local_chunks ? sycl::native::exp2(mv[c] - m) * lv[c] : 0.f;
    float x[WgChunkGroups][Per];
#pragma unroll
    for (int c = 0; c < WgChunkGroups; ++c)
#pragma unroll
      for (int e = 0; e < Per; ++e)
        x[c][e] = red[(c * Heads + h) * HeadDim + d + e];
    float* dst = w.partial[0][h][gid];
#pragma unroll
    for (int e = 0; e < Per; ++e) {
      float sum = 0;
#pragma unroll
      for (int c = 0; c < WgChunkGroups; ++c)
        sum += x[c][e];
      dst[d + e] = sum;
    }
    if (d == 0) {
      dst[HeadDim] = m;
      dst[HeadDim + 1] = l;
    }
  }
}

// `extra` must still hold what sparse_tiles_wg_m1 left there (same WG, same
// kernel).
inline void sparse_merge_wg_m1(
    Item item, float* slm, const float* extra, const Step& p, int count) {
  auto& w = *p.work;
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int lid = item.get_local_linear_id();
  const int gid = item.get_group_linear_id();
  constexpr int GroupsPerHead = Groups / Heads;  // 4
  constexpr int Cols = WgMergeCols;              // 64
  constexpr int Parts = Threads / Cols;          // 8
  constexpr int PerPart = Groups / Parts;        // 4
  static_assert(Groups == 2 * Subgroup);
  const int head = gid / GroupsPerHead;
  const int c = lid % Cols, part = lid / Cols;  // part is uniform per sub-group
  const int col = (gid % GroupsPerHead) * Cols + c;
  const int tail = sycl::clamp(count - WgMainKeys, 0, WgTailMax);
  const auto* partial = w.partial[0][head];
  // every load first: own 4 partial columns, (m, l) of all 32 partials
  // lane-parallel
  float v[PerPart], mo[PerPart];
#pragma unroll
  for (int t = 0; t < PerPart; ++t) {
    v[t] = partial[part * PerPart + t][col];
    mo[t] = partial[part * PerPart + t][HeadDim];
  }
  const float ma = partial[lane][HeadDim],
              mb = partial[lane + Subgroup][HeadDim];
  const float la = partial[lane][HeadDim + 1],
              lb = partial[lane + Subgroup][HeadDim + 1];
  const float gate =
      part == 0 ? float(w.projection[0][(2 * head + 1) * HeadDim + col]) : 0.f;
  const float ts = lane < tail ? extra[WgTailSOffset + lane] : -1.e30f;
  const float mx = sycl::reduce_over_group(
      sg, sycl::fmax(sycl::fmax(ma, mb), ts), sycl::maximum<float>());
  float sum = 0;
#pragma unroll
  for (int t = 0; t < PerPart; ++t)
    sum += sycl::native::exp2(mo[t] - mx) * v[t];
  auto* red = slm;  // [part][Cols]
  red[part * Cols + c] = sum;
  item.barrier(sycl::access::fence_space::local_space);
  if (part == 0) {
    const float ft = lane < tail ? sycl::native::exp2(ts - mx) : 0.f;
    const float denom = sycl::reduce_over_group(
        sg,
        sycl::native::exp2(ma - mx) * la + sycl::native::exp2(mb - mx) * lb +
            ft,
        sycl::plus<float>());
    float total = 0;
#pragma unroll
    for (int s = 0; s < Parts; ++s)
      total += red[s * Cols + c];
#pragma unroll
    for (int e = 0; e < WgTailMax; ++e)
      total += sycl::select_from_group(sg, ft, e) *
               extra[WgTailVOffset + e * Cols + c];
    const float attn = denom > 0 ? float(Bf16(total / denom)) : 0.f;
    w.mixer[0][head * HeadDim + col] = Bf16(attn * sigmoid(gate));
  }
}

}  // namespace vllm::xpu::qwen4_mono
