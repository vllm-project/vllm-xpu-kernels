#pragma once

// Single-pass sampled capture top-k for medium and long rows (prefill /
// ragged). The long-row (segmented) part is further below.
//
// Ported from top_k_per_row_prefill's capture paths (medium capture and
// segmented long rows; applications.ai.gpu.vllm-xpu-kernels commits 2bd74dda,
// df33c23c): captureRow, capSelect, capScanDown, the long K0-K2 bodies and
// their constants, unchanged in algorithm. Differences from the original:
//   - nd_item<1>, row geometry from the DSA ragged arguments (row base, length,
//     output bias), unit column stride;
//   - every emitted column gets + bias (DSA out_offsets);
//   - no in-kernel two-pass fallback: a row whose prediction misses returns
//     false and the caller hands it to the existing DSA exact path.
//
// Algorithm (see the original for measurements):
//   phase 0: sample one 64 B line (16 floats) in every 16 lines, histogram the
//            samples on 2048 fp16 bins and cut at the sample rank that projects
//            to 1.75 x topK elements;
//   phase 1: one streaming pass, 8 floats a thread in flight plus the next 8,
//            one float compare per element; captures go to a per-lane private
//            SLM run (13 slots, overflow area behind), each packed as
//            column | fp16-key-offset-from-cut << 16, while a 1024-bin
//            selection histogram (4 fp16 keys a bin) is built for captures
//            only;
//   phase 2: one sub-group finds the boundary bin, one atomic per sub-group
//            claims output runs, boundary-bin ties ranked in registers by one
//            sub-group (rereading floats only for an fp16 key split by the
//            cut).

#include <sycl/sycl.hpp>

#include <cstdint>
#include <limits>

namespace vllm {
namespace dsa_topk {
namespace cap {

static constexpr int kSG = 32;           // sub-group size
static constexpr int kThreads = 128;     // work-group size, one row each
static constexpr int kMaxRow = 1 << 16;  // columns addressable in a slot

inline uint16_t convert_to_uint16(sycl::half hx) {
  const uint16_t bits = sycl::bit_cast<uint16_t>(hx);
  return (bits & 0x8000) ? bits : ~bits & 0x7fff;
}

static constexpr int constexprLog2(int n) {
  int log = 0;
  while (n > 1) {
    n /= 2;
    ++log;
  }
  return log;
}

// Monotone DEcreasing fp16 key: a larger value gets a smaller bin.
template <int kNumFastBins>
inline uint32_t extractFastBinIdx(float x) {
  static_assert((kNumFastBins & (kNumFastBins - 1)) == 0, "power of two");
  static_assert(kNumFastBins <= (1 << 16));
  const sycl::half hx = static_cast<sycl::half>(x);
  return convert_to_uint16(hx) >> (16 - constexprLog2(kNumFastBins));
}

// The smallest float x with extractFastBinIdx(x) < bin, so that v >= cut is
// exactly bin(v) < bin. Undefined at the -0/+0 boundary (callers exclude it).
template <int kNumFastBins>
inline float fastBinLowerFloat(int bin) {
  constexpr int kShift = 16 - constexprLog2(kNumFastBins);
  if (bin <= 0) return std::numeric_limits<float>::infinity();
  if (bin >= kNumFastBins) return -std::numeric_limits<float>::infinity();
  auto keyToHalf = [](uint32_t k) {
    return sycl::bit_cast<sycl::half>(
        static_cast<uint16_t>((k & 0x8000u) ? k : (~k & 0x7fffu)));
  };
  auto widen = [](sycl::half h) {
    const uint16_t b = sycl::bit_cast<uint16_t>(h);
    if ((b & 0x7fffu) == 0x7c00u) return (b & 0x8000u) ? -65536.0f : 65536.0f;
    return static_cast<float>(h);
  };
  const uint32_t key = static_cast<uint32_t>(bin) << kShift;
  const sycl::half hOut = keyToHalf(key);
  const sycl::half hIn = keyToHalf(key - 1);
  float mid = 0.5f * (widen(hOut) + widen(hIn));
  if (sycl::bit_cast<uint16_t>(static_cast<sycl::half>(mid)) !=
      sycl::bit_cast<uint16_t>(hIn)) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(mid);
    mid = sycl::bit_cast<float>(mid < 0.f ? bits - 1u : bits + 1u);
  }
  return mid;
}

static constexpr int kCapLine = 16;
static constexpr int kCapSampleStride = 16;
static constexpr int kCapPlanBins = 2048;
static constexpr int kCapSlots = 1792;
static constexpr int kCapLaneSlots = 13;
static constexpr int kCapOvSlots = kCapSlots - kThreads * kCapLaneSlots;
static constexpr int kCapRankNum = 56;
static constexpr int kCapRankDen = 32;
// Past this topK the plan never fits kCapSlots.
static constexpr int kCapMaxTopK = kCapSlots * kCapRankDen / kCapRankNum;
static constexpr int kCapSelShift = 2;
static constexpr int kCapSelBins = 4096 >> kCapSelShift;
static constexpr int kCapColBits = 16;
static constexpr int kCapKeyBits = 12;
static_assert((kCapSelBins << kCapSelShift) == (1 << kCapKeyBits), "key span");
static_assert(kCapColBits + kCapKeyBits <= 31, "packed slot is non-negative");
static constexpr int kCapTieMax = 96;
// Rows shorter than one sampled stride cannot be planned.
static constexpr int kCapMinRow = kCapLine * kCapSampleStride;

struct CapTieSmem {
  int col[kCapTieMax];
  float key[kCapTieMax];
  int vars[4];  // boundary bin, captures from it up, entries in it, cursor
};

struct CaptureSmem {
  alignas(16) int idx[kCapSlots];
  alignas(16) int sel[kCapSelBins];
  CapTieSmem ties;
  int sgTot[kThreads / kSG];
  int vars[4];  // cut bin, cut count, capture count, overflow cursor
};
static_assert(
    kCapSlots + kCapSelBins >= kCapPlanBins,
    "the plan histogram is laid over idx followed by sel");

using LocalAtomicInt = sycl::atomic_ref<
    int,
    sycl::memory_order::relaxed,
    sycl::memory_scope::work_group,
    sycl::access::address_space::local_space>;

// Walk the histogram from the top until `target` entries are seen; report the
// bin that got there and the count on reaching it (one thread writes).
template <int kBins>
inline void capScanDown(
    const sycl::nd_item<1>& item,
    const sycl::sub_group& sg,
    const int* hist,
    int target,
    int* sgTot,
    int* outBin,
    int* outCnt) {
  constexpr int kPer = kBins / kThreads;
  static_assert(kPer >= 1 && kBins % kThreads == 0, "bins split evenly");
  constexpr int kSgs = kThreads / kSG;
  const int tid = item.get_local_linear_id();
  const int lane = tid % kSG;
  const int sgId = tid / kSG;
  const int base = kBins - kPer * (tid + 1);

  int t[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    t[j] = hist[base + j];
  int mine = 0;
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    mine += t[j];

  int s = mine;
#pragma unroll
  for (int o = 1; o < kSG; o *= 2) {
    const int u = sycl::shift_group_right(sg, s, o);
    if (lane >= o) s += u;
  }
  if (lane == kSG - 1) sgTot[sgId] = s;
  sycl::group_barrier(item.get_group());
  if (sgId == 0) {
    const int v = (lane < kSgs) ? sgTot[lane] : 0;
    int p = v;
#pragma unroll
    for (int o = 1; o < kSG; o *= 2) {
      const int u = sycl::shift_group_right(sg, p, o);
      if (lane >= o) p += u;
    }
    if (lane < kSgs) sgTot[lane] = p - v;
  }
  sycl::group_barrier(item.get_group());

  const int excl = sgTot[sgId] + s - mine;
  if (excl < target && excl + mine >= target) {
    int c = excl;
#pragma unroll
    for (int j = kPer - 1; j >= 0; --j) {
      c += t[j];
      if (c >= target) {
        outBin[0] = base + j;
        outCnt[0] = c;
        break;
      }
    }
  }
}

// Exact top-k of a row whose top-k is entirely captured. Returns whether the
// row is done, the same on every thread; on false the caller redoes the row.
// kSelShift: log2 fp16 keys per selection bin (2 = medium capture, 0 = the
// long path's single-key bins).
template <int kSelShift, int kPerThr, typename Live>
inline bool capSelect(
    const sycl::nd_item<1>& item,
    const int (&pk)[kPerThr],
    Live live,
    int cnt,
    const int* sel,
    CapTieSmem& t,
    const float* input,
    int* out,
    int topK,
    int bias) {
  const auto grp = item.get_group();
  const auto sg = item.get_sub_group();
  const int tid = item.get_local_linear_id();
  const int lane = tid % kSG;
  const int sgId = tid / kSG;
  constexpr int kSelBins = (1 << kCapKeyBits) >> kSelShift;
  constexpr int kBinShift = kCapColBits + kSelShift;
  if (tid == 0) t.vars[3] = 0;

  // Boundary bin, walked up from the cut by sub-group 0, 8 bins a lane.
  if (sgId == 0) {
    constexpr int kPer = 8;
    constexpr int kSpan = kPer * kSG;
    static_assert(kSelBins % kSpan == 0, "whole chunks");
    const int below = cnt - topK;
    int running = 0, bin = -1, at = 0;
    for (int ch = 0; ch < kSelBins; ch += kSpan) {
      const int base = ch + lane * kPer;
      int h[kPer];
      int mine = 0;
#pragma unroll
      for (int j = 0; j < kPer; ++j) {
        h[j] = sel[base + j];
        mine += h[j];
      }
      const int incl =
          sycl::inclusive_scan_over_group(sg, mine, sycl::plus<int>());
      const int excl = running + incl - mine;
      if (excl <= below && excl + mine > below) {
        int c = excl;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
          if (bin < 0 && c + h[j] > below) {
            bin = base + j;
            at = c;
          }
          c += h[j];
        }
      }
      bin = sycl::reduce_over_group(sg, bin, sycl::maximum<int>());
      if (bin >= 0) break;
      running = sycl::group_broadcast(sg, running + incl, kSG - 1);
    }
    at = sycl::reduce_over_group(sg, at, sycl::maximum<int>());
    if (lane == 0) {
      t.vars[0] = bin;
      t.vars[1] = bin >= 0 ? cnt - at : -1;
      t.vars[2] = bin >= 0 ? sel[bin] : 0;
    }
  }
  sycl::group_barrier(grp);
  const int selBin = t.vars[0];
  const int selCnt = t.vars[1];
  const int ties = t.vars[2];
  const int accepted = selCnt - ties;
  const int need = topK - accepted;
  // The top bin's keys are clamped and cannot order its entries.
  if (!(selCnt >= topK && ties <= kCapTieMax && need <= ties &&
        selBin < kSelBins - 1)) {
    return false;
  }

  // Everything above the boundary bin is accepted; one atomic per sub-group
  // claims both runs (accepted count low 16 bits, ties high).
  int nHi = 0, nEq = 0;
#pragma unroll
  for (int r = 0; r < kPerThr; ++r) {
    if (live(r)) {
      const int b = pk[r] >> kBinShift;
      nHi += b > selBin ? 1 : 0;
      nEq += b == selBin ? 1 : 0;
    }
  }
  const int both = nHi | (nEq << 16);
  const int incl = sycl::inclusive_scan_over_group(sg, both, sycl::plus<int>());
  int sgBase = 0;
  if (lane == kSG - 1) sgBase = LocalAtomicInt(t.vars[3]).fetch_add(incl);
  const int pre = sycl::group_broadcast(sg, sgBase, kSG - 1) + incl - both;
  int hiPos = pre & 0xffff;
  int eqPos = pre >> 16;
  constexpr int kColMask = (1 << kCapColBits) - 1;
#pragma unroll
  for (int r = 0; r < kPerThr; ++r) {
    if (live(r)) {
      const int b = pk[r] >> kBinShift;
      const int col = pk[r] & kColMask;
      if (b > selBin) {
        out[hiPos++] = col + bias;
      } else if (b == selBin) {
        t.col[eqPos] = col;
        t.key[eqPos] = float((pk[r] >> kCapColBits) & ((1 << kCapKeyBits) - 1));
        ++eqPos;
      }
    }
  }
  sycl::group_barrier(grp);
  if (sgId != 0) return true;

  // Boundary-bin entries ranked by one sub-group in a single pass on
  // (fp32 value desc, column asc): every lane loads its entries' floats up
  // front (one memory latency), then ranks against batches of entries read
  // from SLM. The original ranked by fp16 key with one sub-group shuffle per
  // entry, then again on floats for a key group the cut splits (almost every
  // row with single-key bins): each shuffle step is a ~120 ns round trip on
  // Xe. The fp16 key is a monotone function of the value, so this is the
  // same total order -- and the same selected set -- as the original.
  constexpr int kTieRegs = kCapTieMax / kSG;
  float tf[kTieRegs];
  int ti[kTieRegs], rk[kTieRegs];
#pragma unroll
  for (int k = 0; k < kTieRegs; ++k) {
    const int j = k * kSG + lane;
    ti[k] = j < ties ? t.col[j] : 0;
    rk[k] = 0;
  }
#pragma unroll
  for (int k = 0; k < kTieRegs; ++k)
    tf[k] = k * kSG + lane < ties ? input[ti[k]] : 0.0f;
  const int used = (ties + kSG - 1) / kSG;
  // Floats into SLM next to the columns; then every lane walks all entries
  // kBatch at a time: kBatch uniform-address SLM loads issued together (one
  // round trip per batch instead of one per entry).
#pragma unroll
  for (int k = 0; k < kTieRegs; ++k)
    if (k * kSG + lane < ties) t.key[k * kSG + lane] = tf[k];
  sycl::group_barrier(sg);
  constexpr int kBatch = 8;
  for (int j0 = 0; j0 < ties; j0 += kBatch) {
    float wf[kBatch];
    int wi[kBatch];
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      const int j = sycl::min(j0 + u, ties - 1);
      wf[u] = t.key[j];
      wi[u] = t.col[j];
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      if (j0 + u >= ties) break;  // uniform
#pragma unroll
      for (int k = 0; k < kTieRegs; ++k) {
        if (k < used)
          rk[k] += (wf[u] > tf[k] || (wf[u] == tf[k] && wi[u] < ti[k])) ? 1 : 0;
      }
    }
  }
#pragma unroll
  for (int k = 0; k < kTieRegs; ++k) {
    if (k * kSG + lane < ties && rk[k] < need)
      out[accepted + rk[k]] = ti[k] + bias;
  }
  return true;
}

// Capture fast path for one row of `length` (> topK) contiguous floats.
// Returns whether the row is done, the same on every thread; on false part of
// `out` may be written and the caller must redo the whole row.
inline bool captureRow(
    const sycl::nd_item<1>& item,
    CaptureSmem& f,
    const float* input,
    int length,
    int* out,
    int topK,
    int bias) {
  constexpr int kItems = 8;
  constexpr int kLaneSlots = kCapLaneSlots;
  constexpr int kOvSlots = kCapOvSlots;
  constexpr int kSelShift = kCapSelShift;
  constexpr int kSelBins = kCapSelBins;
  const int tid = item.get_local_linear_id();
  const auto grp = item.get_group();
  const auto sg = item.get_sub_group();
  int* hist = f.idx;  // plan histogram laid over the (not yet live) capture

  // --- phase 0: predict the cut from one line in every kCapSampleStride ---
  const int numLines = length / kCapLine;
  const int sampLines = (numLines + kCapSampleStride - 1) / kCapSampleStride;
  const int nsamp = sampLines * kCapLine;
  constexpr int kSampItems = 8;
  constexpr int kChunk = kThreads * kItems;
  const int full = (length / kChunk) * kChunk;
  auto sampLoad = [&](float (&v)[kSampItems], int i) {
#pragma unroll
    for (int j = 0; j < kSampItems; ++j) {
      const int s = i + j * kThreads;
      const int col =
          (s / kCapLine) * kCapSampleStride * kCapLine + (s % kCapLine);
      v[j] = s < nsamp ? input[col] : 0.0f;
    }
  };
  auto sampBin = [&](const float (&v)[kSampItems], int i) {
#pragma unroll
    for (int j = 0; j < kSampItems; ++j) {
      if (i + j * kThreads >= nsamp) continue;
      // extractFastBinIdx decreases with the value: fill back to front so
      // capScanDown walks from the largest values down.
      LocalAtomicInt(
          hist[kCapPlanBins - 1 - extractFastBinIdx<kCapPlanBins>(v[j])])
          .fetch_add(1);
    }
  };
  // The sample is in flight before the planner's clear and barrier.
  float sv[kSampItems];
  sampLoad(sv, tid);
  for (int b = tid; b < kCapPlanBins; b += kThreads)
    hist[b] = 0;
  if (tid == 0) {
    f.vars[0] = 0;
    f.vars[1] = -1;
    f.vars[2] = 0;
    f.vars[3] = 0;
  }
  sycl::group_barrier(grp);
  sampBin(sv, tid);
  for (int i = tid + kThreads * kSampItems; i < nsamp;
       i += kThreads * kSampItems) {
    float v[kSampItems];
    sampLoad(v, i);
    sampBin(v, i);
  }
  sycl::group_barrier(grp);

  int rank = int(
      (int64_t(topK) * nsamp * kCapRankNum) / (int64_t(length) * kCapRankDen));
  rank = sycl::clamp(rank, 1, nsamp);
  capScanDown<kCapPlanBins>(item, sg, hist, rank, f.sgTot, f.vars, f.vars + 1);
  // capScanDown reads every bin before its first barrier, so f.sel, which
  // overlaps hist, is free to clear under the same barrier as the cut.
  for (int b = tid; b < kSelBins; b += kThreads)
    f.sel[b] = 0;
  sycl::group_barrier(grp);

  const int cutRev = f.vars[0];
  const int cutCnt = f.vars[1];
  const int cutBin = kCapPlanBins - 1 - cutRev;
  constexpr int kSubBits = 16 - constexprLog2(kCapPlanBins);
  const int cutKey = (cutBin + 1) << kSubBits;
  const int planCnt = cutCnt;
  // Tightly clustered rows (projected capture past the slots) and a cut on
  // the -0/+0 boundary go straight to the exact path.
  const bool planOk = cutRev > 0 && cutCnt > 0 && cutKey != 0x8000 &&
                      int64_t(planCnt) * length <= int64_t(kCapSlots) * nsamp;
  bool ok = planOk;

  if (planOk) {
    // --- phase 1: the only full pass over the row ---
    const float cut = fastBinLowerFloat<1 << 16>(cutKey);
    const uint32_t cutKeyHi = uint32_t(cutKey);
    auto packed = [&](float v, int col) {
      const uint32_t key = convert_to_uint16(static_cast<sycl::half>(v));
      const int off =
          sycl::min(int(cutKeyHi - 1 - key), (kSelBins << kSelShift) - 1);
      LocalAtomicInt(f.sel[off >> kSelShift]).fetch_add(1);
      return col | (off << kCapColBits);
    };
    int myN = 0;
    static_assert(
        kThreads * kLaneSlots + kOvSlots == kCapSlots &&
            kOvSlots % kThreads == 0,
        "lane runs and overflow tile the capture");
    auto put = [&](int s, int p) {
      if (s < kLaneSlots) {
        f.idx[tid * kLaneSlots + s] = p;
      } else {
        const int o = LocalAtomicInt(f.vars[3]).fetch_add(1);
        if (o < kOvSlots) f.idx[kThreads * kLaneSlots + o] = p;
      }
    };
    // The next chunk is issued before the current one is scattered into SLM.
    auto load = [&](float (&v)[kItems], int c) {
#pragma unroll
      for (int i = 0; i < kItems; ++i)
        v[i] = input[c + i * kThreads];
    };
    auto scatter = [&](const float (&v)[kItems], int c) {
      uint32_t want = 0;
#pragma unroll
      for (int i = 0; i < kItems; ++i)
        if (v[i] >= cut) want |= 1u << i;
      uint32_t w = want;
      for (int j = 0; w != 0; ++j, w &= w - 1) {
        const int b = int(sycl::ctz(w));
        float x = v[0];
#pragma unroll
        for (int i = 1; i < kItems; ++i)
          x = b == i ? v[i] : x;
        put(myN + j, packed(x, c + b * kThreads));
      }
      myN += int(sycl::popcount(want));
    };
    float v[kItems];
    if (full > 0) load(v, tid);
    for (int c = tid; c < full; c += kChunk) {
      float nv[kItems];
      if (c + kChunk < full) load(nv, c + kChunk);
      scatter(v, c);
#pragma unroll
      for (int i = 0; i < kItems; ++i)
        v[i] = nv[i];
    }
    for (int col = full + tid; col < length; col += kThreads) {
      const float x = input[col];
      if (x >= cut) put(myN++, packed(x, col));
    }
    const int sgN = sycl::reduce_over_group(sg, myN, sycl::plus<int>());
    if (sg.get_local_linear_id() == 0) LocalAtomicInt(f.vars[2]).fetch_add(sgN);
    sycl::group_barrier(grp);

    // --- phase 2: exact selection over the capture ---
    const int cnt = f.vars[2];
    const int ov = f.vars[3];
    ok = cnt >= topK && ov <= kOvSlots;
    if (ok) {
      constexpr int kPerThr = kLaneSlots + kOvSlots / kThreads;
      const int sgMax = sycl::reduce_over_group(sg, myN, sycl::maximum<int>());
      auto live = [&](int r) {
        return r < kLaneSlots ? r < sgMax : (r - kLaneSlots) * kThreads < ov;
      };
      int pk[kPerThr];
#pragma unroll
      for (int r = 0; r < kPerThr; ++r) {
        pk[r] = -1;
        if (live(r)) {
          if (r < kLaneSlots) {
            if (r < myN) pk[r] = f.idx[tid * kLaneSlots + r];
          } else {
            const int o = (r - kLaneSlots) * kThreads + tid;
            if (o < ov) pk[r] = f.idx[kThreads * kLaneSlots + o];
          }
        }
      }
      ok = capSelect<kCapSelShift>(
          item, pk, live, cnt, f.sel, f.ties, input, out, topK, bias);
    }
  }
  return ok;
}

// ===========================================================================
// Long rows (up to 64K columns), ported from top_k_per_row's segmented path
// (LongPlanKernel / LongCaptureKernel / LongSelectKernel). One work-group
// streaming a whole 256 KB row reads slower than neighbouring groups each
// reading a short stretch, so:
//   K0 (longPlan)    one group a row: sample 256 contiguous floats in every
//                    256 x 32, cut at the rank projecting to
//                    kLongRankNum / kCapRankDen (2.25) x topK, refined
//                    to a single fp16 key;
//   K1 (longCapture) one group per kLongSeg-column segment: one streaming pass,
//                    captures packed (column | key offset << 16) appended to
//                    the row's global buffer with one device atomic a group;
//   K2 (longSelect)  one group a row: single-key selection histogram over the
//                    row's <= 1792 captures, then capSelect<0>;
//   rows any step gives up on go to a fail list for the exact DSA path.
// The full row is read 1 + 1/32 times instead of twice.
// ===========================================================================
// Columns per K1 work-group: 2048 measured best on Xe (prefill 64K rows: K1
// 479 -> 433 us vs the original 8192; 1024: 525, 4096: 445).
static constexpr int kLongSeg = 2048;
static constexpr int kLongSampItems = 32;
static constexpr int kLongSampBlock = 256;
static constexpr int kLongSampStride = 32;
// A row fails (exact redo on one 1024-item group, ~20 us of exposed latency
// per prefill 64K op) when the capture misses topK (cut too high) or
// overflows kLongSlots (cut too low). The original 2.0x margin with 1792
// slots failed 4 of 12288 uniform 56K rows, in both directions; 2.25x with
// 2560 slots: 0 of 12288, K2 +2 us. (Sampling 1/16 instead of 1/32 also
// reaches 0 but K0 costs +20 us.)
static constexpr int kLongRankNum = 72;  // / kCapRankDen: 2.25 x topK
static constexpr int kLongSlots = 2560;  // captures per row
static constexpr int kLongSelBins = 1 << kCapKeyBits;

// Per-row state, B entries each, plus the capture buffer (B x kLongSlots).
struct LongWs {
  int* cutKey;     // fp16 key the row captures below; -1: no capture
  int* count;      // captures appended to the row's buffer so far
  int* fail;       // set when the row must be redone exactly
  int* cap;        // kLongSlots packed captures per row
  int* failList;   // rows to redo, appended by K2
  int* failCount;  // length of failList (reset by K0 row 0)
};

using GlobalAtomicInt = sycl::atomic_ref<
    int,
    sycl::memory_order::relaxed,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;

struct LongPlanSmem {
  int hist[kCapPlanBins];
  int sgTot[kThreads / kSG];
  int vars[2];
};

// K0 for one row of `length` (> topK) floats.
inline void longPlan(
    const sycl::nd_item<1>& item,
    LongPlanSmem& s,
    const float* input,
    int length,
    int topK,
    int row,
    const LongWs& ws) {
  const int tid = item.get_local_linear_id();
  const auto grp = item.get_group();
  const int nsamp =
      length / (kLongSampBlock * kLongSampStride) * kLongSampBlock +
      sycl::min(length % (kLongSampBlock * kLongSampStride), kLongSampBlock);
  for (int b = tid; b < kCapPlanBins; b += kThreads)
    s.hist[b] = 0;
  if (tid == 0) {
    s.vars[0] = 0;
    s.vars[1] = -1;
  }
  sycl::group_barrier(grp);
  auto sampCol = [](int q) {
    return (q / kLongSampBlock) * kLongSampBlock * kLongSampStride +
           (q % kLongSampBlock);
  };
  constexpr int kBatch = kLongSampItems;
  for (int i = tid; i < nsamp; i += kThreads * kBatch) {
    float v[kBatch];
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      const int q = i + j * kThreads;
      const int col = sampCol(q);
      v[j] = q < nsamp && col < length ? input[col] : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      const int q = i + j * kThreads;
      if (q >= nsamp || sampCol(q) >= length) continue;
      LocalAtomicInt(
          s.hist[kCapPlanBins - 1 - extractFastBinIdx<kCapPlanBins>(v[j])])
          .fetch_add(1);
    }
  }
  sycl::group_barrier(grp);
  int rank = int(
      (int64_t(topK) * nsamp * kLongRankNum) / (int64_t(length) * kCapRankDen));
  rank = sycl::clamp(rank, 1, nsamp);
  capScanDown<kCapPlanBins>(
      item, item.get_sub_group(), s.hist, rank, s.sgTot, s.vars, s.vars + 1);
  sycl::group_barrier(grp);
  const int cutRev = s.vars[0];
  const int cutCnt = s.vars[1];
  if (cutRev <= 0 || cutCnt <= 0) {
    if (tid == 0) {
      ws.cutKey[row] = -1;
      ws.count[row] = 0;
      ws.fail[row] = 1;
    }
    return;
  }
  // Refine the 32-key plan bin to one fp16 key over the same samples.
  constexpr int kSubBits = 16 - constexprLog2(kCapPlanBins);
  const int coarse = kCapPlanBins - 1 - cutRev;
  const int above = cutCnt - s.hist[cutRev];
  sycl::group_barrier(grp);
  if (tid < (1 << kSubBits)) s.hist[tid] = 0;
  sycl::group_barrier(grp);
  for (int q = tid; q < nsamp; q += kThreads) {
    const int col = sampCol(q);
    if (col >= length) continue;
    const uint32_t key = extractFastBinIdx<1 << 16>(input[col]);
    if (int(key >> kSubBits) == coarse)
      LocalAtomicInt(s.hist[key & ((1 << kSubBits) - 1)]).fetch_add(1);
  }
  sycl::group_barrier(grp);
  if (tid == 0) {
    int c = above, j = 0;
    // Walk every key of the coarse bin, the last included: a rank reached
    // only on key 31 (e.g. an all-0.25 row) must count it, or the capacity
    // check below passes an oversized capture that K1 then overflows.
    for (; j < (1 << kSubBits); ++j) {
      c += s.hist[j];
      if (c >= rank) break;
    }
    j = sycl::min(j, (1 << kSubBits) - 1);  // fell through: whole coarse bin
    // Captured keys are those below cutKey; 0x8000 would split -0 from +0.
    const int cutKey = (coarse << kSubBits) + j + 1;
    const bool ok =
        cutKey != 0x8000 && int64_t(c) * length <= int64_t(kLongSlots) * nsamp;
    ws.cutKey[row] = ok ? cutKey : -1;
    ws.count[row] = 0;
    ws.fail[row] = ok ? 0 : 1;
  }
}

struct LongCaptureSmem {
  int idx[kCapSlots];
  int vars[2];  // overflow cursor, base in the row's buffer
};

// K1 for segment [segStart, segStart + segLen) of one row whose cut is cutKey.
inline void longCapture(
    const sycl::nd_item<1>& item,
    LongCaptureSmem& s,
    const float* input,
    int segStart,
    int segLen,
    int cutKey,
    int row,
    const LongWs& ws) {
  constexpr int kItems = 8;
  const int tid = item.get_local_linear_id();
  const auto grp = item.get_group();
  if (tid == 0) s.vars[0] = 0;
  sycl::group_barrier(grp);

  const float cut = fastBinLowerFloat<1 << 16>(cutKey);
  const uint32_t cutKeyHi = uint32_t(cutKey);
  auto packed = [&](float v, int col) {
    const uint32_t key = convert_to_uint16(static_cast<sycl::half>(v));
    const int off = sycl::min(int(cutKeyHi - 1 - key), (1 << kCapKeyBits) - 1);
    return col | (off << kCapColBits);
  };
  int myN = 0;
  auto put = [&](int q, int p) {
    if (q < kCapLaneSlots) {
      s.idx[tid * kCapLaneSlots + q] = p;
    } else {
      const int o = LocalAtomicInt(s.vars[0]).fetch_add(1);
      if (o < kCapOvSlots) s.idx[kThreads * kCapLaneSlots + o] = p;
    }
  };
  auto load = [&](float (&v)[kItems], int c) {
#pragma unroll
    for (int i = 0; i < kItems; ++i)
      v[i] = input[segStart + c + i * kThreads];
  };
  auto scatter = [&](const float (&v)[kItems], int c) {
    uint32_t want = 0;
#pragma unroll
    for (int i = 0; i < kItems; ++i)
      if (v[i] >= cut) want |= 1u << i;
    uint32_t w = want;
    for (int j = 0; w != 0; ++j, w &= w - 1) {
      const int b = int(sycl::ctz(w));
      float x = v[0];
#pragma unroll
      for (int i = 1; i < kItems; ++i)
        x = b == i ? v[i] : x;
      put(myN + j, packed(x, segStart + c + b * kThreads));
    }
    myN += int(sycl::popcount(want));
  };
  constexpr int kChunk = kThreads * kItems;
  const int full = (segLen / kChunk) * kChunk;
  float v[kItems];
  if (full > 0) load(v, tid);
  for (int c = tid; c < full; c += kChunk) {
    float nv[kItems];
    if (c + kChunk < full) load(nv, c + kChunk);
    scatter(v, c);
#pragma unroll
    for (int i = 0; i < kItems; ++i)
      v[i] = nv[i];
  }
  for (int c = full + tid; c < segLen; c += kThreads) {
    const float x = input[segStart + c];
    if (x >= cut) put(myN++, packed(x, segStart + c));
  }

  // Append this segment's captures to the row's buffer, one device atomic for
  // the whole work-group.
  const int runs = sycl::min(myN, kCapLaneSlots);
  const int pre = sycl::exclusive_scan_over_group(grp, runs, sycl::plus<int>());
  const int totalRuns = sycl::reduce_over_group(grp, runs, sycl::plus<int>());
  // The group scan / reduce do not order the relaxed SLM atomics on the
  // overflow cursor: a barrier makes every increment visible before it is
  // read (a stale value could under-reserve or miss an overflow).
  sycl::group_barrier(grp);
  const int ovRaw = s.vars[0];
  const int ov = sycl::min(ovRaw, kCapOvSlots);
  if (tid == 0) {
    s.vars[1] = GlobalAtomicInt(ws.count[row]).fetch_add(totalRuns + ov);
    // Any segment of the row may overflow: atomic like the count.
    if (ovRaw > kCapOvSlots) GlobalAtomicInt(ws.fail[row]).store(1);
  }
  sycl::group_barrier(grp);
  const int base = s.vars[1];
  int* dst = ws.cap + int64_t(row) * kLongSlots;
  for (int j = 0; j < runs; ++j) {
    const int at = base + pre + j;
    if (at < kLongSlots) dst[at] = s.idx[tid * kCapLaneSlots + j];
  }
  for (int j = tid; j < ov; j += kThreads) {
    const int at = base + totalRuns + j;
    if (at < kLongSlots) dst[at] = s.idx[kThreads * kCapLaneSlots + j];
  }
}

struct LongSelectSmem {
  int sel[kLongSelBins];
  CapTieSmem ties;
};

// K2 for one row of `length` (> topK). Returns whether the row is done, the
// same on every thread; on false the caller lists the row for the redo.
inline bool longSelect(
    const sycl::nd_item<1>& item,
    LongSelectSmem& s,
    const float* input,
    int* out,
    int topK,
    int bias,
    int row,
    const LongWs& ws) {
  const int tid = item.get_local_linear_id();
  const auto grp = item.get_group();
  const int cnt = ws.count[row];
  if (ws.fail[row] != 0 || cnt < topK || cnt > kLongSlots) return false;
  for (int b = tid; b < kLongSelBins; b += kThreads)
    s.sel[b] = 0;
  constexpr int kPerThr = (kLongSlots + kThreads - 1) / kThreads;
  const int rounds = (cnt + kThreads - 1) / kThreads;
  const int* src = ws.cap + int64_t(row) * kLongSlots;
  int pk[kPerThr];
#pragma unroll
  for (int r = 0; r < kPerThr; ++r) {
    const int i = r * kThreads + tid;
    pk[r] = r < rounds && i < cnt ? src[i] : -1;
  }
  sycl::group_barrier(grp);
#pragma unroll
  for (int r = 0; r < kPerThr; ++r) {
    if (r < rounds && pk[r] >= 0)
      LocalAtomicInt(s.sel[pk[r] >> kCapColBits]).fetch_add(1);
  }
  sycl::group_barrier(grp);
  return capSelect<0>(
      item,
      pk,
      [&](int r) { return r < rounds; },
      cnt,
      s.sel,
      s.ties,
      input,
      out,
      topK,
      bias);
}

}  // namespace cap
}  // namespace dsa_topk
}  // namespace vllm
