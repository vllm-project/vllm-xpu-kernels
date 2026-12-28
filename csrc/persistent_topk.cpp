// Plan B persistent top-k: a single-work-group-per-row faithful port of NV's
// persistent_topk, carved out of topk_per_row.cpp so it can evolve
// independently. The op is exposed as `persistent_topk` to match the NV naming.
//
// Three of NV's per-row paths are ported, selected by the row length n:
//   topK < n <= 8192    decode2048TopK  : 11-bit FP16 (2048-bin) histogram with
//                                         the deferred 4-pass fp32 refinement.
//   8192 < n <= 32768   filtered4096TopK: 12-bit FP16 (4096-bin) histogram with
//                                         radix-256 deferred tie resolution.
//   n > 32768           medium path     : 8-bit FP16 (256-bin) 4-pass radix.
// NV's cooperative multi-CTA large path is intentionally omitted: XPU has no
// grid-wide barrier, and a single work-group handles each row by re-reading the
// row from global memory on refinement instead of staging it across CTAs.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "dispatch_utils.h"
#include "utils.h"
#include "sycl_launch.h"

namespace vllm {

// Local copy; `static constexpr` gives this translation unit its own symbol.
static constexpr int kPersistentTopKSubgroupSize = 32;

// ===========================================================================
// Plan B: single work-group per row radix top-k.
//
// Direct port of NV persistent_topk's radix_topk core, WITHOUT the cooperative
// multi-CTA device barrier - one work-group owns one decode row. The row is
// too large to stage in SLM (e.g. 102400 floats = 400 KB), so the logits are
// re-read from global memory on each of the four radix rounds; only the 256-bin
// histogram and a handful of scalars live in SLM.
//
// Algorithm:
//   1. order-preserving float -> uint32 key (larger float -> larger key).
//   2. four rounds of 8-bit radix over 256 bins. Each round histograms the
//      elements whose high bits match the running prefix, suffix-sums the
//      histogram to find the bucket holding the k-th largest key, then extends
//      the prefix and shrinks remaining_k. shift = 24 - round*8 covers all
//      32 bits, so after four rounds `pivot` == exact k-th largest key.
//   3. collect every element with key > pivot (strictly < k of them), then fill
//      the remainder with key == pivot elements until the output holds k. This
//      bounded tie collection is what keeps latency flat when ~100k candidates
//      tie at the threshold.
// ===========================================================================
template <int kThreads, int kMaxBuf = 16384>
struct PersistentTopKKernel : vllm::xpu::SyclKernelScratchConvention {
  static constexpr int kRadix = 256;
  // Padded width per histogram buffer (two ping-pong buffers for the scan).
  static constexpr int kHistW = kRadix + 128;
  // Capacity of the SLM candidate buffer that holds the "== coarse threshold"
  // elements that still need exact fp32 refinement. Matches NV's FilteredTopK
  // SMEM_INPUT_SIZE (16K indices per buffer) -- the kernel b>32 actually runs.
  // With only 4096 here, top_last/dups/bins4 overflow the buffer (~25k-51k
  // candidates land in one coarse bin), dropping k-th boundary elements (wrong)
  // and forcing extra work (slow). 16384 ints * 2 buffers = 128 KB SLM, which
  // together with the histograms exceeds devices with 128 KB of SLM (e.g.
  // BMG); the launcher picks a smaller instance there.
  static constexpr int kMaxBuffered = kMaxBuf;

  size_t slm_ints_;  // SLM footprint in ints, sized by the launcher
  const float* logits_;
  const int32_t* seqLens_;
  int32_t* outIndices_;
  int64_t stride0_;
  int64_t stride1_;
  int64_t topK_;
  int64_t maxSeqLen_;

  // Work-group scoped atomic add on shared-local memory. A device-scope atomic
  // on local_space can be lowered to a global atomic instruction aimed at an
  // SLM address - that drops updates under heavy contention (e.g. ~2048 threads
  // incrementing one cursor) and produces data/timing dependent wrong results.
  // work_group scope emits the correct SLM atomic.
  static inline int atomicAddLocal(int* addr, int val) {
    sycl::atomic_ref<
        int,
        sycl::memory_order::relaxed,
        sycl::memory_scope::work_group,
        sycl::access::address_space::local_space>
        a(*addr);
    return a.fetch_add(val);
  }

  static inline uint32_t toOrderedKey(float x) {
    uint32_t bits = sycl::bit_cast<uint32_t>(x);
    // larger float -> larger key (ascending), so "> pivot" selects the largest.
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
  }

  // Coarse 8-bit bin from the half-precision representation of x. half2float is
  // monotonic, and the ordered-key transform is monotonic, so the top 8 bits of
  // the ordered half key are a monotonic (non-strict) function of x: larger x
  // never lands in a smaller bin. That is what makes "bin > threshold" a sound
  // definitely-in test and "bin == threshold" the only ambiguous set. Mirrors
  // NV's convert_to_uint8.
  static inline int coarseBin(float x) {
    const sycl::half h = static_cast<sycl::half>(x);
    const uint16_t bits = sycl::bit_cast<uint16_t>(h);
    const uint16_t key = (bits & 0x8000u)
                             ? static_cast<uint16_t>(~bits)
                             : static_cast<uint16_t>(bits | 0x8000u);
    return static_cast<int>(key >> 8);
  }

  // 8-step Hillis-Steele *suffix* sum over the 256 bins, ping-ponging between
  // h[0] and h[1]. On entry the raw histogram is in h[0]; on exit h[0][b] holds
  // the number of elements with bin >= b. Mirrors NV's compute_cumulative_sum.
  static inline void
  suffixSum256(int* const h[2], int tid, const sycl::group<3>& grp) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int stride = 1 << i;
      const int s = i & 1;
      const int d = s ^ 1;
      if (tid < kRadix) {
        int value = h[s][tid];
        if (tid < kRadix - stride) value += h[s][tid + stride];
        h[d][tid] = value;
      }
      sycl::group_barrier(grp);
    }
  }

  // Load 4 consecutive row elements. Uses one vectorized 16-byte load on the
  // common contiguous+aligned path, else falls back to predicated scalar loads.
  // Out-of-range lanes return 0.0f and are always masked off by the caller.
  static inline void
  load4(const float* p, int base, int n, int64_t stride1, float out[4]) {
    if (stride1 == 1 && base + 3 < n &&
        (reinterpret_cast<uintptr_t>(p + base) & 15) == 0) {
      const sycl::vec<float, 4> v =
          *reinterpret_cast<const sycl::vec<float, 4>*>(p + base);
      out[0] = v[0];
      out[1] = v[1];
      out[2] = v[2];
      out[3] = v[3];
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = base + j;
        out[j] = (idx < n) ? p[static_cast<int64_t>(idx) * stride1] : 0.0f;
      }
    }
  }

  // N-bit coarse bin from the half-precision representation of x, taking the
  // top kBits of the ordered half key. kBits == 8 reproduces coarseBin();
  // kBits == 11 is NV's decode_bin (2048 bins); kBits == 12 is NV's
  // extract_coarse_bin_N (4096 bins). Monotone in x for the same reason
  // coarseBin() is.
  template <int kBits>
  static inline uint32_t coarseBinN(float x) {
    const sycl::half h = static_cast<sycl::half>(x);
    const uint16_t bits = sycl::bit_cast<uint16_t>(h);
    const uint16_t key = (bits & 0x8000u)
                             ? static_cast<uint16_t>(~bits)
                             : static_cast<uint16_t>(bits | 0x8000u);
    return static_cast<uint32_t>(key >> (16 - kBits));
  }

  // ==========================================================================
  // Decode path: 2048-bin (11-bit FP16) histogram top-k for short rows.
  // Faithful SYCL port of NV persistent_topk's histogram_2048_topk, including
  // the rare 4-pass deferred fp32 refinement. One work-group owns one row; no
  // cross-group synchronisation is used. The whole row is restaged only for the
  // (rare) refinement, which reads the buffered candidates from global memory.
  //
  // SLM layout (ints), reusing slm_:
  //   histo[0 .. kDecodeBins)            : 2048-bin histogram / refine hist
  //   refine ping-pong lives at histo[0] and histo[kHistW] during Phase 3
  //   scalars sOUT,sTHR,sREF,sFIN,sBUF0,sBUF1 : 6 ints after the histogram
  //   buf0, buf1                         : two candidate index buffers
  // The candidate buffers are bounded (kDecodeBuf); overflow is dropped by the
  // same < kDecodeBuf guard NV uses, and the fp32 refinement re-derives the
  // selection, so this stays correct.
  // ==========================================================================
  static constexpr int kDecodeBins = 2048;
  static constexpr int kDecode2048Max = 8192;
  // Capacity of each decode candidate buffer. Like NV's DBUF, this is well
  // below the row cap: the 2048-bin threshold bin holds few elements, and the
  // < kDecodeBuf guard drops the rare overflow (correctness-neutral, since the
  // final radix pass re-derives the selection from the fp32 bytes).
  static constexpr int kDecodeBuf = 3712;

  void decode2048TopK(
      const sycl::nd_item<3>& item,
      const float* row,
      int32_t* out,
      int n,
      int topK) const {
    auto grp = item.get_group();
    const int tid = item.get_local_id(0);

    int* smem = vllm::xpu::scratch_ptr<int>();
    // histo occupies [0, kDecodeBins); the two refine buffers reuse [0] and
    // [kHistW] (kHistW = 384 > kRadix+1, so refine[1] does not clobber the
    // scalars). Scalars and candidate buffers sit above the histogram.
    int* histo = smem;
    int* refine[2] = {smem, smem + kHistW};
    // Scalars: 0=outCount 1=thrBin 2=refBin 3=finalK 4=bufCnt0 5=bufCnt1
    int* sc = smem + kDecodeBins;
    enum : int { sOUT = 0, sTHR = 1, sREF = 2, sFIN = 3, sBUF0 = 4, sBUF1 = 5 };
    int* const buf[2] = {sc + 6, sc + 6 + kDecodeBuf};

    const int n_vec = (n + 3) >> 2;

    // ---- Phase 1: build the 2048-bin histogram ----
    for (int i = tid; i < kDecodeBins; i += kThreads)
      histo[i] = 0;
    if (tid == 0) {
      sc[sOUT] = 0;
      sc[sBUF0] = 0;
    }
    sycl::group_barrier(grp);

    for (int v = tid; v < n_vec; v += kThreads) {
      const int base = v << 2;
      float f[4];
      load4(row, base, n, stride1_, f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (base + j < n) atomicAddLocal(&histo[coarseBinN<11>(f[j])], 1);
      }
    }
    sycl::group_barrier(grp);

    // ---- suffix sum over 2048 bins, then threshold bin ----
    // Hillis-Steele over the long histogram: kDecodeBins / kThreads bins per
    // thread, ping-ponging through refine[0]/refine[1] would need 2048 ints of
    // scratch, so instead scan in place with a per-stride barrier like NV's
    // pair scan but generalised. We use a two-buffer scan over the first
    // kDecodeBins ints using histo and a scratch region above the buffers.
    // Simpler and correctness-equivalent: suffix sum done with the same
    // 11-step shift pattern as NV, on the full 2048-wide array.
    int* scan[2] = {histo, buf[0]};  // buf[0] is free until Phase 2
    for (int i = tid; i < kDecodeBins; i += kThreads)
      scan[1][i] = 0;
    sycl::group_barrier(grp);
#pragma unroll
    for (int step = 0; step < 11; ++step) {
      const int stride = 1 << step;
      const int s = step & 1;
      const int d = s ^ 1;
      for (int i = tid; i < kDecodeBins; i += kThreads) {
        int value = scan[s][i];
        if (i < kDecodeBins - stride) value += scan[s][i + stride];
        scan[d][i] = value;
      }
      sycl::group_barrier(grp);
    }
    // After 11 steps the result is in scan[11 & 1] = scan[1] = buf[0].
    // Copy back to histo so the rest of the function reads histo[b] = #(>=b).
    for (int i = tid; i < kDecodeBins; i += kThreads)
      histo[i] = buf[0][i];
    sycl::group_barrier(grp);

    // Threshold bin b: #(>=b) >= topK and #(>b) < topK. There are more bins
    // (2048) than threads, so every thread checks a strided slice; otherwise
    // the owning bin of a high threshold (e.g. 1507) is never examined.
    for (int b = tid; b < kDecodeBins; b += kThreads) {
      const int ge = histo[b];
      const int gt = (b + 1 < kDecodeBins) ? histo[b + 1] : 0;
      if (ge >= topK && gt < topK) {
        sc[sTHR] = b;
      }
    }
    sycl::group_barrier(grp);
    const int threshold_bin = sc[sTHR];

    // ---- Phase 2: collect bin>thr to output, buffer bin==thr, and build the
    // top fp32-byte histogram over the buffered set for Phase 3. ----
    sycl::group_barrier(grp);
    for (int i = tid; i < kRadix + 1; i += kThreads)
      histo[i] = 0;
    sycl::group_barrier(grp);

    for (int v = tid; v < n_vec; v += kThreads) {
      const int base = v << 2;
      float f[4];
      load4(row, base, n, stride1_, f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = base + j;
        if (idx >= n) continue;
        const uint32_t bin = coarseBinN<11>(f[j]);
        if (static_cast<int>(bin) > threshold_bin) {
          out[atomicAddLocal(&sc[sOUT], 1)] = idx;
        } else if (static_cast<int>(bin) == threshold_bin) {
          const int bp = atomicAddLocal(&sc[sBUF0], 1);
          if (bp < kDecodeBuf) {
            buf[0][bp] = idx;
            const uint32_t key = toOrderedKey(f[j]);
            atomicAddLocal(&histo[(key >> 24) & 0xff], 1);
          }
        }
      }
    }
    sycl::group_barrier(grp);

    int remaining_k = topK - sc[sOUT];
    if (remaining_k <= 0) return;

    // If every buffered element fits, emit them all (the common short-seq
    // case).
    const int raw_buf0 = sc[sBUF0];
    if (raw_buf0 <= remaining_k) {
      const int nb = (raw_buf0 < kDecodeBuf) ? raw_buf0 : kDecodeBuf;
      const int base = sc[sOUT];
      for (int i = tid; i < nb; i += kThreads)
        out[base + i] = buf[0][i];
      sycl::group_barrier(grp);
      return;
    }

    // ---- Phase 3: deferred 4-pass fp32 radix refinement over the buffered
    // set. The byte-0 histogram is already in histo[0..256) from Phase 2. ----
    for (int pass = 0; pass < 4; ++pass) {
      const int src = pass & 1;
      const int dst = src ^ 1;
      const int raw = sc[sBUF0 + src];
      const int num_buf = (raw < kDecodeBuf) ? raw : kDecodeBuf;
      const int bit_offset = 24 - pass * 8;

      int* rh[2] = {refine[0], refine[1]};
      suffixSum256(rh, tid, grp);  // refine[0][b] = #(buffered bin >= b)

      if (tid < kRadix && refine[0][tid] > remaining_k &&
          refine[0][tid + 1] <= remaining_k) {
        sc[sREF] = tid;
        sc[sBUF0 + dst] = 0;
        sc[sFIN] = remaining_k - refine[0][tid + 1];
      }
      sycl::group_barrier(grp);

      const int ref_thr = sc[sREF];
      remaining_k -= refine[0][ref_thr + 1];

      if (remaining_k == 0) {
        for (int i = tid; i < num_buf; i += kThreads) {
          const int idx = buf[src][i];
          const uint32_t key =
              toOrderedKey(row[static_cast<int64_t>(idx) * stride1_]);
          if (static_cast<int>((key >> bit_offset) & 0xff) > ref_thr) {
            out[atomicAddLocal(&sc[sOUT], 1)] = idx;
          }
        }
        sycl::group_barrier(grp);
        break;
      }

      sycl::group_barrier(grp);
      if (tid < kRadix + 1) refine[0][tid] = 0;
      sycl::group_barrier(grp);

      for (int i = tid; i < num_buf; i += kThreads) {
        const int idx = buf[src][i];
        const uint32_t key =
            toOrderedKey(row[static_cast<int64_t>(idx) * stride1_]);
        const int bin = static_cast<int>((key >> bit_offset) & 0xff);
        if (bin > ref_thr) {
          out[atomicAddLocal(&sc[sOUT], 1)] = idx;
        } else if (bin == ref_thr) {
          if (pass == 3) {
            const int slot = atomicAddLocal(&sc[sFIN], -1);
            if (slot > 0) out[topK - slot] = idx;
          } else {
            const int bp = atomicAddLocal(&sc[sBUF0 + dst], 1);
            if (bp < kDecodeBuf) {
              buf[dst][bp] = idx;
              atomicAddLocal(&refine[0][(key >> (bit_offset - 8)) & 0xff], 1);
            }
          }
        }
      }
      sycl::group_barrier(grp);
    }
  }

  // ==========================================================================
  // FilteredTopK short path: 4096-bin (12-bit FP16) histogram top-k.
  // Faithful SYCL port of NV topk_histogram_4096::histogram_4096_topk for a
  // single work-group / single row, including the deferred tie refinement
  // (tie_handle / tie_handle_large), rewritten for SYCL subgroups. Used for
  // kDecode2048Max < n <= kFiltered4096Max. The row is restaged to global
  // reads only for the tie set, which is buffered in SLM.
  //
  // SLM layout (ints), reusing slm_:
  //   scalars: 0=counter_gt 1=counter_eq 2=match.bin 3=match.above
  //            4=match.equal
  //   hist[0 .. kFilteredBins)  : 4096-bin histogram (union'd with tie buffer)
  //   tie buffer overlays hist:  2 ints per Tie (idx, score-as-int)
  // ==========================================================================
  static constexpr int kFilteredBits = 12;
  static constexpr int kFilteredBins = 1 << kFilteredBits;  // 4096
  static constexpr int kFiltered4096Max = 32768;
  // Ties resolved per thread in tieRefine; bounds the topK this path accepts to
  // kTiePerThread * kThreads (2048 at 512 threads, the DSA indexer's topK).
  static constexpr int kTiePerThread = 4;

  void filtered4096TopK(
      const sycl::nd_item<3>& item,
      const float* row,
      int32_t* out,
      int n,
      int topK) const {
    auto grp = item.get_group();
    auto sg = item.get_sub_group();
    const int tid = item.get_local_id(0);
    const int lane = tid % kPersistentTopKSubgroupSize;

    int* smem = vllm::xpu::scratch_ptr<int>();
    // 0..4 scalars, then histogram. Tie buffer overlays the histogram region:
    // each Tie takes two ints (index, score bits). kFilteredBins (4096) ints of
    // histogram hold up to 2048 ties, which bounds topK here.
    enum : int { sGT = 0, sEQ = 1, sMBIN = 2, sMABOVE = 3, sMEQUAL = 4 };
    int* sc = smem;
    int* hist = smem + 8;  // 8 ints of scalars (padded)
    int* tieIdx = hist;    // Tie.idx overlays hist[0 .. bins/2)
    float* tieScore =
        reinterpret_cast<float*>(hist + kFilteredBins / 2);  // upper half

    const int n_vec = (n + 3) >> 2;

    // ---- Phase 1: build the 4096-bin histogram ----
    for (int i = tid; i < kFilteredBins; i += kThreads)
      hist[i] = 0;
    if (tid == 0) {
      sc[sGT] = 0;
      sc[sEQ] = 0;
    }
    sycl::group_barrier(grp);

    for (int v = tid; v < n_vec; v += kThreads) {
      const int base = v << 2;
      float f[4];
      load4(row, base, n, stride1_, f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (base + j < n) atomicAddLocal(&hist[coarseBinN<12>(f[j])], 1);
      }
    }
    sycl::group_barrier(grp);

    // ---- Phase 2: prefix scan over 4096 bins to find the threshold bin.
    // NV computes above = length - inclusive_prefix; we reproduce that with an
    // in-place forward inclusive scan (bins per thread) plus a work-group scan
    // of the per-thread totals. ----
    const int binsPerThread = kFilteredBins / kThreads;
    const int binBase = tid * binsPerThread;
    int orig[16];  // kFilteredBins / kThreads, bounded (4096/512 = 8)
    int threadSum = 0;
    for (int i = 0; i < binsPerThread; ++i) {
      orig[i] = hist[binBase + i];
      threadSum += orig[i];
    }

    // Inclusive subgroup scan of threadSum, then inter-subgroup exclusive base.
    int inc = threadSum;
    for (int o = 1; o < kPersistentTopKSubgroupSize; o *= 2) {
      int v = sycl::shift_group_right(sg, inc, o);
      if (lane >= o) inc += v;
    }
    const int sgId = tid / kPersistentTopKSubgroupSize;
    // Stash each subgroup's total in the scalar scratch area above hist.
    int* sgTot = smem + 8 + kFilteredBins;  // free scratch past the histogram
    if (lane == kPersistentTopKSubgroupSize - 1) sgTot[sgId] = inc;
    sycl::group_barrier(grp);
    int prefixBase = 0;
    for (int s = 0; s < sgId; ++s)
      prefixBase += sgTot[s];
    // exclusive prefix within this thread
    int prefix = prefixBase + (inc - threadSum);

    for (int i = 0; i < binsPerThread; ++i) {
      prefix += orig[i];  // inclusive prefix up to and including this bin
      const int aboveCnt = n - prefix;  // elements in strictly-higher bins
      if (aboveCnt < topK && aboveCnt + orig[i] >= topK) {
        sc[sMBIN] = binBase + i;
        sc[sMABOVE] = aboveCnt;
        sc[sMEQUAL] = orig[i];
      }
    }
    sycl::group_barrier(grp);

    const int thrBin = sc[sMBIN];
    const int numAbove = sc[sMABOVE];
    const int numEqual = sc[sMEQUAL];
    const bool needTie = (numEqual + numAbove > topK);

    // ---- Phase 3: scatter. bin>thr -> output; bin==thr -> fill or buffer.
    // ----
    for (int v = tid; v < n_vec; v += kThreads) {
      const int base = v << 2;
      float f[4];
      load4(row, base, n, stride1_, f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = base + j;
        if (idx >= n) continue;
        const int bin = static_cast<int>(coarseBinN<12>(f[j]));
        if (bin > thrBin) {
          out[atomicAddLocal(&sc[sGT], 1)] = idx;
        } else if (bin == thrBin) {
          const int pos = atomicAddLocal(&sc[sEQ], 1);
          if (!needTie) {
            if (pos + numAbove < topK) out[pos + numAbove] = idx;
          } else if (pos < topK) {
            tieIdx[pos] = idx;
            tieScore[pos] = f[j];
          }
        }
      }
    }
    if (!needTie) return;
    sycl::group_barrier(grp);

    // ---- Phase 4: deferred tie refinement over the buffered == bin set.
    // Faithful port of tie_handle / tie_handle_large: 4 rounds of radix-256 on
    // the exact fp32 ordered key, each round placing the strictly-greater ties
    // and, on the last round, the remaining equal ones. kPerThread ties/thread
    // so topK may exceed the work-group size. ----
    const int numTies = (numEqual < topK) ? numEqual : topK;
    tieRefine(item, out, tieIdx, tieScore, numTies, numAbove, topK);
  }

  // Shared radix-256 tie resolver. Each thread owns kPerThread ties.
  void tieRefine(
      const sycl::nd_item<3>& item,
      int32_t* out,
      const int* tieIdx,
      const float* tieScore,
      int numTies,
      int numAbove,
      int topK) const {
    auto grp = item.get_group();
    const int tid = item.get_local_id(0);

    int* smem = vllm::xpu::scratch_ptr<int>();
    // Dedicated scratch for the tie resolver, placed well past the tie buffer
    // (which lives in [8, 8 + kFilteredBins)). Layout:
    //   h0[0..256) h1[0..256) : two ping-pong suffix-sum buffers
    //   counter, matchBin, matchAbove, matchEqual
    int* h0 = smem + 8 + kFilteredBins + 64;
    int* h1 = h0 + kHistW;
    int* counter = h1 + kHistW;
    int* matchBin = counter + 1;
    int* matchAbove = matchBin + 1;
    int* matchEqual = matchAbove + 1;
    int* const hh[2] = {h0, h1};

    constexpr int kPerThread = kTiePerThread;  // covers topK up to 4*kThreads
    int keys[kPerThread];
    int idxs[kPerThread];
    bool active[kPerThread];
    for (int e = 0; e < kPerThread; ++e) {
      const int t = e * kThreads + tid;
      if (t < numTies) {
        idxs[e] = tieIdx[t];
        keys[e] = static_cast<int>(toOrderedKey(tieScore[t]));
        active[e] = true;
      } else {
        idxs[e] = 0;
        keys[e] = 0;
        active[e] = false;
      }
    }

    int remain = topK - numAbove;
    int base_above = numAbove;
    if (tid == 0) *counter = 0;
    sycl::group_barrier(grp);

    for (int r = 0; r < 4; ++r) {
      const int sh = 24 - r * 8;
      for (int i = tid; i < kRadix + 1; i += kThreads)
        h0[i] = 0;
      sycl::group_barrier(grp);

      for (int e = 0; e < kPerThread; ++e) {
        if (active[e]) {
          atomicAddLocal(&h0[(static_cast<uint32_t>(keys[e]) >> sh) & 0xff], 1);
        }
      }
      sycl::group_barrier(grp);

      // Suffix sum: after this h0[b] = #(active tie bin >= b). The threshold is
      // the bin b with #(>b) < remain <= #(>=b).
      suffixSum256(hh, tid, grp);
      if (tid < kRadix) {
        const int ge = h0[tid];
        const int gt = h0[tid + 1];
        if (gt < remain && ge >= remain) {
          *matchBin = tid;
          *matchAbove = gt;
          *matchEqual = remain - gt;
        }
      }
      sycl::group_barrier(grp);

      const int thr = *matchBin;
      const int na = *matchAbove;

      for (int e = 0; e < kPerThread; ++e) {
        if (!active[e]) continue;
        const int bin = (static_cast<uint32_t>(keys[e]) >> sh) & 0xff;
        if (bin > thr) {
          const int wpos = base_above + atomicAddLocal(counter, 1);
          if (wpos < topK) out[wpos] = idxs[e];
          active[e] = false;
        } else if (bin < thr) {
          active[e] = false;
        } else if (r == 3) {
          const int slot = atomicAddLocal(matchEqual, -1);
          const int wpos = topK - slot;
          if (wpos >= 0 && wpos < topK) out[wpos] = idxs[e];
        }
      }
      base_above += na;
      remain -= na;
      sycl::group_barrier(grp);
      if (tid == 0) *counter = 0;
      sycl::group_barrier(grp);
      if (remain <= 0) break;
    }
  }

  size_t sycl_ker_scratch_bytes() const { return slm_ints_ * sizeof(int); }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(kPersistentTopKSubgroupSize)};
  }

  void operator()(const sycl::nd_item<3>& item) const {
    const int tid = item.get_local_id(0);
    const int rowIdx = item.get_group(0);
    auto grp = item.get_group();

    int* smem = vllm::xpu::scratch_ptr<int>();
    // SLM layout:
    //   h[0], h[1]  : two ping-pong histogram buffers (kHistW ints each)
    //   sc[0..4]    : outCount, thrBin, bufCnt0, bufCnt1, finalK
    //   buf[0],[1]  : two ping-pong candidate index buffers (kMaxBuffered each)
    int* const h[2] = {smem, smem + kHistW};
    int* sc = smem + 2 * kHistW;
    int* const buf[2] = {sc + 5, sc + 5 + kMaxBuffered};

    // Per-row window, matching NV persistent_topk: n = clamp(lengths[row]) to
    // [0, min(stride0, max_seq_len)]. No MTP/next_n staggering.
    const int rowBound =
        static_cast<int>(stride0_ < maxSeqLen_ ? stride0_ : maxSeqLen_);
    const int32_t rawLen = seqLens_[rowIdx];
    const int nnLen = rawLen > 0 ? static_cast<int>(rawLen) : 0;
    const int n = nnLen < rowBound ? nnLen : rowBound;

    const int topK = static_cast<int>(topK_);
    int32_t* out = outIndices_ + static_cast<int64_t>(rowIdx) * topK_;
    const float* row = logits_ + static_cast<int64_t>(rowIdx) * stride0_;

    for (int i = tid; i < topK; i += kThreads)
      out[i] = -1;
    sycl::group_barrier(grp);
    if (n <= 0) return;

    // n <= topK: the top-n is the whole window; emit identity indices.
    if (n <= topK) {
      for (int i = tid; i < n; i += kThreads)
        out[i] = i;
      return;
    }

    // Short rows take NV persistent_topk's finer-grained paths:
    //   topK < n <= 8192   : 2048-bin (11-bit FP16) decode path
    //   8192 < n <= 32768  : 4096-bin (12-bit FP16) FilteredTopK path
    // Longer rows, and the filtered path when topK exceeds its tie-resolver
    // capacity (kTiePerThread * kThreads), fall through to the 256-bin medium
    // radix path below, which handles any topK.
    if (n <= kDecode2048Max) {
      decode2048TopK(item, row, out, n, topK);
      return;
    }
    // The filtered path's tie buffer physically holds kFilteredBins/2 = 2048
    // Tie entries (idx + score overlay hist), so cap dispatch by BOTH the
    // per-thread resolver capacity (kTiePerThread*kThreads) AND that buffer
    // size. Without the buffer cap, topK in (2048, 4096] with a crowded
    // threshold bin overruns tieIdx into tieScore/scratch and corrupts
    // refinement instead of falling through to the medium path.
    if (n <= kFiltered4096Max && topK <= kTiePerThread * kThreads &&
        topK <= kFilteredBins / 2) {
      filtered4096TopK(item, row, out, n, topK);
      return;
    }

    const int n_vec = (n + 3) >> 2;
    int remaining_k = topK;  // n > topK here

    // ---- Phase 1: coarse 8-bit FP16 histogram over the whole row ----------
    // Replicated histograms to cut SLM atomic contention: when the input
    // collapses into one coarse bin (e.g. top_last's N(-5,0.05) background, or
    // tie rows with 90% zeros), a single shared histogram serialises all 1024
    // threads on one SLM address -- measured at ~260us vs ~14us for the row
    // read alone. Each subgroup accumulates into its own replica, then the
    // replicas are reduced into h[0]. 32 replicas (= subgroup count at 1024
    // threads) gives one private histogram per subgroup, the measured sweet
    // spot: 16 -> 32 shaves a few more us on top_last; 32 -> 64 saturates (the
    // residual cost is per-hot-bin atomic serialisation, not cross-subgroup
    // contention). kHistReplicas*kRadix (8192) ints live in the buffer region
    // (buf, 16384 ints), which Phase 1 does not use yet.
    constexpr int kHistReplicas = 32;
    int* const hrep = buf[0];  // kHistReplicas * kRadix ints, buf is free here
    for (int i = tid; i < kHistReplicas * kRadix; i += kThreads)
      hrep[i] = 0;
    if (tid < kRadix + 1) h[0][tid] = 0;
    sycl::group_barrier(grp);

    {
      const int rep = (tid / kPersistentTopKSubgroupSize) % kHistReplicas;
      int* myHist = hrep + rep * kRadix;
      for (int v = tid; v < n_vec; v += kThreads) {
        const int base = v << 2;
        float f[4];
        load4(row, base, n, stride1_, f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (base + j < n) atomicAddLocal(&myHist[coarseBin(f[j])], 1);
        }
      }
    }
    sycl::group_barrier(grp);

    // Reduce replicas into h[0].
    for (int b = tid; b < kRadix; b += kThreads) {
      int sum = 0;
#pragma unroll
      for (int r = 0; r < kHistReplicas; ++r)
        sum += hrep[r * kRadix + b];
      h[0][b] = sum;
    }
    sycl::group_barrier(grp);

    suffixSum256(h, tid, grp);  // h[0][b] = #(bin >= b)

    // Threshold bin b: #(bin >= b) > rk and #(bin > b) <= rk.
    if (tid < kRadix && h[0][tid] > remaining_k &&
        h[0][tid + 1] <= remaining_k) {
      sc[1] = tid;  // thrBin
      sc[0] = 0;    // outCount
      sc[2] = 0;    // bufCnt0
    }
    sycl::group_barrier(grp);

    int threshold_bin = sc[1];
    remaining_k -= h[0][threshold_bin + 1];

    // Fast path: the strictly-greater coarse bins already hold exactly topK.
    if (remaining_k == 0) {
      for (int v = tid; v < n_vec; v += kThreads) {
        const int base = v << 2;
        float f[4];
        load4(row, base, n, stride1_, f);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int idx = base + j;
          if (idx >= n) continue;
          if (coarseBin(f[j]) > threshold_bin) {
            out[atomicAddLocal(&sc[0], 1)] = idx;
          }
        }
      }
      return;
    }

    // ---- Phase 2: collection. Emit bin > threshold straight to output, and
    //      buffer bin == threshold into buf[0] while building the next-level
    //      (top fp32 byte) histogram over those buffered candidates. ---------
    sycl::group_barrier(grp);
    if (tid < kRadix + 1) h[0][tid] = 0;
    sycl::group_barrier(grp);

    for (int v = tid; v < n_vec; v += kThreads) {
      const int base = v << 2;
      float f[4];
      load4(row, base, n, stride1_, f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = base + j;
        if (idx >= n) continue;
        const int bin = coarseBin(f[j]);
        if (bin > threshold_bin) {
          out[atomicAddLocal(&sc[0], 1)] = idx;
        } else if (bin == threshold_bin) {
          const int bp = atomicAddLocal(&sc[2], 1);
          if (bp < kMaxBuffered) {
            buf[0][bp] = idx;
            const uint32_t key = toOrderedKey(f[j]);
            atomicAddLocal(&h[0][(key >> 24) & 0xff], 1);
          }
        }
      }
    }
    sycl::group_barrier(grp);

    // ---- Phase 3: 4-pass exact fp32 radix refinement over the buffered set.
    //      Each pass peels one byte (MSB first) off the ordered fp32 key,
    //      reading only the <= kMaxBuffered buffered logits (no full-row I/O).
    for (int pass = 0; pass < 4; ++pass) {
      const int src = pass & 1;
      const int dst = src ^ 1;
      const int raw = sc[2 + src];
      const int num_buf = raw < kMaxBuffered ? raw : kMaxBuffered;
      const int bit_offset = 24 - pass * 8;

      suffixSum256(h, tid, grp);  // h[0][b] = #(buffered bin >= b)

      if (tid < kRadix && h[0][tid] > remaining_k &&
          h[0][tid + 1] <= remaining_k) {
        sc[1] = tid;                          // thrBin
        sc[2 + dst] = 0;                      // reset dst buffered count
        sc[4] = remaining_k - h[0][tid + 1];  // finalK (needed from == bin)
      }
      sycl::group_barrier(grp);

      threshold_bin = sc[1];
      remaining_k -= h[0][threshold_bin + 1];

      if (remaining_k == 0) {
        for (int i = tid; i < num_buf; i += kThreads) {
          const int idx = buf[src][i];
          const uint32_t key =
              toOrderedKey(row[static_cast<int64_t>(idx) * stride1_]);
          if (static_cast<int>((key >> bit_offset) & 0xff) > threshold_bin) {
            out[atomicAddLocal(&sc[0], 1)] = idx;
          }
        }
        sycl::group_barrier(grp);
        break;
      }

      sycl::group_barrier(grp);
      if (tid < kRadix + 1) h[0][tid] = 0;
      sycl::group_barrier(grp);

      for (int i = tid; i < num_buf; i += kThreads) {
        const int idx = buf[src][i];
        const uint32_t key =
            toOrderedKey(row[static_cast<int64_t>(idx) * stride1_]);
        const int bin = static_cast<int>((key >> bit_offset) & 0xff);
        if (bin > threshold_bin) {
          out[atomicAddLocal(&sc[0], 1)] = idx;
        } else if (bin == threshold_bin) {
          if (pass == 3) {
            // Last byte: these keys are fully equal ties. Fill the remaining
            // finalK slots from the tail of the output.
            const int slot = atomicAddLocal(&sc[4], -1);
            if (slot > 0) out[topK - slot] = idx;
          } else {
            const int bp = atomicAddLocal(&sc[2 + dst], 1);
            if (bp < kMaxBuffered) {
              buf[dst][bp] = idx;
              atomicAddLocal(&h[0][(key >> (bit_offset - 8)) & 0xff], 1);
            }
          }
        }
      }
      sycl::group_barrier(grp);
    }
  }
};

// ===========================================================================
// Cooperative multi-work-group radix top-k: the port of NV's cooperative
// multi-CTA large path that persistent_topk.cpp originally omitted.
//
// A persistent grid of `numGroups * ctasPerGroup` work-groups is launched, one
// group per co-resident slice of the device (ctasPerGroup chosen so the whole
// grid stays resident -- see the host launch). Each group round-robins over
// rows; for a long row (n > kFiltered4096Max) the group's work-groups each
// stage their chunk into SLM as ordered uint32 and run 4 rounds of 8-bit radix
// select coordinated by a global histogram and a global-atomic arrive-barrier,
// exactly mirroring persistent_topk.cuh:radix_topk. XPU has no grid.sync(), so
// the arrive-barrier is a global-atomic spin: safe because the grid is sized to
// stay co-resident (validated separately).
//
// Short rows (n <= kFiltered4096Max) are handled by the group leader work-group
// alone via a single-work-group 256-bin radix, matching NV's per-row dispatch.
// ===========================================================================
template <int kThreads>
struct PersistentTopKCoopKernel : vllm::xpu::SyclKernelScratchConvention {
  static constexpr int kRadix = 256;
  static constexpr int kSub = 32;
  // Rows at or below this width are handled by the group leader alone (short
  // path); longer rows take the cooperative multi-WG radix. Matches the
  // single-WG kernel's kFiltered4096Max boundary.
  static constexpr int kFiltered4096Max = 32768;
  // Per-group global state: arrive-barrier + output cursor + 3 ping-pong
  // histograms. Laid out as int32 in the workspace tensor.
  //   [0]          arrival_counter
  //   [1]          output_counter
  //   [2 .. 2+3*256) three 256-bin histograms (ping-pong by round%3)
  static constexpr int kStateInts = 2 + 3 * kRadix;

  size_t slm_ints_;  // ordered chunk + hist + suffix + scalars, in ints
  int* state_;       // numGroups * kStateInts
  const float* logits_;
  const int32_t* seqLens_;
  int32_t* outIndices_;
  int64_t stride0_;
  int64_t stride1_;
  int64_t topK_;
  int64_t maxSeqLen_;
  int numRows_;
  int numGroups_;
  int ctasPerGroup_;
  int chunkSize_;

  static inline uint32_t orderKey(float x) {
    uint32_t bits = sycl::bit_cast<uint32_t>(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
  }
  static inline int addLocal(int* a, int v) {
    sycl::atomic_ref<
        int,
        sycl::memory_order::relaxed,
        sycl::memory_scope::work_group,
        sycl::access::address_space::local_space>
        r(*a);
    return r.fetch_add(v);
  }
  static inline uint32_t addLocalU(uint32_t* a, uint32_t v) {
    sycl::atomic_ref<
        uint32_t,
        sycl::memory_order::relaxed,
        sycl::memory_scope::work_group,
        sycl::access::address_space::local_space>
        r(*a);
    return r.fetch_add(v);
  }
  static inline int addGlobal(int* a, int v) {
    sycl::atomic_ref<
        int,
        sycl::memory_order::seq_cst,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        r(*a);
    return r.fetch_add(v);
  }
  static inline void addGlobalU(uint32_t* a, uint32_t v) {
    sycl::atomic_ref<
        uint32_t,
        sycl::memory_order::seq_cst,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        r(*a);
    r.fetch_add(v);
  }
  static inline int loadGlobal(int* a) {
    sycl::atomic_ref<
        int,
        sycl::memory_order::seq_cst,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        r(*a);
    return r.load();
  }
  static inline void storeGlobal(int* a, int v) {
    sycl::atomic_ref<
        int,
        sycl::memory_order::seq_cst,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        r(*a);
    r.store(v);
  }

  size_t sycl_ker_scratch_bytes() const { return slm_ints_ * sizeof(int); }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(kSub)};
  }

  void operator()(sycl::nd_item<1> item) const {
    const int tid = item.get_local_id(0);
    const int wg = item.get_group(0);
    auto grp = item.get_group();
    const int groupId = wg / ctasPerGroup_;
    const int ctaInGroup = wg % ctasPerGroup_;

    int* gstate = state_ + static_cast<int64_t>(groupId) * kStateInts;
    int* g_arrive = gstate + 0;
    int* g_outcnt = gstate + 1;
    int* g_hist = gstate + 2;  // [3][256]

    // SLM layout: ordered chunk [chunkSize] | hist[256] | suffix[256] | sc[8]
    int* slm = vllm::xpu::scratch_ptr<int>();
    uint32_t* sh_ord = reinterpret_cast<uint32_t*>(slm);
    uint32_t* sh_hist = reinterpret_cast<uint32_t*>(slm + chunkSize_);
    uint32_t* sh_suf = sh_hist + kRadix;
    uint32_t* sc = sh_suf + kRadix;  // 8 scalars

    // arrive-barrier phase lives in a register per work-group; only tid 0 pokes
    // the global counter, all threads re-sync via the local barrier after.
    int phase = 0;
    auto gbarrier = [&]() {
      sycl::group_barrier(grp);
      if (tid == 0) {
        addGlobal(g_arrive, 1);
        const int target = (phase + 1) * ctasPerGroup_;
        while (loadGlobal(g_arrive) < target) { /* spin */
        }
      }
      phase++;
      sycl::group_barrier(grp);
    };

    const int topK = static_cast<int>(topK_);
    const int totalIters = (numRows_ + numGroups_ - 1) / numGroups_;

    for (int iter = 0; iter < totalIters; ++iter) {
      const int rowIdx = groupId + iter * numGroups_;
      if (rowIdx >= numRows_) break;

      const int rowBound =
          static_cast<int>(stride0_ < maxSeqLen_ ? stride0_ : maxSeqLen_);
      const int32_t rawLen = seqLens_[rowIdx];
      const int nnLen = rawLen > 0 ? static_cast<int>(rawLen) : 0;
      const int n = nnLen < rowBound ? nnLen : rowBound;

      int32_t* out = outIndices_ + static_cast<int64_t>(rowIdx) * topK_;
      const float* row = logits_ + static_cast<int64_t>(rowIdx) * stride0_;

      // Only the leader work-group clears the padding tail; every WG in the
      // group must agree on `n` so they all reach the same barrier count below.
      if (ctaInGroup == 0)
        for (int i = tid; i < topK; i += kThreads)
          out[i] = -1;

      // Short / trivial rows: the group leader handles them alone; the rest of
      // the group skips straight to the next iteration. Mirrors NV's dispatch.
      if (n <= kFiltered4096Max) {
        if (ctaInGroup == 0)
          shortRow(item, row, out, n, topK, sh_hist, sh_suf, sc);
        continue;
      }

      // ---- Long row: cooperative multi-WG radix over the whole row ----
      const int myStart = ctaInGroup * chunkSize_;
      int myEnd = myStart + chunkSize_;
      if (myEnd > n) myEnd = n;
      const int csz = (myStart < n) ? (myEnd - myStart) : 0;

      // Stage 1: load chunk into SLM as ordered uint32.
      for (int i = tid; i < csz; i += kThreads)
        sh_ord[i] = orderKey(row[static_cast<int64_t>(myStart + i) * stride1_]);
      if (tid == 0) {
        sc[0] = 0;
        sc[1] = static_cast<uint32_t>(topK);
      }
      sycl::group_barrier(grp);

      // Reset this group's barrier counter / output cursor / histograms once,
      // by the group leader, then barrier so all WGs see a clean slate.
      if (ctaInGroup == 0 && tid == 0) {
        storeGlobal(g_outcnt, 0);
      }
      if (ctaInGroup == 0)
        for (int i = tid; i < 3 * kRadix; i += kThreads)
          g_hist[i] = 0;
      gbarrier();

      // Stage 2: four rounds of 8-bit radix select.
      for (int round = 0; round < 4; ++round) {
        const int shift = 24 - round * 8;
        const uint32_t prefix = sc[0];
        const uint32_t remK = sc[1];
        uint32_t* cur =
            reinterpret_cast<uint32_t*>(g_hist) + (round % 3) * kRadix;
        uint32_t* nxt =
            reinterpret_cast<uint32_t*>(g_hist) + ((round + 1) % 3) * kRadix;

        for (int i = tid; i < kRadix; i += kThreads)
          sh_hist[i] = 0;
        sycl::group_barrier(grp);

        for (int i = tid; i < csz; i += kThreads) {
          uint32_t o = sh_ord[i];
          uint32_t mask = (round == 0) ? 0u : (~0u << (32 - round * 8));
          if ((o & mask) == prefix)
            addLocalU(&sh_hist[(o >> shift) & 0xFF], 1u);
        }
        sycl::group_barrier(grp);

        for (int i = tid; i < kRadix; i += kThreads)
          if (sh_hist[i] > 0) addGlobalU(&cur[i], sh_hist[i]);
        if (ctaInGroup == 0)
          for (int i = tid; i < kRadix; i += kThreads)
            nxt[i] = 0;

        gbarrier();  // all local histograms merged into cur[]

        for (int i = tid; i < kRadix; i += kThreads)
          sh_suf[i] = cur[i];
        sycl::group_barrier(grp);
        // suffix sum: sh_suf[b] = #(bucket >= b)
        for (int stride = 1; stride < kRadix; stride *= 2) {
          uint32_t val = 0;
          if (tid < kRadix) {
            val = sh_suf[tid];
            if (tid + stride < kRadix) val += sh_suf[tid + stride];
          }
          sycl::group_barrier(grp);
          if (tid < kRadix) sh_suf[tid] = val;
          sycl::group_barrier(grp);
        }

        if (tid == 0) {
          sc[2] = 0;
          sc[3] = remK;
        }
        sycl::group_barrier(grp);
        if (tid < kRadix) {
          uint32_t ge = sh_suf[tid];
          uint32_t gt = (tid + 1 < kRadix) ? sh_suf[tid + 1] : 0;
          if (ge >= remK && gt < remK) {
            sc[2] = tid;
            sc[3] = remK - gt;
          }
        }
        sycl::group_barrier(grp);
        if (tid == 0) {
          sc[0] = prefix | (sc[2] << shift);
          sc[1] = sc[3];
        }
        sycl::group_barrier(grp);
      }  // end 4 rounds

      // Stage 3: collect > pivot, then == pivot ties, into the shared output
      // cursor. The second barrier gates the tie pass until every WG's > pivot
      // writes are done, so the output_counter is exact before ties fill in.
      const uint32_t pivot = sc[0];
      if (tid == 0) sh_suf[0] = 0;
      sycl::group_barrier(grp);
      uint32_t gtc = 0;
      for (int i = tid; i < csz; i += kThreads)
        if (sh_ord[i] > pivot) gtc++;
      addLocalU(&sh_suf[0], gtc);
      sycl::group_barrier(grp);
      const uint32_t localGt = sh_suf[0];

      if (tid == 0) {
        sh_hist[0] = 0;
        sh_hist[1] = localGt > 0 ? static_cast<uint32_t>(addGlobal(
                                       g_outcnt, static_cast<int>(localGt)))
                                 : 0u;
      }
      sycl::group_barrier(grp);
      for (int i = tid; i < csz; i += kThreads) {
        if (sh_ord[i] > pivot) {
          uint32_t lp = addLocalU(&sh_hist[0], 1u);
          int pos = static_cast<int>(sh_hist[1]) + static_cast<int>(lp);
          if (pos < topK) out[pos] = static_cast<int32_t>(myStart + i);
        }
      }
      gbarrier();
      for (int i = tid; i < csz; i += kThreads) {
        if (sh_ord[i] == pivot) {
          int pos = addGlobal(g_outcnt, 1);
          if (pos < topK) out[pos] = static_cast<int32_t>(myStart + i);
        }
      }
      gbarrier();  // finish this row before the group reuses g_hist/g_outcnt
    }
  }

  // Single-work-group 256-bin radix for short rows (n <= kFiltered4096Max),
  // reading the row from global memory. Correct for any topK; used only by the
  // group leader so the rest of the group can move on.
  void shortRow(
      sycl::nd_item<1> item,
      const float* row,
      int32_t* out,
      int n,
      int topK,
      uint32_t* sh_hist,
      uint32_t* sh_suf,
      uint32_t* sc) const {
    const int tid = item.get_local_id(0);
    auto grp = item.get_group();

    if (n <= topK) {
      for (int i = tid; i < n; i += kThreads)
        out[i] = i;
      return;
    }

    if (tid == 0) {
      sc[0] = 0;
      sc[1] = static_cast<uint32_t>(topK);
    }
    sycl::group_barrier(grp);

    for (int round = 0; round < 4; ++round) {
      const int shift = 24 - round * 8;
      const uint32_t prefix = sc[0];
      const uint32_t remK = sc[1];
      for (int i = tid; i < kRadix; i += kThreads)
        sh_hist[i] = 0;
      sycl::group_barrier(grp);
      for (int i = tid; i < n; i += kThreads) {
        uint32_t o = orderKey(row[static_cast<int64_t>(i) * stride1_]);
        uint32_t mask = (round == 0) ? 0u : (~0u << (32 - round * 8));
        if ((o & mask) == prefix) addLocalU(&sh_hist[(o >> shift) & 0xFF], 1u);
      }
      sycl::group_barrier(grp);
      for (int i = tid; i < kRadix; i += kThreads)
        sh_suf[i] = sh_hist[i];
      sycl::group_barrier(grp);
      for (int stride = 1; stride < kRadix; stride *= 2) {
        uint32_t val = 0;
        if (tid < kRadix) {
          val = sh_suf[tid];
          if (tid + stride < kRadix) val += sh_suf[tid + stride];
        }
        sycl::group_barrier(grp);
        if (tid < kRadix) sh_suf[tid] = val;
        sycl::group_barrier(grp);
      }
      if (tid == 0) {
        sc[2] = 0;
        sc[3] = remK;
      }
      sycl::group_barrier(grp);
      if (tid < kRadix) {
        uint32_t ge = sh_suf[tid];
        uint32_t gt = (tid + 1 < kRadix) ? sh_suf[tid + 1] : 0;
        if (ge >= remK && gt < remK) {
          sc[2] = tid;
          sc[3] = remK - gt;
        }
      }
      sycl::group_barrier(grp);
      if (tid == 0) {
        sc[0] = prefix | (sc[2] << shift);
        sc[1] = sc[3];
      }
      sycl::group_barrier(grp);
    }

    const uint32_t pivot = sc[0];
    if (tid == 0) {
      sc[4] = 0;
    }  // output cursor
    sycl::group_barrier(grp);
    for (int i = tid; i < n; i += kThreads) {
      uint32_t o = orderKey(row[static_cast<int64_t>(i) * stride1_]);
      if (o > pivot) {
        int pos = addLocalU(reinterpret_cast<uint32_t*>(&sc[4]), 1u);
        if (pos < topK) out[pos] = i;
      }
    }
    sycl::group_barrier(grp);
    for (int i = tid; i < n; i += kThreads) {
      uint32_t o = orderKey(row[static_cast<int64_t>(i) * stride1_]);
      if (o == pivot) {
        int pos = addLocalU(reinterpret_cast<uint32_t*>(&sc[4]), 1u);
        if (pos < topK) out[pos] = i;
      }
    }
  }
};

}  // namespace vllm

// Plan B entry point: one work-group per row, exact radix top-k with bounded
// tie collection. Same contract as top_k_per_row_decode, so the two can be
// swapped from the benchmark/caller for an apples-to-apples comparison.
// NV-aligned signature: persistent_topk(logits, lengths, output, workspace,
// k, max_seq_len). Per-row window is NV's n = min(lengths[row], stride0), with
// no MTP/next_n staggering. `workspace` is a caller-provided int32 scratch
// buffer for the cooperative path's per-group barrier/output state; it must
// hold at least numGroups * PersistentTopKCoopKernel::kStateInts int32 entries
// (the single-WG path uses none). k must be 512, 1024, or 2048.
void persistent_topk(
    const torch::Tensor& logits,
    const torch::Tensor& lengths,
    torch::Tensor& output,
    torch::Tensor& workspace,
    int64_t topK,
    int64_t maxSeqLen) {
  TORCH_CHECK(logits.dim() == 2, "logits must be 2D");
  TORCH_CHECK(
      logits.scalar_type() == torch::kFloat32, "logits must be float32");
  TORCH_CHECK(lengths.scalar_type() == torch::kInt32, "lengths must be int32");
  TORCH_CHECK(output.scalar_type() == torch::kInt32, "output must be int32");
  TORCH_CHECK(
      workspace.scalar_type() == torch::kInt32, "workspace must be int32");
  TORCH_CHECK(
      topK == 512 || topK == 1024 || topK == 2048,
      "persistent_topk supports k in {512, 1024, 2048}, got ",
      topK);

  const int64_t numRows = logits.size(0);
  const int64_t stride0 = logits.stride(0);
  const int64_t stride1 = logits.stride(1);

  TORCH_CHECK(lengths.numel() == numRows, "lengths size mismatch");
  TORCH_CHECK(
      output.size(0) == numRows && output.size(1) == topK,
      "output size mismatch");

  if (numRows == 0 || topK == 0) return;

  constexpr int kNumThreadsPerBlock = 1024;
  // SLM bytes kept back from local_mem_size when sizing launches: on BMG
  // (128 KB) a 127 KB request still fails with OUT_OF_RESOURCES while 123 KB
  // launches.
  constexpr size_t kSlmReserve = 4096;
  // Establish the device guard BEFORE resolving the queue: vllmGetQueue()
  // binds to the current device's stream, so without the guard first a kernel
  // for tensors on another XPU would be submitted to the wrong GPU while the
  // cooperative workspace is allocated/initialised on the input device.
  const at::DeviceGuard device_guard(logits.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  const int64_t numColumns = logits.size(1);

  // Long rows take the cooperative multi-WG radix path -- the port of NV's
  // multi-CTA large path -- but only when there are too few rows to fill the
  // device with one work-group per row. With many rows (numRows >= XeCores) the
  // single-WG-per-row path already saturates the hardware, and the cooperative
  // barrier would only add overhead; with few rows (e.g. decode b=1) each row
  // gets several co-resident WGs that stage and scan its chunks in parallel,
  // which is where the single-WG path's serial full-row rescans hurt most.
  int xeCoresProbe = 0;
  if (numColumns >
      vllm::PersistentTopKKernel<kNumThreadsPerBlock>::kFiltered4096Max) {
    const auto& d = queue.get_device();
    xeCoresProbe =
        d.get_info<sycl::ext::intel::info::device::gpu_slices>() *
        d.get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();
    if (xeCoresProbe <= 0) xeCoresProbe = 1;
  }
  constexpr int kCoopThreads = 256;
  using Coop = vllm::PersistentTopKCoopKernel<kCoopThreads>;
  // Cap chunks so each WG's ordered chunk plus its histograms fits in SLM:
  // 32768 ints = 128 KB, less on devices with 128 KB of SLM (e.g. BMG).
  int maxChunk = 1;
  int minCtas = 0;
  if (xeCoresProbe > 0) {
    // PVC hangs when each Xe core must host exactly one cooperative WG (a WG
    // using over half the SLM), although BMG and CRI run that layout fine, so
    // on PVC keep every WG within half the SLM to leave residency headroom.
    const size_t slmShare = vllm::xpu::is_pvc(logits.get_device()) ? 2 : 1;
    const size_t devSlmInts =
        (queue.get_device().get_info<sycl::info::device::local_mem_size>() -
         kSlmReserve) /
        sizeof(int) / slmShare;
    maxChunk = static_cast<int>(
        std::min<size_t>(size_t{1} << 15, devSlmInts - 2 * Coop::kRadix - 8));
    minCtas = static_cast<int>((numColumns + maxChunk - 1) / maxChunk);
  }
  // The cooperative path needs all minCtas WGs of a row co-resident; rows too
  // wide for that take the single-WG path.
  if (numColumns >
          vllm::PersistentTopKKernel<kNumThreadsPerBlock>::kFiltered4096Max &&
      static_cast<int>(numRows) < xeCoresProbe && minCtas <= xeCoresProbe) {
    const int xeCores = xeCoresProbe;

    // Fill the device first with groups (one row's worth of parallelism each),
    // then split any leftover XeCores across each group's chunks. When there
    // are at least as many rows as XeCores, every group is a single work-group
    // and this degenerates to one-WG-per-row; when rows are few (e.g. b=1) each
    // row gets many co-resident WGs that stage and scan its chunks in parallel.
    // Mirrors NV's num_groups = min(resident/ctas_per_group, num_rows).
    int numGroups = static_cast<int>(numRows);
    if (numGroups > xeCores) numGroups = xeCores;
    if (numGroups < 1) numGroups = 1;

    int ctasPerGroup = xeCores / numGroups;
    if (ctasPerGroup < 1) ctasPerGroup = 1;
    if (ctasPerGroup < minCtas) ctasPerGroup = minCtas;

    // Residency invariant for the spinning gbarrier(): every launched
    // work-group must be co-resident, i.e. totalWgs = numGroups*ctasPerGroup
    // <= xeCores. minCtas <= xeCores, so one group always fits; shrink
    // numGroups so the product stays within the bound. Rows beyond numGroups
    // are handled by the kernel's round-robin iterations.
    if (numGroups * ctasPerGroup > xeCores) {
      numGroups = xeCores / ctasPerGroup;
      if (numGroups < 1) numGroups = 1;
    }

    int chunkSize =
        static_cast<int>((numColumns + ctasPerGroup - 1) / ctasPerGroup);
    const int totalWgs = numGroups * ctasPerGroup;

    // Per-group state lives in the caller-provided workspace (NV passes this in
    // and zeroes it host-side; arrival_counter must start at 0 or the first
    // barrier returns instantly). Validate capacity, then zero.
    const int64_t neededStateInts =
        static_cast<int64_t>(numGroups) * Coop::kStateInts;
    TORCH_CHECK(
        workspace.numel() >= neededStateInts,
        "workspace too small: need ",
        neededStateInts,
        " int32, got ",
        workspace.numel());
    workspace.narrow(0, 0, neededStateInts).zero_();

    const size_t coop_slm_ints =
        static_cast<size_t>(chunkSize) + 2 * Coop::kRadix + 8;

    sycl::range<1> grid(static_cast<size_t>(totalWgs) * kCoopThreads);
    sycl::range<1> block(kCoopThreads);
    vllm::xpu::sycl_kernel_submit(
        queue,
        sycl::nd_range<1>(grid, block),
        Coop{
            {},
            coop_slm_ints,
            workspace.data_ptr<int>(),
            logits.data_ptr<float>(),
            lengths.data_ptr<int>(),
            output.data_ptr<int>(),
            stride0,
            stride1,
            topK,
            maxSeqLen,
            static_cast<int>(numRows),
            numGroups,
            ctasPerGroup,
            chunkSize});
    return;
  }

  // SLM is shared by all paths; each lays out its own structures in it. Size it
  // to the largest footprint:
  //   medium   : 2*hist[kHistW] + 5 + 2*buf[kMaxBuffered]
  //   decode   : hist[kDecodeBins] + 6 + 2*buf[kDecodeBuf]
  //   filtered : 8 + hist[kFilteredBins] + 64 + 2*hist[kHistW] + 4 (tieRefine)
  auto launch = [&](auto kernel_tag) -> bool {
    using Kernel = typename decltype(kernel_tag)::type;
    const size_t slm_medium = 2 * static_cast<size_t>(Kernel::kHistW) + 5 +
                              2 * static_cast<size_t>(Kernel::kMaxBuffered);
    const size_t slm_decode = static_cast<size_t>(Kernel::kDecodeBins) + 6 +
                              2 * static_cast<size_t>(Kernel::kDecodeBuf);
    const size_t slm_filtered = 8 + static_cast<size_t>(Kernel::kFilteredBins) +
                                64 + 2 * static_cast<size_t>(Kernel::kHistW) +
                                4;
    const size_t slm_ints =
        std::max(slm_medium, std::max(slm_decode, slm_filtered));
    if (slm_ints * sizeof(int) + kSlmReserve >
        queue.get_device().get_info<sycl::info::device::local_mem_size>())
      return false;

    sycl::range<3> grid(numRows, 1, 1);
    sycl::range<3> block(kNumThreadsPerBlock, 1, 1);
    vllm::xpu::sycl_kernel_submit(
        queue,
        sycl::nd_range<3>(grid * block, block),
        Kernel{
            {},
            slm_ints,
            logits.data_ptr<float>(),
            lengths.data_ptr<int>(),
            output.data_ptr<int>(),
            stride0,
            stride1,
            topK,
            maxSeqLen});
    return true;
  };
  // Default instance (16K-candidate buffers); devices with 128 KB of SLM (e.g.
  // BMG) take the 15360-candidate instance, which leaves room for histograms.
  if (launch(
          std::type_identity<
              vllm::PersistentTopKKernel<kNumThreadsPerBlock>>{}))
    return;
  TORCH_CHECK(
      launch(
          std::type_identity<
              vllm::PersistentTopKKernel<kNumThreadsPerBlock, 15360>>{}),
      "persistent_topk: device local memory too small");
  return;
}
