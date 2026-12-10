#pragma once

// Cooperative multi-work-group top-k for the longest single rows (decode
// b=1, L=131072), the XPU replacement for CUDA's cluster path (TopKCluster).
//
// NV uses thread-block clusters + distributed shared memory; XPU has neither,
// so ctasPerGroup work-groups cooperate on one row through a per-group GLOBAL
// histogram and a global-atomic spin-barrier, exactly as persistent_topk.cpp's
// cooperative path does. The grid is sized co-resident (totalWgs <= XeCores) so
// the spin-barrier cannot deadlock (validated host-side).
//
// Algorithm per row (FAST path):
//   1. each WG scans its chunk, adds fp16 coarse bins into the group's global
//      histogram (global atomics);
//   2. device-wide spin-barrier;
//   3. every WG copies the global histogram into SLM and runs find_threshold
//      (same bin for all);
//   4. each WG collects its chunk into SLM, then claims its above / tie runs
//      with one global atomic per counter and writes them out (output, and
//      the global tie buffer);
//   5. spin-barrier; WG 0 resolves the staged ties (handle_tie) into the row's
//      remaining output slots.

#include <sycl/sycl.hpp>

#include <cstdint>

#include "topk_config.hpp"
#include "topk_radix_base.hpp"
#include "topk_warp.hpp"

namespace vllm {
namespace dsa_topk {

// Global-scope atomics for the cooperative state.
using GAtomic = sycl::atomic_ref<
    int32_t,
    sycl::memory_order::seq_cst,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;
using GAtomicU = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::seq_cst,
    sycl::memory_scope::device,
    sycl::access::address_space::global_space>;

struct CoopBase : TopKRadixBase<12> {
  // Per-group global state layout (int32):
  //   [0] arrive counter   [1] out cursor   [2] tie cursor   [3] pad
  //   [4 .. 4+kHistSize)   group histogram (fp16 coarse bins)
  //   [.. + kMaxNumTie*2)  tie buffer (TieValue = {float,uint32})
  // kStateHead is padded to 4 (not 3) so the TieValue buffer, which needs
  // 8-byte alignment, lands on an even int32 offset; kHistWords is even too, so
  // both the buffer offset and the per-group stride (kStateInts) stay 8-byte
  // aligned for every group.
  static constexpr uint32_t kStateHead = 4;
  static constexpr uint32_t kHistWords = kHistSize;      // 4096 (1<<12)
  static constexpr uint32_t kTieWords = kMaxNumTie * 2;  // {value,idx}
  static constexpr uint32_t kStateInts = kStateHead + kHistWords + kTieWords;
  static_assert(
      kStateHead % 2 == 0 && kHistWords % 2 == 0,
      "TieValue (8 B) buffer and group stride must stay 8 B aligned");

  static inline int32_t* g_hist(int32_t* st) { return st + kStateHead; }
  static inline TieValue* g_ties(int32_t* st) {
    return reinterpret_cast<TieValue*>(st + kStateHead + kHistWords);
  }
};

// Cooperative kernel. grid = numGroups * ctasPerGroup work-groups; group g owns
// rows {g, g+numGroups, ...}; the ctasPerGroup WGs of a group split each row's
// columns into contiguous chunks. `kPaged`: page-table transform on emit.
struct CoopKernel : CoopBase, vllm::xpu::SyclKernelScratchConvention {
  const float* scores_;
  const int32_t* seq_lens_;
  const int32_t* page_table_;  // null => raw indices
  int32_t* out_;
  int32_t* state_;  // numGroups * kStateInts
  int64_t score_stride_;
  int64_t page_table_stride_;
  uint32_t topk_;
  uint32_t page_bits_;
  int32_t num_rows_;
  int32_t num_groups_;
  int32_t ctas_per_group_;

  // Smem (histogram + tie_handle) at offset 0, then the int32 tie scratch,
  // disjoint from Smem.
  struct ScratchLayout {
    size_t stage_off;
    size_t total;
  };
  static constexpr ScratchLayout scratch_layout() {
    vllm::xpu::ScratchPlan plan;
    plan.add<Smem>(1);
    const size_t stage_off = plan.add<int32_t>(TopKConfig::kMaxTopK);
    return {stage_off, plan.bytes()};
  }

  size_t sycl_ker_scratch_bytes() const { return scratch_layout().total; }

  inline int32_t transform(const int32_t* tab, uint32_t i) const {
    const uint32_t mask = (1u << page_bits_) - 1u;
    return (tab[i >> page_bits_] << page_bits_) |
           static_cast<int32_t>(i & mask);
  }

  // Vectorized scan of this WG's contiguous chunk [lo, hi) of `row`: calls
  // fn(value, index) for every element. The hot loops below used scalar row[i]
  // indexing, which IGC lowered to a 4 B/lane (d32) gather -- 1/4 of the LSC
  // message width the register path gets from vec<float,4>. Reading through
  // Vec4 restores the 16 B/lane (d32x4, 512 B/message) coalesced load; the
  // head/tail outside the 4-float-aligned span stay scalar.
  template <typename F>
  static inline void for_each_in_chunk(
      const float* row, uint32_t lo, uint32_t hi, uint32_t tid, F&& fn) {
    // Empty (or inverted) chunk: nothing to scan. Without this guard a short
    // valid row in a wide tensor can give lo >= hi, and the rounding below can
    // push the scalar head past hi or the tail before lo (invalid or duplicate
    // entries).
    if (hi <= lo) return;
    // Align the vectorized span to a 4-float boundary so each Vec4 load is a
    // single aligned message, clamped into [lo, hi] so head/tail never spill.
    uint32_t vec_lo = (lo + 3u) & ~3u;
    uint32_t vec_hi = hi & ~3u;
    if (vec_lo > hi) vec_lo = hi;
    if (vec_hi < vec_lo) vec_hi = vec_lo;
    // Scalar head [lo, vec_lo).
    for (uint32_t i = lo + tid; i < vec_lo; i += kBlockSize)
      fn(row[i], i);
    // Vectorized body: each thread takes stride-kBlockSize Vec4s, kBatch per
    // iteration issued back to back (see TopKRadixBase::for_each_input).
    // base = row + vec_lo with vec_lo a multiple of 4, so alignment is a row
    // property, resolved once.
    const uint32_t num_vec =
        vec_hi > vec_lo ? (vec_hi - vec_lo) / kVecSize : 0u;
    const float* base = row + vec_lo;
    if (vec_t::is_vec_aligned(base))
      chunk_body<true>(base, vec_lo, num_vec, tid, fn);
    else
      chunk_body<false>(base, vec_lo, num_vec, tid, fn);
    // Scalar tail [vec_hi, hi).
    for (uint32_t i = vec_hi + tid; i < hi; i += kBlockSize)
      fn(row[i], i);
  }

  template <bool kAligned, typename F>
  static inline void chunk_body(
      const float* base,
      uint32_t vec_lo,
      uint32_t num_vec,
      uint32_t tid,
      F& fn) {
    constexpr uint32_t kStride = kBlockSize;
    uint32_t v = tid;
    for (; v + (kBatch - 1) * kStride < num_vec; v += kBatch * kStride) {
      vec_t cur[kBatch];
#pragma unroll
      for (uint32_t u = 0; u < kBatch; ++u)
        cur[u].template load_t<kAligned>(base, v + u * kStride);
#pragma unroll
      for (uint32_t u = 0; u < kBatch; ++u) {
        const uint32_t idx0 = vec_lo + (v + u * kStride) * kVecSize;
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j)
          fn(cur[u][j], idx0 + j);
      }
    }
    for (; v < num_vec; v += kStride) {
      vec_t cur;
      cur.template load_t<kAligned>(base, v);
      const uint32_t idx0 = vec_lo + v * kVecSize;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j)
        fn(cur[j], idx0 + j);
    }
  }

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(32)};
  }

  void operator()(sycl::nd_item<1> item) const {
    auto grp = item.get_group();
    const uint32_t tid = item.get_local_linear_id();
    const uint32_t wg = item.get_group(0);
    const uint32_t groupId = wg / ctas_per_group_;
    const uint32_t ctaInGroup = wg % ctas_per_group_;
    const uint32_t topk = topk_;

    int32_t* gstate = state_ + static_cast<int64_t>(groupId) * kStateInts;
    int32_t* g_arrive = gstate + 0;
    int32_t* g_outcnt = gstate + 1;
    int32_t* g_tiecnt = gstate + 2;
    int32_t* ghist = g_hist(gstate);
    TieValue* gties = g_ties(gstate);
    Smem* smem = vllm::xpu::scratch_ptr<Smem>();

    // Device-wide spin-barrier over the group's ctasPerGroup WGs.
    int phase = 0;
    auto gbarrier = [&]() {
      sycl::group_barrier(grp);
      if (tid == 0) {
        GAtomic(*g_arrive).fetch_add(1);
        const int32_t target = (phase + 1) * ctas_per_group_;
        while (GAtomic(*g_arrive).load() < target) { /* spin */
        }
      }
      phase++;
      sycl::group_barrier(grp);
    };

    const int32_t totalIters = (num_rows_ + num_groups_ - 1) / num_groups_;
    for (int32_t iter = 0; iter < totalIters; ++iter) {
      const int32_t rowIdx = groupId + iter * num_groups_;
      if (rowIdx >= num_rows_) break;
      const uint32_t n = static_cast<uint32_t>(seq_lens_[rowIdx]);
      int32_t* out = out_ + static_cast<int64_t>(rowIdx) * topk;
      const float* row = scores_ + static_cast<int64_t>(rowIdx) * score_stride_;
      const int32_t* tab =
          page_table_
              ? page_table_ + static_cast<int64_t>(rowIdx) * page_table_stride_
              : nullptr;

      // Trivial row: leader fills it, group still syncs to keep phases aligned.
      if (n <= topk) {
        if (ctaInGroup == 0)
          for (uint32_t t = tid; t < topk; t += kBlockSize)
            out[t] = t < n ? (tab ? transform(tab, t) : (int32_t)t) : -1;
        gbarrier();
        continue;
      }

      // Clear the group's global state (leader) + the group histogram. Each WG
      // clears the whole histogram's slice by its global thread id across the
      // group so no bin is missed regardless of ctasPerGroup. A group's first
      // row skips it: the host zeroes the state (at::zeros) before the
      // launch. That group barrier mostly waited for the group's last WG to
      // start: -4.2 us a call.
      if (iter > 0) {
        if (ctaInGroup == 0 && tid == 0) {
          *g_outcnt = 0;
          *g_tiecnt = 0;
        }
        {
          const uint32_t gtid = ctaInGroup * kBlockSize + tid;
          const uint32_t gstride = ctas_per_group_ * kBlockSize;
          for (uint32_t b = gtid; b < kHistSize; b += gstride)
            GAtomicU(*reinterpret_cast<uint32_t*>(&ghist[b])).store(0u);
        }
        gbarrier();
      }

      // This WG's contiguous chunk of the row.
      const uint32_t chunk = (n + ctas_per_group_ - 1) / ctas_per_group_;
      const uint32_t lo = ctaInGroup * chunk;
      const uint32_t hi = sycl::min(lo + chunk, n);

      // Step 1: build this chunk's fp16 coarse histogram in SLM (local atomics,
      // cheap), then merge the kHistSize bins into the group's global histogram
      // with one global atomic per non-empty bin -- not one per element. This
      // is what makes the cooperative path pay off (cf. persistent_topk.cpp):
      // the global-atomic traffic drops from O(n) to O(kHistSize) per WG.
      init_histogram(item, smem->histogram);
      sycl::group_barrier(grp);
      for_each_in_chunk(row, lo, hi, tid, [&](float val, uint32_t) {
        const uint32_t bin = extract_coarse_bin<kHistBits>(val);
        slm_atomic_add(smem->histogram[bin], 1u);
      });
      sycl::group_barrier(grp);
      for (uint32_t b = tid; b < kHistSize; b += kBlockSize) {
        const uint32_t c = smem->histogram[b];
        if (c) GAtomicU(*reinterpret_cast<uint32_t*>(&ghist[b])).fetch_add(c);
      }
      gbarrier();

      // Step 2: every WG copies the merged group histogram into SLM and finds
      // the threshold bin (identical for all WGs).
      init_histogram(item, smem->histogram);
      sycl::group_barrier(grp);
      for (uint32_t b = tid; b < kHistSize; b += kBlockSize)
        smem->histogram[b] = static_cast<uint32_t>(ghist[b]);
      if (tid == 0) {
        smem->count_eq = 0;
        smem->count_gt = 0;
      }
      sycl::group_barrier(grp);
      find_threshold(item, topk, n, smem, [&](uint32_t tb) {
        const auto bb = coarse_bin_bounds<kHistBits>(tb);
        smem->v_lo = bb[0];
        smem->v_hi = bb[1];
      });
      const float v_hi = smem->v_hi;
      const float v_lo = smem->v_lo;

      // Step 3: collect this chunk. above -> global out cursor; ties -> global
      // tie buffer. (FAST: arbitrary tie subset.)
      // Hits are staged in SLM first (local counters zeroed in step 2: above
      // raw indices in the stage, ties in smem->tie_values -- the histogram is
      // dead now), then the WG claims its runs with ONE global atomic per
      // counter and writes them out. One global atomic per hit on the two
      // group counters serialized in L2: step 3 took 7.8 us at 1 row and
      // 43 us at 8 rows of 128K (2-5 us aggregated). Same counter totals,
      // same selected set; only slot order within the unordered sets differs.
      int32_t* lstage =
          vllm::xpu::scratch_ptr<int32_t>(scratch_layout().stage_off);
      for_each_in_chunk(row, lo, hi, tid, [&](float val, uint32_t i) {
        if (val >= v_hi) {
          const uint32_t pos = slm_atomic_add(smem->count_gt, 1);
          if (pos < topk) lstage[pos] = (int32_t)i;
        } else if (val >= v_lo) {
          const uint32_t slot = slm_atomic_add(smem->count_eq, 1);
          if (slot < kMaxNumTie) smem->tie_values[slot] = {val, (uint32_t)i};
        }
      });
      sycl::group_barrier(grp);
      const uint32_t n_gt = sycl::min(smem->count_gt, topk);
      const uint32_t n_eq = sycl::min(smem->count_eq, kMaxNumTie);
      if (tid == 0) {
        smem->warp_sum[0] =
            n_gt ? (uint32_t)GAtomic(*g_outcnt).fetch_add((int32_t)n_gt) : 0u;
        smem->warp_sum[1] =
            n_eq ? (uint32_t)GAtomic(*g_tiecnt).fetch_add((int32_t)n_eq) : 0u;
      }
      sycl::group_barrier(grp);
      const uint32_t b_gt = smem->warp_sum[0];
      const uint32_t b_eq = smem->warp_sum[1];
      for (uint32_t t = tid; t < n_gt; t += kBlockSize) {
        const uint32_t pos = b_gt + t;
        const uint32_t i = (uint32_t)lstage[t];
        if (pos < topk) out[pos] = tab ? transform(tab, i) : (int32_t)i;
      }
      for (uint32_t t = tid; t < n_eq; t += kBlockSize) {
        const uint32_t slot = b_eq + t;
        if (slot < kMaxNumTie) gties[slot] = smem->tie_values[t];
      }
      gbarrier();

      // Step 4: WG 0 resolves ties into the remaining slots, then pads -1.
      if (ctaInGroup == 0) {
        const uint32_t above = sycl::min((uint32_t)*g_outcnt, topk);
        const uint32_t tcount = sycl::min((uint32_t)*g_tiecnt, kMaxNumTie);
        const uint32_t remain = above < topk ? topk - above : 0;
        // Real tie slots actually filled (the rest of [above,topk) is -1 pad).
        const uint32_t tie_fill = sycl::min(tcount, remain);
        for (uint32_t t = tid; t < tcount; t += kBlockSize)
          smem->tie_values[t] = gties[t];
        int32_t* scratch =
            vllm::xpu::scratch_ptr<int32_t>(scratch_layout().stage_off);
        sycl::group_barrier(grp);
        // handle_tie emits RAW indices for the `remain` slots into
        // scratch[0..), selecting the largest ties; copy/transform into
        // out[above..].
        TopKProblem problem{row, scratch, remain, n};
        handle_tie(
            item,
            smem->tie_values,
            problem,
            0,
            tcount,
            remain,
            &smem->tie_handle);
        sycl::group_barrier(grp);
        for (uint32_t t = above + tid; t < topk; t += kBlockSize) {
          const uint32_t s = t - above;
          if (s < tie_fill) {
            const int32_t raw = scratch[s];
            out[t] = (raw >= 0 && (uint32_t)raw < n)
                         ? (tab ? transform(tab, (uint32_t)raw) : raw)
                         : -1;
          } else {
            out[t] = -1;
          }
        }
      }
      gbarrier();
    }
  }

  // Split the histogram-clear work across the group's WGs.
  static inline uint32_t wg_local_hist_base(uint32_t ctaInGroup) {
    return ctaInGroup * kBlockSize;
  }
};

}  // namespace dsa_topk
}  // namespace vllm
