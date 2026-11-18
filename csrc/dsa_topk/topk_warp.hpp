#pragma once

// SYCL equivalents of the CUDA warp/subgroup primitives used by the DSA top-k
// port. One logical "warp" is a 32-wide sub_group. See port_v2_design.md for
// the full CUDA -> SYCL mapping table.

#include <sycl/sycl.hpp>

#include <cstdint>

// Inner namespace is a macro so a translation unit can instantiate these
// kernels with another work-group size (DSA_TOPK_BLOCK) without ODR
// clashes (dsa_topk_ragged_wg.inc).
#ifndef DSA_TOPK_NS
  #define DSA_TOPK_NS dsa_topk
#endif

namespace vllm {
namespace DSA_TOPK_NS {

inline constexpr uint32_t kWarpSize = 32;

// atomicAdd/Sub/Or on shared local memory (work_group scope, local space).
using SlmAtomic = sycl::atomic_ref<
    uint32_t,
    sycl::memory_order::relaxed,
    sycl::memory_scope::work_group,
    sycl::access::address_space::local_space>;

inline uint32_t slm_atomic_add(uint32_t& addr, uint32_t v) {
  return SlmAtomic(addr).fetch_add(v);
}
inline uint32_t slm_atomic_sub(uint32_t& addr, uint32_t v) {
  return SlmAtomic(addr).fetch_sub(v);
}
inline uint32_t slm_atomic_or(uint32_t& addr, uint32_t v) {
  return SlmAtomic(addr).fetch_or(v);
}

// __shfl_sync(0xFFFFFFFF, value, src): broadcast lane `src` to the whole warp.
template <typename T>
inline T warp_broadcast(const sycl::sub_group& sg, T value, uint32_t src = 0) {
  return sycl::select_from_group(sg, value, src);
}

// warp::inclusive_sum(val, lane): inclusive prefix sum within the sub_group.
template <typename T>
inline T warp_inclusive_sum(const sycl::sub_group& sg, T val) {
  return sycl::inclusive_scan_over_group(sg, val, sycl::plus<T>());
}

// warp::reduce_sum(val): sum reduction across the sub_group (every lane gets
// it).
template <typename T>
inline T warp_reduce_sum(const sycl::sub_group& sg, T val) {
  return sycl::reduce_over_group(sg, val, sycl::plus<T>());
}

// warp_sum_bool(pred): count of lanes (in `mask`) whose predicate is true.
// The CUDA default mask is the whole warp; callers that pass a partial mask
// want the count among the first `active` lanes, which we emulate with the lane
// id.
inline uint32_t warp_sum_bool(const sycl::sub_group& sg, bool pred) {
  return sycl::reduce_over_group(
      sg, static_cast<uint32_t>(pred ? 1u : 0u), sycl::plus<uint32_t>());
}

// Partial variant: count true predicates only among lanes [0, active).
inline uint32_t
warp_sum_bool_masked(const sycl::sub_group& sg, bool pred, uint32_t active) {
  const uint32_t lane = sg.get_local_linear_id();
  const uint32_t v = (lane < active && pred) ? 1u : 0u;
  return sycl::reduce_over_group(sg, v, sycl::plus<uint32_t>());
}

// Subgroup-aggregated atomic increment. Each lane with `pred` set claims one
// slot in `counter`; returns this lane's unique slot index (base + rank) or
// UINT32_MAX if !pred. Collapses up to kWarpSize fetch_add into ONE per
// subgroup, cutting SLM-atomic contention in the collect/tie phases where every
// hit element otherwise serializes on a single counter. The slot ordering is
// per-subgroup-contiguous; callers must not depend on a global scan order (the
// DSA top-k above/tie buffers do not).
inline uint32_t
slm_atomic_add_agg(const sycl::sub_group& sg, uint32_t& counter, bool pred) {
  const uint32_t inc = pred ? 1u : 0u;
  const uint32_t rank =
      sycl::exclusive_scan_over_group(sg, inc, sycl::plus<uint32_t>());
  const uint32_t total =
      sycl::reduce_over_group(sg, inc, sycl::plus<uint32_t>());
  uint32_t base = 0;
  if (sg.leader() && total != 0) base = SlmAtomic(counter).fetch_add(total);
  base = sycl::group_broadcast(sg, base, 0);
  return pred ? base + rank : 0xFFFFFFFFu;
}

// Batched two-counter claim. Lane wants n0 consecutive slots of counter0 and
// n1 of counter1 (either may be 0). One exclusive scan + one reduce of the
// packed n0 | n1 << 16, the sub-group leader does one fetch_add per non-empty
// counter, one broadcast of the packed bases. Returns {first slot in counter0,
// first slot in counter1} for this lane.
//
// Replaces one returning SLM atomic per hit on a single address (fully
// serialized) with at most 2 atomics per sub-group. Requirements:
//   - sub-group collective: every lane of the sub-group must call it;
//   - n0, n1 per lane and their sub-group sums < 2^16, and the counters'
//     values (the returned bases) < 2^16 -- true for the DSA top-k collect
//     (<= 16384 elements per row).
// Slot order is per-sub-group lane order, not global scan order (the DSA
// top-k above / tie sets are unordered).
inline sycl::uint2 slm_atomic_add_agg2(
    const sycl::sub_group& sg,
    uint32_t& counter0,
    uint32_t& counter1,
    uint32_t n0,
    uint32_t n1) {
  const uint32_t packed = n0 | (n1 << 16);
  const uint32_t rank =
      sycl::exclusive_scan_over_group(sg, packed, sycl::plus<uint32_t>());
  const uint32_t total =
      sycl::reduce_over_group(sg, packed, sycl::plus<uint32_t>());
  uint32_t base = 0;
  if (sg.leader()) {
    const uint32_t t0 = total & 0xFFFFu, t1 = total >> 16;
    const uint32_t b0 = t0 ? SlmAtomic(counter0).fetch_add(t0) : 0u;
    const uint32_t b1 = t1 ? SlmAtomic(counter1).fetch_add(t1) : 0u;
    base = (b0 & 0xFFFFu) | (b1 << 16);
  }
  base = sycl::group_broadcast(sg, base, 0);
  return sycl::uint2(
      (base & 0xFFFFu) + (rank & 0xFFFFu), (base >> 16) + (rank >> 16));
}

// Work-group barrier fencing SLM only. sycl::group_barrier also fences global
// memory: IGC emits fence.ugm before every barrier, which waits for all of the
// thread's outstanding global accesses (e.g. emitted index stores). The
// Register / Streaming / tie code shares only SLM between work-items within a
// barrier interval (global memory is read-only input + write-only output), so
// the global fence is not needed there.
inline void slm_barrier(const sycl::nd_item<1>& item) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  item.barrier(sycl::access::fence_space::local_space);
#pragma clang diagnostic pop
}

// Order-preserving float -> uint32 key (larger float -> larger key), matching
// topk_impl.cuh::extract_exact_bin.
inline uint32_t extract_exact_bin(float x) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

}  // namespace DSA_TOPK_NS
}  // namespace vllm
