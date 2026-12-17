// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// HiSparse decode hot-buffer kernels for sparse MLA (DeepSeek-V3.2 / GLM-5),
// the XPU counterpart of vLLM's csrc/hisparse_kernels.cu. Same op schemas and
// semantics:
//  - tokens are keyed by their global KV slot id: host pool row i is global
//    slot i;
//  - each request state owns a region of `hot_size` LRU-managed hot rows.
//
// The host pool is pinned (USM host) memory that kernels read directly. All
// row copies move bytes only, so the kernels are dtype agnostic.

#include <ATen/xpu/CachingHostAllocator.h>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include "ops.h"
#include "utils.h"
#include "utils/mem_cpy.h"
#include "sycl_launch.h"

namespace vllm {
namespace hisparse {

constexpr int kSubGroupSize = 16;
// Empty key in the open-addressing table of host rows.
constexpr int32_t kHashEmpty = -1;
// A union entry's value holds its first top-k position until it is resolved
// to a hot slot tagged with how it was resolved.
constexpr int32_t kEntryHit = 1 << 30;
constexpr int32_t kEntryMiss = 1 << 29;
constexpr int32_t kEntryInvalid = 1 << 28;
constexpr int32_t kEntrySlotMask = 0xFFFF;
// Table entries per referenced top-k position, within the SLM budget.
constexpr int kHashLoadInverse = 4;

// Aborts the process like CUDA's __trap(). Unlike assert(), it is kept in
// NDEBUG builds; the device runtime prints the message before aborting.
inline void fail_union_overflow() {
#ifdef __SYCL_DEVICE_ONLY__
  __assert_fail(
      "HiSparse residency: a request resolves more host rows than "
      "max_union_rows",
      __FILE__,
      __LINE__,
      __func__);
#endif
}

template <typename T, sycl::access::address_space Space>
using relaxed_atomic = sycl::atomic_ref<
    T,
    sycl::memory_order::relaxed,
    sycl::memory_scope::work_group,
    Space>;

inline int32_t hash_slot(int32_t key, int32_t size) {
  // Knuth multiplicative hash scaled onto [0, size) by a multiply-high.
  return static_cast<int32_t>(sycl::mul_hi(
      static_cast<uint32_t>(key) * 2654435761u, static_cast<uint32_t>(size)));
}

inline int32_t next_slot(int32_t h, int32_t size) {
  return h + 1 == size ? 0 : h + 1;
}

inline char* cache_row_ptr(
    char* cache,
    int64_t row,
    int32_t block_size,
    int64_t block_stride,
    int64_t row_bytes) {
  return cache + (row / block_size) * block_stride +
         (row % block_size) * row_bytes;
}

// Load host row g into hot row dst with one sub-group. A g past the host pool
// has no source row, so dst is zeroed rather than left serving stale bytes.
inline void load_hot_row(
    int lane,
    const char* host_cache,
    char* hot_cache,
    int32_t g,
    int32_t dst,
    int64_t host_rows,
    int64_t hot_rows,
    int64_t row_bytes,
    int64_t hot_block_stride,
    int32_t hot_block_size) {
  if (g < 0 || dst < 0 || dst >= hot_rows) return;
  char* dst_row = cache_row_ptr(
      hot_cache, dst, hot_block_size, hot_block_stride, row_bytes);
  const char* src_row = g < host_rows
                            ? host_cache + static_cast<int64_t>(g) * row_bytes
                            : nullptr;
  const auto alignment = reinterpret_cast<uintptr_t>(dst_row) |
                         reinterpret_cast<uintptr_t>(src_row) |
                         static_cast<uintptr_t>(row_bytes);
  if ((alignment & 15) == 0) {
    using vec_t = sycl::vec<uint32_t, 4>;
    auto* d = reinterpret_cast<vec_t*>(dst_row);
    const auto* s = reinterpret_cast<const vec_t*>(src_row);
    for (int64_t j = lane; j < row_bytes / 16; j += kSubGroupSize) {
      d[j] = src_row != nullptr ? s[j] : vec_t(0u);
    }
    return;
  }
  for (int64_t j = lane; j < row_bytes; j += kSubGroupSize) {
    dst_row[j] = src_row != nullptr ? src_row[j] : char(0);
  }
}

struct GatherParams {
  const char* host_cache;
  char* hot_cache;
  const int32_t* global_indices;  // [num_rows, top_k]
  const int32_t* hot_indices;     // [num_rows, top_k] absolute hot rows
  const int32_t* mask_or_counts;  // plan: [num_rows, top_k], compact: [rows]
  int64_t host_rows;
  int64_t hot_rows;
  int64_t row_bytes;
  int64_t hot_block_stride;
  int32_t hot_block_size;
  int32_t top_k;
  int32_t num_rows;
};

// kCompact: copy the first miss_counts[row] columns of each row (the swap
// list produced by the residency resolver). Otherwise copy the columns whose
// miss_mask is nonzero (prefill staging plan). One sub-group per column;
// columns of a row are interleaved over the second grid dimension.
template <bool kCompact>
class GatherKernel {
 public:
  explicit GatherKernel(GatherParams p) : p_(p) {}

  void operator() [[sycl::reqd_sub_group_size(kSubGroupSize)]] (
      sycl::nd_item<2> item) const {
    const auto sg = item.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const int num_sg = sg.get_group_linear_range();
    const int col_start = item.get_group(1) * num_sg + sg.get_group_linear_id();
    const int col_stride = item.get_group_range(1) * num_sg;
    for (int row = item.get_group(0); row < p_.num_rows;
         row += item.get_group_range(0)) {
      const int64_t base = static_cast<int64_t>(row) * p_.top_k;
      const int limit = kCompact
                            ? sycl::clamp(p_.mask_or_counts[row], 0, p_.top_k)
                            : p_.top_k;
      for (int col = col_start; col < limit; col += col_stride) {
        if (!kCompact && p_.mask_or_counts[base + col] == 0) continue;
        load_hot_row(
            lane,
            p_.host_cache,
            p_.hot_cache,
            p_.global_indices[base + col],
            p_.hot_indices[base + col],
            p_.host_rows,
            p_.hot_rows,
            p_.row_bytes,
            p_.hot_block_stride,
            p_.hot_block_size);
      }
    }
  }

 private:
  GatherParams p_;
};

struct ResolveParams {
  const int32_t* hot_block_table;  // [max_rows, hot_blocks]
  const int32_t* global_indices;   // global or request-relative
  const int32_t* request_ids;      // [num_rows] or nullptr
  const int32_t* source_block_table;
  const int32_t* resident_block_table;
  int32_t* valid_counts;               // [num_rows] or nullptr
  int32_t* swap_host_physical_rows;    // [num_rows, top_k] or nullptr
  int32_t* swap_device_physical_rows;  // [num_rows, top_k] or nullptr
  int32_t* swap_counts;                // [num_rows] or nullptr
  int32_t* hot_indices;                // [num_rows, top_k]
  int32_t* attention_indices;          // [num_rows, top_k] or nullptr
  int32_t* device_global_indices;      // [max_rows, region_stride]
  int16_t* lru_slots;                  // [max_rows, hot_size]
  uint64_t* stats;                     // [2] hits, misses or nullptr
  const int32_t* request_state_indices;
  const int32_t* num_valid_rows;  // [1] or nullptr
  int32_t request_state_count;
  int32_t num_state_rows;  // rows of device_global_indices and lru_slots
  int64_t host_rows;
  int64_t hot_table_stride;
  int32_t hot_block_size;
  int32_t top_k;
  int32_t hot_size;
  int32_t hash_size;
  int32_t max_union_rows;
  int64_t region_stride;
  int64_t attention_block_stride;
  int64_t source_bt_stride;
  int32_t source_num_reqs;
  int32_t source_num_blocks;
  int32_t source_block_size;
  int64_t resident_bt_stride;
  int32_t resident_num_reqs;
  int32_t resident_num_blocks;
  int32_t resident_block_size;
  int64_t input_row_stride;
  int64_t attention_row_stride;
  int64_t valid_count_stride;
};

// One work-group per launch row. A request's rows (several with speculative
// decoding) are contiguous and share its hot-buffer state, so the work-group
// of its first row resolves the union of their host misses once and maps
// every row onto it; the others exit. Misses take eviction slots in
// (row, top-k) order of first reference, so the plan is deterministic.
//
// Phases:
//  1  translate every position; resident rows and invalid positions resolve
//     directly, host rows are parked in hot_indices as -2 - g;
//  1b build the union of host rows in an SLM hash table, keyed by g, valued
//     by the first position referencing it;
//  2  hot slots already holding a union row are hits;
//     walk the LRU order, compacting hits forward and evictables backward;
//  3  first references to non-hit entries take eviction slots (oldest first)
//     and are recorded in device_global_indices and the swap list;
//  4  every host position gets its entry's hot row;
//  5  write back the LRU: stale evictables, fresh misses, then hits (MRU).
class ResolveResidencyKernel : public xpu::SyclKernelConfigConvention {
 public:
  static constexpr int kWorkGroupSize = 512;

  explicit ResolveResidencyKernel(ResolveParams p) : p_(p) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    hash_keys_ = sycl::local_accessor<int32_t, 1>(p_.hash_size, cgh);
    hash_vals_ = sycl::local_accessor<int32_t, 1>(p_.hash_size, cgh);
    done_ = sycl::local_accessor<uint32_t, 1>((p_.hot_size + 31) / 32, cgh);
    lru_out_ = sycl::local_accessor<int16_t, 1>(p_.hot_size, cgh);
    union_size_ = sycl::local_accessor<int32_t, 1>(1, cgh);
  }

  void operator()(sycl::nd_item<1> item) const {
    const auto& p = p_;
    const auto group = item.get_group();
    const int tid = item.get_local_id(0);
    const int nthreads = item.get_local_range(0);
    const int first_row = item.get_group(0);
    const int num_rows = item.get_group_range(0);
    const int top_k = p.top_k;
    const int hot_size = p.hot_size;

    // Graph padding rows past num_valid_rows belong to no request.
    const int valid_rows = p.num_valid_rows != nullptr
                               ? sycl::min(*p.num_valid_rows, num_rows)
                               : num_rows;
    auto request_of = [&](int row) -> int32_t {
      if (p.request_ids == nullptr) return row;
      const int32_t request = p.request_ids[row];
      return row < valid_rows ? request : -1;
    };
    const int request_row = request_of(first_row);
    int state_row = request_row;
    if (p.request_state_indices != nullptr) {
      state_row = request_row >= 0 && request_row < p.request_state_count
                      ? p.request_state_indices[request_row]
                      : -1;
    }
    // A state past the allocated state rows has no hot-buffer region.
    if (state_row >= p.num_state_rows) state_row = -1;
    if (state_row < 0) {
      for (int i = tid; i < top_k; i += nthreads) {
        p.hot_indices[static_cast<int64_t>(first_row) * top_k + i] = -1;
        if (p.attention_indices != nullptr) {
          p.attention_indices
              [static_cast<int64_t>(first_row) * p.attention_row_stride + i] =
              -1;
        }
      }
      if (tid == 0) {
        if (p.valid_counts != nullptr) {
          p.valid_counts[first_row * p.valid_count_stride] = 0;
        }
        if (p.swap_counts != nullptr) p.swap_counts[first_row] = 0;
      }
      return;
    }
    // The first row of each contiguous run of a request's rows leads it.
    if (p.request_ids != nullptr && first_row > 0 &&
        request_of(first_row - 1) == request_row) {
      return;
    }
    int end_row = first_row + 1;
    if (p.request_ids != nullptr) {
      while (end_row < num_rows && request_of(end_row) == request_row) {
        ++end_row;
      }
    }
    int32_t* row_dgi = p.device_global_indices +
                       static_cast<int64_t>(state_row) * p.region_stride;
    int16_t* row_lru = p.lru_slots + static_cast<int64_t>(state_row) * hot_size;
    int32_t* run_hot = p.hot_indices + static_cast<int64_t>(first_row) * top_k;
    const int num_positions = (end_row - first_row) * top_k;

    // Phase 1.
    int host_positions = 0;
    for (int row = first_row; row < end_row; ++row) {
      int valid = 0;
      int host = 0;
      for (int i = tid; i < top_k; i += nthreads) {
        const int32_t token =
            p.global_indices
                [static_cast<int64_t>(row) * p.input_row_stride + i];
        int32_t resident_row;
        const int32_t g =
            translate(token, request_row, state_row, resident_row);
        valid += resident_row >= 0 || g >= 0;
        if (resident_row >= 0) {
          store_hot_index(row, i, resident_row);
        } else if (g < 0) {
          store_hot_index(row, i, -1);
        } else {
          p.hot_indices[static_cast<int64_t>(row) * top_k + i] = -2 - g;
          ++host;
        }
      }
      valid = sycl::reduce_over_group(group, valid, sycl::plus<int>());
      host_positions += sycl::reduce_over_group(group, host, sycl::plus<int>());
      if (tid == 0 && p.valid_counts != nullptr) {
        p.valid_counts[row * p.valid_count_stride] = valid;
      }
    }
    // Fully resident rows need no hot-buffer bookkeeping.
    if (host_positions == 0) {
      for (int row = first_row + tid; row < end_row; row += nthreads) {
        if (p.swap_counts != nullptr) p.swap_counts[row] = 0;
      }
      return;
    }

    // Phase 1b. A table slice sized to this request keeps single-row
    // requests cheap to initialize.
    const int table_size =
        sycl::min(p.hash_size, kHashLoadInverse * num_positions);
    for (int i = tid; i < table_size; i += nthreads) {
      hash_keys_[i] = kHashEmpty;
      hash_vals_[i] = std::numeric_limits<int32_t>::max();
    }
    if (tid == 0) union_size_[0] = 0;
    sycl::group_barrier(group);
    for (int pos = tid; pos < num_positions; pos += nthreads) {
      const int32_t stashed = run_hot[pos];
      if (stashed > -2) continue;
      const int32_t g = -2 - stashed;
      int32_t h = hash_slot(g, table_size);
      bool inserted = false;
      for (int probe = 0; probe < table_size; ++probe) {
        relaxed_atomic<int32_t, sycl::access::address_space::local_space> key(
            hash_keys_[h]);
        int32_t expected = kHashEmpty;
        if (key.compare_exchange_strong(expected, g)) {
          relaxed_atomic<int32_t, sycl::access::address_space::local_space>(
              union_size_[0])
              .fetch_add(1);
          inserted = true;
          break;
        }
        if (expected == g) {
          inserted = true;
          break;
        }
        h = next_slot(h, table_size);
      }
      if (inserted) {
        relaxed_atomic<int32_t, sycl::access::address_space::local_space>(
            hash_vals_[h])
            .fetch_min(pos);
      } else {
        relaxed_atomic<int32_t, sycl::access::address_space::local_space>(
            union_size_[0])
            .fetch_add(p.max_union_rows + 1);
      }
    }
    sycl::group_barrier(group);
    // Hash capacity can exceed the union bound; eviction slots cannot.
    if (union_size_[0] > p.max_union_rows) {
      if (tid == 0) fail_union_overflow();
      return;
    }

    // Phase 2: hits, in slot order so device_global_indices reads coalesce.
    const int num_words = (hot_size + 31) / 32;
    for (int w = tid; w < num_words; w += nthreads)
      done_[w] = 0;
    sycl::group_barrier(group);
    for (int slot = tid; slot < hot_size; slot += nthreads) {
      const int32_t g = row_dgi[slot];
      if (g < 0) continue;
      const int32_t h = find(g, table_size);
      if (h < 0) continue;
      hash_vals_[h] = kEntryHit | slot;
      relaxed_atomic<uint32_t, sycl::access::address_space::local_space>(
          done_[slot / 32])
          .fetch_or(1u << (slot % 32));
    }
    sycl::group_barrier(group);

    // LRU walk: hits forward, evictables backward.
    int total_hits = 0;
    int total_evictable = 0;
    for (int base = 0; base < hot_size; base += nthreads) {
      const int pos = base + tid;
      const bool in_range = pos < hot_size;
      const int16_t slot = in_range ? row_lru[pos] : int16_t(-1);
      // Corruption tripwire: lru is long-lived state; an out-of-range slot is
      // treated as no-hit, and phase 3 refuses to write through it.
      const bool is_hit = in_range && slot >= 0 && slot < hot_size &&
                          ((done_[slot / 32] >> (slot % 32)) & 1u);
      const bool is_evictable = in_range && !is_hit;
      const int hit_off = sycl::exclusive_scan_over_group(
          group, int(is_hit), sycl::plus<int>());
      const int evict_off = sycl::exclusive_scan_over_group(
          group, int(is_evictable), sycl::plus<int>());
      if (is_hit) lru_out_[total_hits + hit_off] = slot;
      if (is_evictable) {
        lru_out_[hot_size - 1 - (total_evictable + evict_off)] = slot;
      }
      total_hits +=
          sycl::reduce_over_group(group, int(is_hit), sycl::plus<int>());
      total_evictable +=
          sycl::reduce_over_group(group, int(is_evictable), sycl::plus<int>());
    }
    sycl::group_barrier(group);

    // Phase 3: misses in (row, top-k) order of first reference.
    int total_misses = 0;
    int loaded = 0;
    for (int base = 0; base < num_positions; base += nthreads) {
      const int pos = base + tid;
      int32_t g = -1;
      int32_t h = -1;
      bool is_miss = false;
      if (pos < num_positions) {
        const int32_t stashed = run_hot[pos];
        if (stashed < -1) {
          g = -2 - stashed;
          h = find(g, table_size);
          is_miss = hash_vals_[h] == pos;
        }
      }
      const int miss_off = sycl::exclusive_scan_over_group(
          group, int(is_miss), sycl::plus<int>());
      if (is_miss) {
        const int m = total_misses + miss_off;
        const int16_t evict_slot =
            m < total_evictable ? lru_out_[hot_size - 1 - m] : int16_t(-1);
        const int64_t compact = static_cast<int64_t>(first_row) * top_k + m;
        if (evict_slot < 0 || evict_slot >= p.region_stride) {
          // Resolve as invalid (-1, masked by attention): it re-misses on a
          // later step and its copy is skipped.
          hash_vals_[h] = kEntryInvalid;
          if (p.swap_host_physical_rows != nullptr) {
            p.swap_host_physical_rows[compact] = g;
            p.swap_device_physical_rows[compact] = -1;
          }
        } else {
          hash_vals_[h] = kEntryMiss | evict_slot;
          if (p.swap_host_physical_rows != nullptr) {
            p.swap_host_physical_rows[compact] = g;
            p.swap_device_physical_rows[compact] =
                physical_hot_row(request_row, evict_slot);
          }
          row_dgi[evict_slot] = g;
          ++loaded;
        }
      }
      total_misses +=
          sycl::reduce_over_group(group, int(is_miss), sycl::plus<int>());
    }
    loaded = sycl::reduce_over_group(group, loaded, sycl::plus<int>());
    sycl::group_barrier(group);

    if (p.swap_counts != nullptr) {
      for (int row = first_row + tid; row < end_row; row += nthreads) {
        const int remaining = total_misses - (row - first_row) * top_k;
        p.swap_counts[row] = sycl::clamp(remaining, 0, top_k);
      }
    }

    // Phase 4: every host position maps onto its entry's hot slot.
    int valid_refs = 0;
    for (int pos = tid; pos < num_positions; pos += nthreads) {
      const int32_t stashed = run_hot[pos];
      if (stashed > -2) continue;
      const int32_t entry = hash_vals_[find(-2 - stashed, table_size)];
      const int row = first_row + pos / top_k;
      if (entry & kEntryInvalid) {
        store_hot_index(row, pos % top_k, -1);
      } else {
        store_hot_index(
            row,
            pos % top_k,
            physical_hot_row(request_row, entry & kEntrySlotMask));
        ++valid_refs;
      }
    }
    if (p.stats != nullptr) {
      valid_refs =
          sycl::reduce_over_group(group, valid_refs, sycl::plus<int>());
      if (tid == 0) {
        using stat_ref = sycl::atomic_ref<
            uint64_t,
            sycl::memory_order::relaxed,
            sycl::memory_scope::device,
            sycl::access::address_space::global_space>;
        stat_ref(p.stats[0]).fetch_add(uint64_t(valid_refs - loaded));
        stat_ref(p.stats[1]).fetch_add(uint64_t(loaded));
      }
    }

    // Phase 5.
    const int remaining_evictable = hot_size - total_hits - total_misses;
    for (int i = tid; i < hot_size; i += nthreads) {
      int src;
      if (i < remaining_evictable) {
        src = hot_size - 1 - total_misses - i;
      } else if (i < remaining_evictable + total_misses) {
        src = hot_size - 1 - (i - remaining_evictable);
      } else {
        src = i - remaining_evictable - total_misses;
      }
      row_lru[i] = lru_out_[src];
    }
  }

 private:
  // Request-relative top-k position -> resident GPU row (-1 when the page is
  // not resident); returns the host row (-1 when not host-backed).
  int32_t translate(
      int32_t token,
      int32_t request_row,
      int32_t state_row,
      int32_t& resident_row) const {
    const auto& p = p_;
    int32_t g = token;
    resident_row = -1;
    if (p.source_block_table != nullptr) {
      const int32_t block = token >= 0 ? token / p.source_block_size : -1;
      if (request_row >= 0 && request_row < p.source_num_reqs && block >= 0 &&
          block < p.source_num_blocks) {
        const int32_t physical =
            p.source_block_table[request_row * p.source_bt_stride + block];
        g = physical > 0
                ? physical * p.source_block_size + token % p.source_block_size
                : -1;
      } else {
        g = -1;
      }
      if (p.resident_block_table != nullptr) {
        const int32_t rblock = token >= 0 ? token / p.resident_block_size : -1;
        if (state_row >= 0 && state_row < p.resident_num_reqs && rblock >= 0 &&
            rblock < p.resident_num_blocks) {
          const int32_t physical =
              p.resident_block_table[state_row * p.resident_bt_stride + rblock];
          // Block 0 marks a page read from the host.
          if (physical > 0) {
            resident_row = physical * p.resident_block_size +
                           token % p.resident_block_size;
          }
        }
      }
    }
    return g >= p.host_rows ? -1 : g;
  }

  int32_t physical_hot_row(int32_t request_row, int32_t slot) const {
    const auto& p = p_;
    const int32_t block =
        p.hot_block_table
            [request_row * p.hot_table_stride + slot / p.hot_block_size];
    return block * p.hot_block_size + slot % p.hot_block_size;
  }

  void store_hot_index(int row, int i, int32_t physical_row) const {
    const auto& p = p_;
    p.hot_indices[static_cast<int64_t>(row) * p.top_k + i] = physical_row;
    if (p.attention_indices != nullptr) {
      p.attention_indices[row * p.attention_row_stride + i] =
          physical_row < 0 ? -1
                           : static_cast<int32_t>(
                                 (physical_row / p.hot_block_size) *
                                     p.attention_block_stride +
                                 physical_row % p.hot_block_size);
    }
  }

  // Slot of a key known to be in the table, or -1.
  int32_t find(int32_t g, int32_t table_size) const {
    int32_t h = hash_slot(g, table_size);
    for (int probe = 0; probe < table_size; ++probe) {
      const int32_t key = hash_keys_[h];
      if (key == g) return h;
      if (key == kHashEmpty) return -1;
      h = next_slot(h, table_size);
    }
    return -1;
  }

  ResolveParams p_;
  sycl::local_accessor<int32_t, 1> hash_keys_;
  sycl::local_accessor<int32_t, 1> hash_vals_;
  sycl::local_accessor<uint32_t, 1> done_;
  sycl::local_accessor<int16_t, 1> lru_out_;
  sycl::local_accessor<int32_t, 1> union_size_;
};

// One work-group per (written token, index group): drop the group's hot copy
// of the token's rewritten host slot.
class InvalidateWrittenSlotsKernel {
 public:
  InvalidateWrittenSlotsKernel(
      const int64_t* tables,
      const int32_t* request_state_indices,
      const int32_t* req_id_per_token,
      const int64_t* written_slots,
      int64_t num_request_ids,
      int64_t num_state_rows,
      int64_t region_stride)
      : tables_(tables),
        request_state_indices_(request_state_indices),
        req_id_per_token_(req_id_per_token),
        written_slots_(written_slots),
        num_request_ids_(num_request_ids),
        num_state_rows_(num_state_rows),
        region_stride_(region_stride) {}

  void operator()(sycl::nd_item<2> item) const {
    const int64_t token = item.get_group(0);
    const int32_t req = req_id_per_token_[token];
    if (req < 0 || req >= num_request_ids_) return;
    const int32_t state = request_state_indices_[req];
    const int64_t written = written_slots_[token];
    if (state < 0 || state >= num_state_rows_ || written < 0 ||
        written > std::numeric_limits<int32_t>::max()) {
      return;
    }
    const auto slot = static_cast<int32_t>(written);
    // The table address arrives as int64 bits.
    int32_t* row = reinterpret_cast<int32_t*>(static_cast<uintptr_t>(
                       static_cast<uint64_t>(tables_[item.get_group(1)]))) +
                   static_cast<int64_t>(state) * region_stride_;
    // Work-groups of other tokens of the same request scan the same row and
    // may clear its entries concurrently. They only ever store -1, so relaxed
    // atomic accesses suffice to make the scan race free.
    for (int64_t i = item.get_local_id(1); i < region_stride_;
         i += item.get_local_range(1)) {
      sycl::atomic_ref<
          int32_t,
          sycl::memory_order::relaxed,
          sycl::memory_scope::device,
          sycl::access::address_space::global_space>
          entry(row[i]);
      if (entry.load() == slot) entry.store(-1);
    }
  }

 private:
  const int64_t* tables_;
  const int32_t* request_state_indices_;
  const int32_t* req_id_per_token_;
  const int64_t* written_slots_;
  int64_t num_request_ids_;
  int64_t num_state_rows_;
  int64_t region_stride_;
};

bool is_usm_host(const torch::Tensor& t, sycl::queue& queue) {
  return t.device().is_cpu() &&
         vllm::xpu::isUsmHostMemory(
             t.const_data_ptr(), t.nbytes(), queue.get_context());
}

int64_t
check_2d_rows(const torch::Tensor& t, const char* name, int64_t row_bytes) {
  TORCH_CHECK(
      t.dim() == 2 && t.is_contiguous(), name, " must be contiguous 2D");
  TORCH_CHECK(
      t.size(1) * t.element_size() == row_bytes, name, " row width mismatch");
  return t.size(0);
}

// [num_blocks, block_size, row] with contiguous rows; returns row bytes.
int64_t check_hot_cache(const torch::Tensor& hot_cache) {
  TORCH_CHECK(hot_cache.is_xpu(), "hot_cache must be on XPU");
  TORCH_CHECK(
      hot_cache.dim() == 3,
      "hot_cache must be [num_blocks, block_size, row_width]");
  const int64_t row_bytes = hot_cache.size(-1) * hot_cache.element_size();
  TORCH_CHECK(row_bytes % 16 == 0, "KV rows must be 16-byte aligned");
  TORCH_CHECK(
      hot_cache.stride(2) == 1 &&
          hot_cache.stride(1) * hot_cache.element_size() == row_bytes,
      "hot-cache rows must be contiguous");
  return row_bytes;
}

void check_int32_xpu(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(
      t.is_xpu() && t.scalar_type() == at::kInt && t.is_contiguous(),
      name,
      " must be a contiguous int32 XPU tensor");
}

template <bool kCompact>
void launch_gather(
    const torch::Tensor& host_cache,
    torch::Tensor& hot_cache,
    const torch::Tensor& global_indices,
    const torch::Tensor& hot_indices,
    const torch::Tensor& mask_or_counts,
    int work_group_size,
    sycl::range<2> groups) {
  const int64_t row_bytes = check_hot_cache(hot_cache);
  GatherParams p{};
  p.host_cache = static_cast<const char*>(host_cache.const_data_ptr());
  p.hot_cache = static_cast<char*>(hot_cache.data_ptr());
  p.global_indices = global_indices.const_data_ptr<int32_t>();
  p.hot_indices = hot_indices.const_data_ptr<int32_t>();
  p.mask_or_counts = mask_or_counts.const_data_ptr<int32_t>();
  p.host_rows = check_2d_rows(host_cache, "host_cache", row_bytes);
  p.hot_block_size = static_cast<int32_t>(hot_cache.size(1));
  p.hot_rows = hot_cache.size(0) * p.hot_block_size;
  p.row_bytes = row_bytes;
  p.hot_block_stride = hot_cache.stride(0) * hot_cache.element_size();
  p.top_k = static_cast<int32_t>(global_indices.size(1));
  p.num_rows = static_cast<int32_t>(global_indices.size(0));
  const at::DeviceGuard device_guard(hot_cache.device());
  auto& queue = vllm::xpu::vllmGetQueue();
  const sycl::range<2> local(1, work_group_size);
  xpu::sycl_kernel_submit(
      queue,
      sycl::nd_range<2>(groups * local, local),
      GatherKernel<kCompact>(p));
  // The kernel reads host_cache after this returns: keep the caching host
  // allocator from reusing its block until then. Other memory is ignored.
  const auto& host_ptr = host_cache.storage().data_ptr();
  at::getHostAllocator(at::kXPU)->record_event(
      host_ptr.get(), host_ptr.get_context(), c10::xpu::getCurrentXPUStream());
}

}  // namespace hisparse
}  // namespace vllm

void hisparse_gather_plan(
    const torch::Tensor& host_cache,
    torch::Tensor& hot_cache,
    const torch::Tensor& global_indices,
    const torch::Tensor& hot_indices,
    const torch::Tensor& miss_mask) {
  using namespace vllm::hisparse;
  TORCH_CHECK(
      is_usm_host(host_cache, vllm::xpu::vllmGetQueue()),
      "host_cache must be pinned (USM host) CPU memory");
  check_int32_xpu(global_indices, "global_indices");
  check_int32_xpu(hot_indices, "hot_indices");
  check_int32_xpu(miss_mask, "miss_mask");
  TORCH_CHECK(global_indices.dim() == 2, "global_indices must be 2D");
  TORCH_CHECK(
      hot_indices.sizes() == global_indices.sizes() &&
          miss_mask.sizes() == global_indices.sizes(),
      "hot_indices/miss_mask must match global_indices");
  const int64_t num_rows = global_indices.size(0);
  const int64_t top_k = global_indices.size(1);
  if (num_rows == 0 || top_k == 0) return;
  // Interleave columns over enough work-groups per row to keep outstanding
  // host reads high even for the staging plan's single row.
  constexpr int kWorkGroupSize = 512;
  constexpr int kNumSubGroups = kWorkGroupSize / kSubGroupSize;
  constexpr int64_t kTargetGroups = 256;
  const int64_t max_chunks = (top_k + kNumSubGroups - 1) / kNumSubGroups;
  const int64_t chunks =
      std::min(max_chunks, std::max<int64_t>(1, kTargetGroups / num_rows));
  launch_gather<false>(
      host_cache,
      hot_cache,
      global_indices,
      hot_indices,
      miss_mask,
      kWorkGroupSize,
      sycl::range<2>(num_rows, chunks));
}

void hisparse_gather_compact(
    const torch::Tensor& host_cache,
    torch::Tensor& hot_cache,
    const torch::Tensor& miss_global_indices,
    const torch::Tensor& miss_hot_indices,
    const torch::Tensor& miss_counts) {
  using namespace vllm::hisparse;
  TORCH_CHECK(
      is_usm_host(host_cache, vllm::xpu::vllmGetQueue()),
      "host_cache must be pinned (USM host) CPU memory");
  check_int32_xpu(miss_global_indices, "miss_global_indices");
  check_int32_xpu(miss_hot_indices, "miss_hot_indices");
  check_int32_xpu(miss_counts, "miss_counts");
  TORCH_CHECK(
      miss_global_indices.dim() == 2 &&
          miss_hot_indices.sizes() == miss_global_indices.sizes() &&
          miss_counts.numel() >= miss_global_indices.size(0),
      "compact miss plan tensors must match");
  const int64_t num_rows = miss_global_indices.size(0);
  if (num_rows == 0 || miss_global_indices.size(1) == 0) return;
  constexpr int kWorkGroupSize = 256;
  constexpr int64_t kTargetGroups = 64;
  const int64_t chunks =
      std::min<int64_t>(8, std::max<int64_t>(1, kTargetGroups / num_rows));
  // Keep copy occupancy bounded when speculative decoding adds rows.
  launch_gather<true>(
      host_cache,
      hot_cache,
      miss_global_indices,
      miss_hot_indices,
      miss_counts,
      kWorkGroupSize,
      sycl::range<2>(std::min(num_rows, kTargetGroups), chunks));
}

void hisparse_invalidate_written_slots(
    const torch::Tensor& device_global_indices_ptrs,
    const torch::Tensor& request_state_indices,
    const torch::Tensor& req_id_per_token,
    const torch::Tensor& written_slots,
    int64_t num_state_rows,
    int64_t region_stride) {
  using namespace vllm::hisparse;
  TORCH_CHECK(
      device_global_indices_ptrs.is_xpu() &&
          device_global_indices_ptrs.scalar_type() == at::kLong &&
          device_global_indices_ptrs.dim() == 1 &&
          device_global_indices_ptrs.is_contiguous(),
      "device_global_indices_ptrs must be a contiguous 1D int64 XPU tensor of "
      "[max_num_reqs, region_stride] int32 table addresses");
  check_int32_xpu(request_state_indices, "request_state_indices");
  check_int32_xpu(req_id_per_token, "req_id_per_token");
  TORCH_CHECK(
      written_slots.is_xpu() && written_slots.scalar_type() == at::kLong &&
          written_slots.dim() == 1 && written_slots.is_contiguous(),
      "written_slots must be a contiguous 1D int64 XPU tensor");
  TORCH_CHECK(
      req_id_per_token.numel() == written_slots.numel(),
      "req_id_per_token and written_slots must have equal length");
  const int64_t num_tokens = written_slots.numel();
  const int64_t num_groups = device_global_indices_ptrs.numel();
  if (num_tokens == 0 || num_groups == 0 || num_state_rows == 0 ||
      region_stride == 0) {
    return;
  }
  constexpr int kWorkGroupSize = 256;
  const at::DeviceGuard device_guard(written_slots.device());
  auto& queue = vllm::xpu::vllmGetQueue();
  const sycl::range<2> local(1, kWorkGroupSize);
  vllm::xpu::sycl_kernel_submit(
      queue,
      sycl::nd_range<2>(sycl::range<2>(num_tokens, num_groups) * local, local),
      InvalidateWrittenSlotsKernel(
          device_global_indices_ptrs.const_data_ptr<int64_t>(),
          request_state_indices.const_data_ptr<int32_t>(),
          req_id_per_token.const_data_ptr<int32_t>(),
          written_slots.const_data_ptr<int64_t>(),
          request_state_indices.numel(),
          num_state_rows,
          region_stride));
}

void hisparse_resolve_residency(
    const torch::Tensor& host_cache,
    torch::Tensor& hot_cache,
    const torch::Tensor& hot_block_table,
    const torch::Tensor& global_indices,
    torch::Tensor& hot_indices,
    torch::Tensor& device_global_indices,
    torch::Tensor& lru_slots,
    const std::optional<torch::Tensor>& request_state_indices,
    int64_t region_stride,
    int64_t max_union_rows,
    const std::optional<torch::Tensor>& stats,
    const std::optional<torch::Tensor>& attention_indices,
    int64_t attention_block_stride,
    const std::optional<torch::Tensor>& request_ids,
    const std::optional<torch::Tensor>& source_block_table,
    int64_t source_block_size,
    const std::optional<torch::Tensor>& valid_counts,
    const std::optional<torch::Tensor>& swap_host_physical_rows,
    const std::optional<torch::Tensor>& swap_device_physical_rows,
    const std::optional<torch::Tensor>& swap_counts,
    const std::optional<torch::Tensor>& resident_block_table,
    int64_t resident_block_size,
    const std::optional<torch::Tensor>& num_valid_rows) {
  using namespace vllm::hisparse;
  TORCH_CHECK(host_cache.device().is_cpu(), "host_cache must be CPU memory");
  const int64_t row_bytes = check_hot_cache(hot_cache);
  TORCH_CHECK(
      hot_block_table.is_xpu() && hot_block_table.scalar_type() == at::kInt &&
          hot_block_table.dim() == 2 && hot_block_table.stride(1) == 1,
      "hot_block_table must be a row-major 2D int32 XPU tensor");
  TORCH_CHECK(
      global_indices.is_xpu() && global_indices.scalar_type() == at::kInt &&
          global_indices.dim() == 2 && global_indices.stride(1) == 1,
      "global_indices must be a row-major 2D int32 XPU tensor");
  check_int32_xpu(hot_indices, "hot_indices");
  check_int32_xpu(device_global_indices, "device_global_indices");
  TORCH_CHECK(
      lru_slots.is_xpu() && lru_slots.scalar_type() == at::kShort &&
          lru_slots.dim() == 2 && lru_slots.is_contiguous() &&
          lru_slots.size(0) == device_global_indices.size(0),
      "lru_slots must be contiguous int16 with one row per request state");
  const int64_t num_rows = global_indices.size(0);
  const int64_t top_k = global_indices.size(1);
  const int64_t hot_size = lru_slots.size(1);
  TORCH_CHECK(
      hot_indices.sizes() == global_indices.sizes(),
      "hot_indices must have one row per launch row");
  TORCH_CHECK(hot_size >= top_k, "hot buffer size must be >= top_k");
  TORCH_CHECK(hot_size <= 32768, "hot buffer size must fit int16 slots");
  TORCH_CHECK(
      region_stride == hot_size &&
          device_global_indices.size(1) == region_stride,
      "region_stride must match the LRU size and device_global_indices");
  const int64_t hot_block_size = hot_cache.size(1);
  TORCH_CHECK(
      hot_block_table.size(1) >=
          (region_stride + hot_block_size - 1) / hot_block_size,
      "hot_block_table has too few columns");
  TORCH_CHECK(
      max_union_rows > 0 && max_union_rows <= hot_size,
      "max_union_rows must be in [1, hot_size]");

  ResolveParams p{};
  p.hot_block_table = hot_block_table.const_data_ptr<int32_t>();
  p.global_indices = global_indices.const_data_ptr<int32_t>();
  p.hot_indices = hot_indices.data_ptr<int32_t>();
  p.device_global_indices = device_global_indices.data_ptr<int32_t>();
  p.lru_slots = lru_slots.data_ptr<int16_t>();
  p.num_state_rows = static_cast<int32_t>(device_global_indices.size(0));
  p.host_rows = check_2d_rows(host_cache, "host_cache", row_bytes);
  p.hot_table_stride = hot_block_table.stride(0);
  p.hot_block_size = static_cast<int32_t>(hot_block_size);
  p.top_k = static_cast<int32_t>(top_k);
  p.hot_size = static_cast<int32_t>(hot_size);
  p.max_union_rows = static_cast<int32_t>(max_union_rows);
  p.region_stride = region_stride;
  p.input_row_stride = global_indices.stride(0);

  TORCH_CHECK(
      request_ids.has_value() == source_block_table.has_value(),
      "request_ids and source_block_table must be provided together");
  if (source_block_table.has_value()) {
    const auto& req = request_ids.value();
    const auto& table = source_block_table.value();
    check_int32_xpu(req, "request_ids");
    TORCH_CHECK(req.numel() >= num_rows, "request_ids needs one entry per row");
    TORCH_CHECK(
        table.is_xpu() && table.scalar_type() == at::kInt && table.dim() == 2 &&
            table.stride(1) == 1,
        "source_block_table must be a row-major 2D int32 XPU tensor");
    TORCH_CHECK(source_block_size > 0, "source_block_size must be positive");
    p.request_ids = req.const_data_ptr<int32_t>();
    p.source_block_table = table.const_data_ptr<int32_t>();
    p.source_bt_stride = table.stride(0);
    p.source_num_reqs = static_cast<int32_t>(table.size(0));
    p.source_num_blocks = static_cast<int32_t>(table.size(1));
    p.source_block_size = static_cast<int32_t>(source_block_size);
  }
  if (num_valid_rows.has_value()) {
    TORCH_CHECK(request_ids.has_value(), "num_valid_rows requires request_ids");
    check_int32_xpu(num_valid_rows.value(), "num_valid_rows");
    TORCH_CHECK(
        num_valid_rows->numel() == 1, "num_valid_rows must have one element");
    p.num_valid_rows = num_valid_rows->const_data_ptr<int32_t>();
  }
  TORCH_CHECK(
      hot_block_table.size(0) >=
          (p.request_ids != nullptr ? p.source_num_reqs : num_rows),
      "hot_block_table has too few rows");
  if (resident_block_table.has_value()) {
    const auto& table = resident_block_table.value();
    TORCH_CHECK(
        source_block_table.has_value(),
        "resident lookup requires request_ids and source_block_table");
    TORCH_CHECK(
        table.is_xpu() && table.scalar_type() == at::kInt && table.dim() == 2 &&
            table.stride(1) == 1,
        "resident_block_table must be a row-major 2D int32 XPU tensor");
    TORCH_CHECK(
        resident_block_size == hot_block_size,
        "resident and hot block sizes must match");
    p.resident_block_table = table.const_data_ptr<int32_t>();
    p.resident_bt_stride = table.stride(0);
    p.resident_num_reqs = static_cast<int32_t>(table.size(0));
    p.resident_num_blocks = static_cast<int32_t>(table.size(1));
    p.resident_block_size = static_cast<int32_t>(resident_block_size);
  }
  if (valid_counts.has_value()) {
    const auto& counts = valid_counts.value();
    TORCH_CHECK(
        counts.is_xpu() && counts.scalar_type() == at::kInt &&
            counts.dim() == 1 && counts.size(0) == num_rows,
        "valid_counts must be int32 on XPU with one entry per row");
    p.valid_counts = counts.data_ptr<int32_t>();
    p.valid_count_stride = counts.stride(0);
  }
  const bool has_swaps = swap_host_physical_rows.has_value();
  TORCH_CHECK(
      has_swaps == swap_device_physical_rows.has_value() &&
          has_swaps == swap_counts.has_value(),
      "compact swap tensors must be provided together");
  if (has_swaps) {
    check_int32_xpu(swap_host_physical_rows.value(), "swap_host_physical_rows");
    check_int32_xpu(
        swap_device_physical_rows.value(), "swap_device_physical_rows");
    check_int32_xpu(swap_counts.value(), "swap_counts");
    TORCH_CHECK(
        swap_host_physical_rows->sizes() == global_indices.sizes() &&
            swap_device_physical_rows->sizes() == global_indices.sizes() &&
            swap_counts->numel() >= num_rows,
        "compact swaps must match global_indices");
    p.swap_host_physical_rows = swap_host_physical_rows->data_ptr<int32_t>();
    p.swap_device_physical_rows =
        swap_device_physical_rows->data_ptr<int32_t>();
    p.swap_counts = swap_counts->data_ptr<int32_t>();
  }
  if (request_state_indices.has_value()) {
    check_int32_xpu(request_state_indices.value(), "request_state_indices");
    p.request_state_indices = request_state_indices->const_data_ptr<int32_t>();
    p.request_state_count =
        static_cast<int32_t>(request_state_indices->numel());
  } else {
    TORCH_CHECK(
        device_global_indices.size(0) >= num_rows,
        "device_global_indices has too few rows");
  }
  if (stats.has_value()) {
    const auto& st = stats.value();
    TORCH_CHECK(
        st.is_xpu() && st.is_contiguous() && st.dim() == 1 &&
            st.scalar_type() == at::kUInt64 && st.numel() == 2,
        "stats must be a contiguous two-element uint64 XPU tensor");
    p.stats = static_cast<uint64_t*>(st.data_ptr());
  }
  if (attention_indices.has_value()) {
    const auto& indices = attention_indices.value();
    TORCH_CHECK(
        indices.is_xpu() && indices.scalar_type() == at::kInt &&
            indices.dim() == 2 && indices.size(0) == num_rows &&
            indices.size(1) == top_k && indices.stride(1) == 1,
        "attention_indices must be row-major int32 matching global_indices");
    TORCH_CHECK(
        attention_block_stride >= hot_block_size,
        "attention block stride must cover one hot block");
    p.attention_indices = indices.data_ptr<int32_t>();
    p.attention_row_stride = indices.stride(0);
    p.attention_block_stride = attention_block_stride;
  }
  if (num_rows == 0 || top_k == 0) return;

  const at::DeviceGuard device_guard(hot_cache.device());
  auto& queue = vllm::xpu::vllmGetQueue();
  const int64_t slm_bytes = static_cast<int64_t>(
      queue.get_device().get_info<sycl::info::device::local_mem_size>());
  const int64_t fixed_bytes =
      sizeof(uint32_t) * ((hot_size + 31) / 32) + sizeof(int16_t) * hot_size +
      sizeof(int32_t) + 256;  // slack for runtime / group-algorithm scratch
  // Signed divisor: a negative budget must fail the check below.
  const int64_t max_hash =
      (slm_bytes - fixed_bytes) / static_cast<int64_t>(2 * sizeof(int32_t));
  TORCH_CHECK(
      max_hash >= max_union_rows + 1,
      "HiSparse device_buffer_size=",
      hot_size,
      " needs more shared local memory than the device allows to resolve "
      "residency; lower device_buffer_size or the number of speculative "
      "tokens.");
  // Keep the table sparse when possible.
  p.hash_size = static_cast<int32_t>(
      std::min<int64_t>(kHashLoadInverse * max_union_rows + 1, max_hash));

  constexpr int kWG = ResolveResidencyKernel::kWorkGroupSize;
  vllm::xpu::sycl_kernel_submit(
      queue, sycl::nd_range<1>(num_rows * kWG, kWG), ResolveResidencyKernel(p));
}
