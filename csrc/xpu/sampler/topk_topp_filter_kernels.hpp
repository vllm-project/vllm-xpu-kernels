// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <type_traits>

namespace vllm::xpu::topk_topp_filter_impl {

constexpr int max_group_size = 512;
constexpr int sub_group_size = 16;
constexpr int VEC_SIZE = 16;

constexpr int kCandidatesPerWorkItem = 4;
constexpr int kMaxKForCandidateSearch = 128;
constexpr float kHighTopP = 0.999f;

template <bool write_back = false, typename F>
inline void for_each_logit(
    sycl::nd_item<1> item,
    std::conditional_t<write_back, float*, const float*> row,
    int vocab,
    F visit) {
  if (vocab < max_group_size) {
    const int col = item.get_local_linear_id();
    if (col < vocab) {
      if constexpr (write_back) {
        row[col] = visit(row[col], col);
      } else {
        visit(row[col], col);
      }
    }
    return;
  }

  namespace syclex = sycl::ext::oneapi::experimental;
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id();
  constexpr int tile = sub_group_size * VEC_SIZE;
  int base = sg.get_group_linear_id() * tile;
  for (; base + tile <= vocab; base += max_group_size * VEC_SIZE) {
    float values[VEC_SIZE];
    syclex::group_load(
        sg,
        row + base,
        sycl::span<float, VEC_SIZE>{values, VEC_SIZE},
        syclex::properties{syclex::data_placement_striped});
#pragma unroll
    for (int i = 0; i < VEC_SIZE; ++i) {
      const int col = base + lane + i * sub_group_size;
      if constexpr (write_back) {
        values[i] = visit(values[i], col);
      } else {
        visit(values[i], col);
      }
    }
    if constexpr (write_back) {
      syclex::group_store(
          sg,
          sycl::span<const float, VEC_SIZE>{values, VEC_SIZE},
          row + base,
          syclex::properties{syclex::data_placement_striped});
    }
  }
  for (int col = base + lane; col < vocab; col += sub_group_size) {
    if constexpr (write_back) {
      row[col] = visit(row[col], col);
    } else {
      visit(row[col], col);
    }
  }
}

inline uint32_t ordered_key(float value) {
  const auto bits = sycl::bit_cast<uint32_t>(value == 0.0f ? 0.0f : value);
  return bits ^ ((bits >> 31) != 0 ? 0xffffffffu : 0x80000000u);
}

inline float from_ordered_key(uint32_t key) {
  return sycl::bit_cast<float>(key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu));
}

struct Cutoff {
  uint32_t key;
  int last;

  bool keeps(uint32_t candidate, int index) const {
    return candidate > key || (candidate == key && index <= last);
  }
};

inline int compact(
    sycl::nd_item<1> item,
    const float* row,
    int vocab,
    uint32_t low,
    uint32_t high,
    Cutoff lower,
    float* candidates,
    int* indices,
    int* count) {
  const int local_id = item.get_local_linear_id();
  const int capacity = item.get_local_range(0) * kCandidatesPerWorkItem;
  auto group = item.get_group();
  if (local_id == 0) *count = 0;
  sycl::group_barrier(group);
  sycl::atomic_ref<
      int,
      sycl::memory_order::relaxed,
      sycl::memory_scope::work_group,
      sycl::access::address_space::local_space>
      next(*count);
  for_each_logit(item, row, vocab, [&](float value, int col) {
    const uint32_t key = ordered_key(value);
    if (key >= low && key <= high && lower.keeps(key, col) &&
        value != -INFINITY) {
      const int slot = next.fetch_add(1);
      if (slot < capacity) {
        candidates[slot] = value;
        indices[slot] = col;
      }
    }
  });
  sycl::group_barrier(group);
  return *count;
}

inline int find_tie_boundary(
    sycl::nd_item<1> item,
    const float* row,
    int vocab,
    uint32_t key,
    int rank,
    int limit) {
  auto group = item.get_group();
  const int local_id = item.get_local_linear_id();
  const int group_size = item.get_local_range(0);
  if (rank == 1) {
    int first = vocab;
    for (int col = local_id; col <= limit; col += group_size) {
      if (ordered_key(row[col]) == key) {
        first = col;
        break;
      }
    }
    return sycl::reduce_over_group(group, first, sycl::minimum<>());
  }
  const int span = sycl::min(limit + 1, vocab);
  const int slice_size = (span + group_size - 1) / group_size;
  const int begin = local_id * slice_size;
  const int end = sycl::min(begin + slice_size, span);
  int matches = 0;
  for (int col = begin; col < end; ++col) {
    matches += ordered_key(row[col]) == key;
  }
  const int before =
      sycl::exclusive_scan_over_group(group, matches, sycl::plus<>());
  int boundary = vocab;
  if (before < rank && rank <= before + matches) {
    int remaining = rank - before;
    for (int col = begin; col < end; ++col) {
      if (ordered_key(row[col]) == key && --remaining == 0) {
        boundary = col;
        break;
      }
    }
  }
  boundary = sycl::reduce_over_group(group, boundary, sycl::minimum<>());
  return boundary == vocab ? limit : boundary;
}

struct ProbabilityTarget {
  float p;
  float row_max;
};

template <typename Mass = float, typename Target>
inline Cutoff select_cutoff(
    sycl::nd_item<1> item,
    const float* row,
    int vocab,
    uint32_t low,
    uint32_t high,
    Target target,
    Cutoff lower,
    float* candidates,
    int* indices,
    int candidate_count,
    int* count) {
  constexpr bool weighted = std::is_same_v<Target, ProbabilityTarget>;
  static_assert(weighted || std::is_same_v<Target, int>);
  constexpr int kRadixBits = 2;
  constexpr int kBuckets = 1 << kRadixBits;
  constexpr uint32_t kBucketMask = kBuckets - 1;
  auto group = item.get_group();
  const int local_id = item.get_local_linear_id();
  const int group_size = item.get_local_range(0);
  const int capacity = group_size * kCandidatesPerWorkItem;
  const int start = low == high ? 0 : (31 - sycl::clz(low ^ high));
  int shift = weighted ? sycl::max(start - kRadixBits + 1, 0)
                       : start / kRadixBits * kRadixBits;
  uint32_t prefix_mask = ~((kBucketMask << shift) | ((1u << shift) - 1u));
  uint32_t prefix = high & prefix_mask;
  Mass remaining = 0;
  if constexpr (!weighted) remaining = static_cast<Mass>(target);
  bool first = true;
  Mass selected_mass = 0;
  while (shift >= 0) {
    const uint32_t digit_mask = kBucketMask << shift;
    Mass bins[kBuckets] = {};
    int populations[kBuckets] = {};
    uint32_t min_keys[kBuckets];
    uint32_t max_keys[kBuckets] = {};
#pragma unroll
    for (int i = 0; i < kBuckets; ++i)
      min_keys[i] = UINT32_MAX;
    const auto visit = [&](float value, int col) {
      const uint32_t key = ordered_key(value);
      if ((key & prefix_mask) != prefix || !lower.keeps(key, col) ||
          value == -INFINITY) {
        return;
      }
      const int digit = (key >> shift) & kBucketMask;
      float weight = 1.0f;
      if constexpr (weighted) {
        weight = sycl::native::exp(value - target.row_max);
      }
      // Update only the selected bucket, keeping its index compile-time.
      const auto add = [&](auto bucket) {
        constexpr int i = decltype(bucket)::value;
        bins[i] += static_cast<Mass>(weight);
        if constexpr (weighted) {
          ++populations[i];
          min_keys[i] = sycl::min(min_keys[i], key);
          max_keys[i] = sycl::max(max_keys[i], key);
        }
      };
      switch (digit) {
        case 0:
          add(std::integral_constant<int, 0>{});
          break;
        case 1:
          add(std::integral_constant<int, 1>{});
          break;
        case 2:
          add(std::integral_constant<int, 2>{});
          break;
        default:
          add(std::integral_constant<int, 3>{});
          break;
      }
    };
    const int size = candidate_count ? candidate_count : vocab;
    if (candidate_count) {
      for (int col = local_id; col < size; col += group_size) {
        visit(candidates[col], indices[col]);
      }
    } else {
      for_each_logit(item, row, vocab, visit);
    }

#pragma unroll
    for (int i = 0; i < kBuckets; ++i) {
      bins[i] = sycl::reduce_over_group(group, bins[i], sycl::plus<>());
    }
    if constexpr (weighted) {
      if (first) {
        remaining = static_cast<Mass>(target.p) *
                    ((bins[3] + bins[2]) + (bins[1] + bins[0]));
        first = false;
      }
    }
    remaining = sycl::fmax(remaining, Mass{0});
    int choice = -1;
    for (int digit = kBuckets - 1; digit >= 0; --digit) {
      if (bins[digit] > 0.0f && remaining <= bins[digit]) {
        choice = digit;
        break;
      }
      remaining -= bins[digit];
    }
    if (choice < 0) {
      if constexpr (!weighted) {
        // An exhausted small-k candidate list requires a full-row retry.
        if (candidate_count) return lower;
      }
      return prefix > lower.key ? Cutoff{prefix, vocab - 1} : lower;
    }
    selected_mass = bins[choice];
    prefix |= static_cast<uint32_t>(choice) << shift;
    prefix_mask |= digit_mask;
    if constexpr (weighted) {
      const uint32_t min_key =
          sycl::reduce_over_group(group, min_keys[choice], sycl::minimum<>());
      const uint32_t max_key =
          sycl::reduce_over_group(group, max_keys[choice], sycl::maximum<>());
      if (min_key == max_key) {
        prefix = max_key;
        break;
      }
      // Skip common digits without dropping fixed bits when the next digit
      // overlaps.
      shift = sycl::max(
          32 - kRadixBits - static_cast<int>(sycl::clz(min_key ^ max_key)), 0);
      prefix_mask |= ~((kBucketMask << shift) | ((1u << shift) - 1u));
      prefix = max_key & prefix_mask;
      if (!candidate_count && shift >= 4 && vocab > capacity) {
        // Avoid another global scan unless the selected bin fits in scratch.
        const int population =
            sycl::reduce_over_group(group, populations[choice], sycl::plus<>());
        if (population <= capacity) {
          const int candidates_found = compact(
              item,
              row,
              vocab,
              min_key,
              max_key,
              lower,
              candidates,
              indices,
              count);
          if (candidates_found <= capacity) candidate_count = candidates_found;
        }
      }
    } else {
      if (selected_mass == 1.0f && shift > 0) {
        uint32_t selected = 0;
        for (int col = local_id; col < size; col += group_size) {
          const uint32_t key =
              ordered_key(candidate_count ? candidates[col] : row[col]);
          if ((key & prefix_mask) == prefix) selected = key;
        }
        return {
            sycl::reduce_over_group(group, selected, sycl::maximum<>()),
            vocab - 1};
      }
      shift -= kRadixBits;
    }
  }

  int keep = static_cast<int>(remaining);
  if constexpr (weighted) {
    const float weight =
        sycl::native::exp(from_ordered_key(prefix) - target.row_max);
    keep = static_cast<int>(sycl::ceil(remaining / weight));
    if (static_cast<Mass>(keep) * weight >= selected_mass) {
      return {prefix, prefix == lower.key ? lower.last : vocab - 1};
    }
  } else if (selected_mass <= remaining) {
    return {prefix, vocab - 1};
  }
  const int limit = prefix == lower.key ? lower.last : vocab - 1;
  return {
      prefix,
      find_tie_boundary(item, row, vocab, prefix, sycl::max(keep, 1), limit)};
}

inline void mask_row(
    sycl::nd_item<1> item,
    float* row,
    int vocab,
    Cutoff cutoff,
    const float* candidates,
    const int* indices,
    int candidate_count) {
  const int local_id = item.get_local_linear_id();
  const int group_size = item.get_local_range(0);
  if (candidate_count) {
    // The small-k path has every survivor in local memory.
#pragma unroll 4
    for (int col = local_id; col < vocab; col += group_size) {
      row[col] = -INFINITY;
    }
    sycl::group_barrier(item.get_group());
    for (int i = local_id; i < candidate_count; i += group_size) {
      const float value = candidates[i];
      const int col = indices[i];
      if (value != -INFINITY && cutoff.keeps(ordered_key(value), col)) {
        row[col] = value;
      }
    }
    return;
  }

  const float threshold = from_ordered_key(cutoff.key);
  for_each_logit<true>(item, row, vocab, [&](float value, int col) {
    return value > threshold || (value == threshold && col <= cutoff.last)
               ? value
               : -INFINITY;
  });
}

struct FilterScratch {
  float* candidates;
  int* indices;
  int* count;
};

struct RowCandidates {
  float min_val = INFINITY;
  float max_val = -INFINITY;
  float discarded = -INFINITY;
  int count = 0;
};

inline RowCandidates prepare_row_candidates(
    sycl::nd_item<1> item,
    const float* row,
    int vocab,
    bool try_fast_k,
    FilterScratch scratch) {
  const auto group = item.get_group();
  const int local_id = item.get_local_linear_id();
  const int group_size = item.get_local_range(0);
  RowCandidates result;
  if (try_fast_k) {
    std::array<float, kCandidatesPerWorkItem> best;
    best.fill(-INFINITY);
    int best_indices[kCandidatesPerWorkItem] = {};
    for_each_logit(item, row, vocab, [&](float value, int col) {
      float carry = value;
      int index = col;
      if (value > best.back()) {
#pragma unroll
        for (int i = 0; i < kCandidatesPerWorkItem; ++i) {
          if (carry > best[i]) {
            const float old = best[i];
            const int old_index = best_indices[i];
            best[i] = carry;
            best_indices[i] = index;
            carry = old;
            index = old_index;
          }
        }
      }
      result.discarded = sycl::fmax(result.discarded, carry);
    });
    result.max_val = best[0];
#pragma unroll
    for (int i = 0; i < kCandidatesPerWorkItem; ++i) {
      scratch.candidates[i * group_size + local_id] = best[i];
      scratch.indices[i * group_size + local_id] = best_indices[i];
      if (best[i] != -INFINITY) {
        result.min_val = sycl::fmin(result.min_val, best[i]);
      }
    }
    result.discarded =
        sycl::reduce_over_group(group, result.discarded, sycl::maximum<>());
    result.count = group_size * kCandidatesPerWorkItem;
    sycl::group_barrier(group);
  } else {
    for_each_logit(item, row, vocab, [&](float value, int) {
      if (value != -INFINITY)
        result.min_val = sycl::fmin(result.min_val, value);
      result.max_val = sycl::fmax(result.max_val, value);
    });
  }
  result.min_val =
      sycl::reduce_over_group(group, result.min_val, sycl::minimum<>());
  result.max_val =
      sycl::reduce_over_group(group, result.max_val, sycl::maximum<>());
  return result;
}

inline Cutoff select_top_k_cutoff(
    sycl::nd_item<1> item,
    const float* row,
    int vocab,
    int top_k_value,
    Cutoff unfiltered,
    FilterScratch scratch,
    RowCandidates& candidates) {
  const auto select = [&] {
    return select_cutoff(
        item,
        row,
        vocab,
        ordered_key(candidates.min_val),
        ordered_key(candidates.max_val),
        top_k_value,
        unfiltered,
        scratch.candidates,
        scratch.indices,
        candidates.count,
        scratch.count);
  };
  Cutoff cutoff = select();
  // The candidate list is exact only above the largest discarded logit.
  if (candidates.count && cutoff.key <= ordered_key(candidates.discarded)) {
    float min_val = INFINITY;
    const int group_size = item.get_local_range(0);
    for (int col = item.get_local_linear_id(); col < vocab; col += group_size) {
      if (row[col] != -INFINITY) min_val = sycl::fmin(min_val, row[col]);
    }
    candidates.min_val =
        sycl::reduce_over_group(item.get_group(), min_val, sycl::minimum<>());
    candidates.count = 0;
    cutoff = select();
  }
  return cutoff;
}

template <bool has_k, bool has_p, typename Mass = float>
inline void filter_row(
    sycl::nd_item<1> item,
    float* row,
    int vocab,
    int top_k_value,
    float top_p_value,
    FilterScratch scratch) {
  const bool use_k = has_k && top_k_value > 0 && top_k_value < vocab;
  const bool use_p = has_p && top_p_value < 1.0f;
  if (!use_k && !use_p) return;

  auto candidates = prepare_row_candidates(
      item,
      row,
      vocab,
      use_k && top_k_value <= kMaxKForCandidateSearch,
      scratch);
  if (candidates.max_val == -INFINITY) return;

  const Cutoff unfiltered{ordered_key(-INFINITY), vocab - 1};
  Cutoff cutoff = unfiltered;
  if (use_k) {
    cutoff = select_top_k_cutoff(
        item, row, vocab, top_k_value, unfiltered, scratch, candidates);
  }
  if constexpr (has_p) {
    if (use_p) {
      // When both are active, compute the probability mass after top-k.
      cutoff = select_cutoff<Mass>(
          item,
          row,
          vocab,
          sycl::max(ordered_key(candidates.min_val), cutoff.key),
          ordered_key(candidates.max_val),
          ProbabilityTarget{top_p_value, candidates.max_val},
          cutoff,
          scratch.candidates,
          scratch.indices,
          candidates.count,
          scratch.count);
    }
  }
  mask_row(
      item,
      row,
      vocab,
      cutoff,
      scratch.candidates,
      scratch.indices,
      candidates.count);
}

template <bool has_k, bool has_p>
inline void launch_filter_mode(
    sycl::queue& queue,
    float* logits,
    size_t batch_size,
    int vocab_size,
    const int* top_k,
    const float* top_p) {
  const int group_size =
      vocab_size < max_group_size
          ? (vocab_size + sub_group_size - 1) / sub_group_size * sub_group_size
          : max_group_size;
  const int capacity = group_size * kCandidatesPerWorkItem;
  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<float, 1> candidates(capacity, cgh);
    sycl::local_accessor<int, 1> indices(capacity, cgh);
    sycl::local_accessor<int, 1> count(1, cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(batch_size * group_size, group_size),
        [=](sycl::nd_item<1> item)
            [[sycl::reqd_sub_group_size(sub_group_size)]] {
              const auto batch_id = item.get_group_linear_id();
              float* row = logits + batch_id * vocab_size;
              const int k = has_k ? top_k[batch_id] : vocab_size;
              const float p = has_p ? top_p[batch_id] : 1.0f;
              const FilterScratch scratch{
                  &candidates[0], &indices[0], &count[0]};
              if constexpr (has_p) {
                if (p >= kHighTopP && p < 1.0f) {
                  [[clang::noinline]] filter_row<has_k, has_p, double>(
                      item, row, vocab_size, k, p, scratch);
                  return;
                }
              }
              filter_row<has_k, has_p>(item, row, vocab_size, k, p, scratch);
            });
  });
}

inline void topk_topp_filter_kernel_launcher(
    sycl::queue& queue,
    float* logits,
    size_t batch_size,
    int vocab_size,
    const int* top_k,
    const float* top_p) {
  if (top_k && top_p) {
    launch_filter_mode<true, true>(
        queue, logits, batch_size, vocab_size, top_k, top_p);
  } else if (top_k) {
    launch_filter_mode<true, false>(
        queue, logits, batch_size, vocab_size, top_k, nullptr);
  } else if (top_p) {
    launch_filter_mode<false, true>(
        queue, logits, batch_size, vocab_size, nullptr, top_p);
  }
}

}  // namespace vllm::xpu::topk_topp_filter_impl
