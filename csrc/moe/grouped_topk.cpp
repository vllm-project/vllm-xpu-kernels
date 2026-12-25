#include <sycl/sycl.hpp>
#include <torch/all.h>

#include <algorithm>

#include "../utils.h"
#include "../dispatch_utils.h"
#include "moe_topk_funcs.h"
#include "sycl_launch.h"

namespace vllm {
namespace moe {

constexpr float kNegInfinity = INFINITY * -1;
constexpr int32_t WARP_SIZE = 32;

// Expert-count tiers / limits (mirror CUDA grouped_topk_kernels.cu).
static constexpr int NumNemotronExperts = 512;
static constexpr int NumKimiK2Experts = 384;
static constexpr int NumDeepseekExperts = 256;
static constexpr int MaxSupportedExpertCount =
    std::max({NumNemotronExperts, NumKimiK2Experts, NumDeepseekExperts});
static constexpr int MaxNumExpertsUnit = 128;
static constexpr int NumTopGroupScores = 2;
static constexpr int DefaultMaxNumTopExperts = 8;
static constexpr int MaxSupportedTopExperts = 22;
static constexpr int MaxNumTopGroups = 4;

// Path 2 (grouped_topk_fused_small_expert_count) tier enable switches.
// Each switch gates one expert-count specialization; every specialization
// instantiates a heavy, fully unrolled SYCL kernel per (scoring_func x dtype),
// each AOT-compiled for every target device, so disabled tiers directly shrink
// the wheel. A disabled tier is NOT instantiated: a matching request logs a
// one-time hint and falls back to the (correct but slower) path 3 WarpSelect
// kernel. Flip a switch to 1 and rebuild to re-enable a tier.
// Shipped models: DeepSeek-V3.2 (multi-group 256/topk8) -> MULTI_GROUP;
// GLM-5-next (288/topk7), Hunyuan-V3 (192/topk8), Hunyuan-V4 (256/topk8)
// single-group -> SINGLE_384; <=128 experts single-group -> SINGLE_128.
#define SG_P2_ENABLE_MULTI_GROUP 1      // UseGroups=true, 256 experts
#define SG_P2_ENABLE_SINGLE_128 1       // single-group, experts <= 128
#define SG_P2_ENABLE_SINGLE_384 1       // single-group, 128 < experts <= 384
#define SG_P2_ENABLE_SINGLE_512 0       // single-group, 384 < experts <= 512
#define SG_P2_ENABLE_SINGLE_NEMOTRON 0  // single-group, 512 experts, topk 22

// Scoring function enums (mirror CUDA version)
enum ScoringFunc {
  SCORING_NONE = 0,    // no activation function
  SCORING_SIGMOID = 1  // apply sigmoid
};

namespace warp_topk {

template <int size, typename T>
constexpr T round_up_to_multiple_of(T len) {
  if (len == 0) {
    return 0;
  }
  return ((len - 1) / size + 1) * size;
}

template <typename T>
constexpr bool isPowerOf2(T v) {
  return (v && !(v & (v - 1)));
}

template <bool greater, typename T>
[[intel::device_indirectly_callable]] inline __attribute__((always_inline)) bool
is_better_than(T val, T baseline) {
  return (val > baseline && greater) || (val < baseline && !greater);
}

template <bool greater, typename T, typename idxT>
[[intel::device_indirectly_callable]] inline __attribute__((always_inline)) bool
is_better_than(T val, T baseline, idxT index, idxT baseline_index) {
  bool res = (val > baseline && greater) || (val < baseline && !greater);
  if (val == baseline) {
    res = (index < baseline_index && greater) ||
          (index < baseline_index && !greater);
  }
  return res;
}

template <
    int size,
    bool ascending,
    bool reverse,
    typename T,
    typename idxT,
    bool is_stable>
struct BitonicMerge {
  // input should be a bitonic sequence, and sort it to be a monotonic sequence
  [[intel::device_indirectly_callable]] static void merge(
      T* __restrict__ val_arr,
      idxT* __restrict__ idx_arr,
      sycl::sub_group const& sg,
      const int local_id) {
    static_assert(isPowerOf2(size));
    static_assert(size >= 2 * WARP_SIZE);
    constexpr int arr_len = size / WARP_SIZE;

    constexpr int stride = arr_len / 2;
    for (int i = 0; i < stride; ++i) {
      int const other_i = i + stride;
      T& val = val_arr[i];
      T& other_val = val_arr[other_i];
      bool is_better;
      if constexpr (is_stable) {
        is_better = is_better_than<ascending>(
            val, other_val, idx_arr[i], idx_arr[other_i]);
      } else {
        is_better = is_better_than<ascending>(val, other_val);
      }

      if (is_better) {
        T tmp = val;
        val = other_val;
        other_val = tmp;

        idxT tmp2 = idx_arr[i];
        idx_arr[i] = idx_arr[other_i];
        idx_arr[other_i] = tmp2;
      }
    }

    BitonicMerge<size / 2, ascending, reverse, T, idxT, is_stable>::merge(
        val_arr, idx_arr, sg, local_id);
    BitonicMerge<size / 2, ascending, reverse, T, idxT, is_stable>::merge(
        val_arr + arr_len / 2, idx_arr + arr_len / 2, sg, local_id);
  }
};

template <int size, bool ascending, typename T, typename idxT, bool is_stable>
struct BitonicSort {
  [[intel::device_indirectly_callable]] static void sort(
      T* __restrict__ val_arr,
      idxT* __restrict__ idx_arr,
      sycl::sub_group const& sg,
      const int local_id) {
    static_assert(isPowerOf2(size));
    static_assert(size >= 2 * WARP_SIZE);
    constexpr int arr_len = size / WARP_SIZE;

    BitonicSort<size / 2, true, T, idxT, is_stable>::sort(
        val_arr, idx_arr, sg, local_id);
    BitonicSort<size / 2, false, T, idxT, is_stable>::sort(
        val_arr + arr_len / 2, idx_arr + arr_len / 2, sg, local_id);
    BitonicMerge<size, ascending, ascending, T, idxT, is_stable>::merge(
        val_arr, idx_arr, sg, local_id);
  }
};

template <bool ascending, typename T, typename idxT, bool is_stable>
struct BitonicSort<32, ascending, T, idxT, is_stable> {
  [[intel::device_indirectly_callable]] static void sort(
      T* __restrict__ val_arr,
      idxT* __restrict__ idx_arr,
      sycl::sub_group const& sg,
      const int local_id) {
    int const lane = local_id % WARP_SIZE;

    // ascending doesn't matter before merging since all we need is a bitonic
    // sequence
    for (int stage = 0; stage < 4; ++stage) {
      for (int stride = (1 << stage); stride > 0; stride /= 2) {
        bool reverse = (lane >> stage) & 2;
        bool is_second = lane & stride;

        T other = sycl::permute_group_by_xor(sg, *val_arr, stride);
        idxT other_idx = sycl::permute_group_by_xor(sg, *idx_arr, stride);

        bool is_better;
        if constexpr (is_stable) {
          if constexpr (ascending) {
            is_better = ((*val_arr > other) ||
                         ((*val_arr == other) && (*idx_arr < other_idx))) !=
                        (reverse != is_second);
          } else {
            is_better = ((*val_arr > other) ||
                         ((*val_arr == other) && (*idx_arr > other_idx))) !=
                        (reverse != is_second);
          }
        } else {
          is_better =
              (*val_arr != other &&
               (*val_arr > other) != (reverse != is_second));
        }
        if (is_better) {
          *val_arr = other;
          *idx_arr = other_idx;
        }
      }
    }

    BitonicMerge<32, ascending, ascending, T, idxT, is_stable>::merge(
        val_arr, idx_arr, sg, local_id);
  }
};

template <
    bool ascending,
    bool reverse,
    typename T,
    typename idxT,
    bool is_stable>
struct BitonicMerge<32, ascending, reverse, T, idxT, is_stable> {
  [[intel::device_indirectly_callable]] static void merge(
      T* __restrict__ val_arr,
      idxT* __restrict__ idx_arr,
      sycl::sub_group const& sg,
      const int local_id) {
    int const lane = local_id % WARP_SIZE;
    for (int stride = WARP_SIZE / 2; stride > 0; stride /= 2) {
      bool is_second = lane & stride;
      T& val = *val_arr;
      T other = sycl::permute_group_by_xor(sg, val, stride);
      idxT& idx = *idx_arr;
      idxT other_idx = sycl::permute_group_by_xor(sg, idx, stride);

      bool is_better;
      if constexpr (is_stable) {
        if constexpr (ascending) {
          is_better = ((*val_arr > other) ||
                       ((*val_arr == other) && (*idx_arr < other_idx))) ==
                      (reverse != is_second);  // for min
        } else {
          is_better = ((*val_arr > other) ||
                       ((*val_arr == other) && (*idx_arr > other_idx))) ==
                      (reverse != is_second);  // for max
        }
      } else {
        is_better =
            (val != other && ((val > other) == (ascending != is_second)));
      }

      if (is_better) {
        val = other;
        idx = other_idx;
      }
    }
  }
};

template <int capacity, bool greater, typename T, typename idxT, bool is_stable>
class WarpSort {
 public:
  [[intel::device_indirectly_callable]] WarpSort(
      idxT k, T dummy, const int local_id)
      : lane_(local_id % WARP_SIZE), k_(k), dummy_(dummy) {
    static_assert(capacity >= WARP_SIZE && isPowerOf2(capacity));

    for (int i = 0; i < max_arr_len_; ++i) {
      val_arr_[i] = dummy_;
      idx_arr_[i] = 0;
    }
  }

  [[intel::device_indirectly_callable]] void
  dump(T* __restrict__ out, idxT* __restrict__ out_idx) const {
    for (int i = 0; i < max_arr_len_; ++i) {
      idxT out_i = i * WARP_SIZE + lane_;
      if (out_i < k_) {
        out[out_i] = val_arr_[i];
        out_idx[out_i] = idx_arr_[i];
      }
    }
  }

  [[intel::device_indirectly_callable]] void
  dumpIdx(idxT* __restrict__ out_idx) const {
    for (int i = 0; i < max_arr_len_; ++i) {
      idxT out_i = i * WARP_SIZE + lane_;
      if (out_i < k_) {
        out_idx[out_i] = idx_arr_[i];
      }
    }
  }

  // Accessors for per-lane selected value/index (mirrors CUDA WarpSort).
  [[intel::device_indirectly_callable]] inline idxT get_idx(int i = 0) const {
    return idx_arr_[i];
  }

  [[intel::device_indirectly_callable]] inline T get_val(int i = 0) const {
    return val_arr_[i];
  }

 protected:
  static constexpr int max_arr_len_ = capacity / WARP_SIZE;

  T val_arr_[max_arr_len_];
  idxT idx_arr_[max_arr_len_];

  int const lane_;
  idxT const k_;
  T const dummy_;

};  // end class WarpSort

template <int capacity, bool greater, typename T, typename idxT, bool is_stable>
class WarpSelect : public WarpSort<capacity, greater, T, idxT, is_stable> {
 public:
  [[intel::device_indirectly_callable]] WarpSelect(
      idxT k,
      T dummy,
      char* smem_buf,  // slm_buf
      const int local_id,
      const int local_range)
      : WarpSort<capacity, greater, T, idxT, is_stable>(k, dummy, local_id),
        k_th_(dummy),
        k_th_lane_((k - 1) % WARP_SIZE) {
    int const num_of_warp = local_range / WARP_SIZE;
    int const warp_id = local_id / WARP_SIZE;
    val_smem_ = reinterpret_cast<T*>(smem_buf);
    val_smem_ += warp_id * WARP_SIZE;
    idx_smem_ = reinterpret_cast<idxT*>(
        smem_buf +
        round_up_to_multiple_of<256>(num_of_warp * sizeof(T) * WARP_SIZE));
    idx_smem_ += warp_id * WARP_SIZE;
  }

  [[intel::device_indirectly_callable]] void
  add(T const* in,
      idxT start,
      idxT end,
      sycl::sub_group const& sg,
      const int local_id) {
    idxT const end_for_fullwarp =
        round_up_to_multiple_of<WARP_SIZE>(end - start) + start;
    for (idxT i = start + lane_; i < end_for_fullwarp; i += WARP_SIZE) {
      T val = (i < end) ? in[i] : dummy_;
      add(val, i, sg, local_id);
    }
  }

  [[intel::device_indirectly_callable]] void
  add(T val, idxT idx, sycl::sub_group const& sg, const int local_id) {
    bool do_add;
    if constexpr (is_stable) {
      do_add = is_better_than<greater>(val, k_th_, idx, k_th_idx_);
    } else {
      do_add = is_better_than<greater>(val, k_th_);
    }

    auto mask = sycl::ext::oneapi::group_ballot(sg, do_add);
    if (mask == 0) {
      return;
    }

    int pos = smem_buf_len_ + (mask & ((0x1u << lane_) - 1)).count();
    if (do_add && pos < WARP_SIZE) {
      val_smem_[pos] = val;
      idx_smem_[pos] = idx;
      do_add = false;
    }
    smem_buf_len_ += mask.count();
    if (smem_buf_len_ >= WARP_SIZE) {
      merge_buf_(val_smem_[lane_], idx_smem_[lane_], sg, local_id);
      smem_buf_len_ -= WARP_SIZE;
    }
    if (do_add) {
      pos -= WARP_SIZE;
      val_smem_[pos] = val;
      idx_smem_[pos] = idx;
    }
  }

  [[intel::device_indirectly_callable]] void
  done(sycl::sub_group const& sg, const int local_id) {
    if (smem_buf_len_) {
      T val = (lane_ < smem_buf_len_) ? val_smem_[lane_] : dummy_;
      idxT idx = (lane_ < smem_buf_len_) ? idx_smem_[lane_] : 0;
      merge_buf_(val, idx, sg, local_id);
    }
  }

 private:
  [[intel::device_indirectly_callable]] void
  set_k_th_(sycl::sub_group const& sg) {
    k_th_ = sycl::select_from_group(sg, val_arr_[max_arr_len_ - 1], k_th_lane_);
    if constexpr (is_stable) {
      k_th_idx_ =
          sycl::select_from_group(sg, idx_arr_[max_arr_len_ - 1], k_th_lane_);
    }
  }

  [[intel::device_indirectly_callable]] void
  merge_buf_(T val, idxT idx, sycl::sub_group const& sg, const int local_id) {
    BitonicSort<WARP_SIZE, greater, T, idxT, is_stable>::sort(
        &val, &idx, sg, local_id);

    T& old = val_arr_[max_arr_len_ - 1];

    bool is_better;
    if constexpr (is_stable) {
      is_better =
          is_better_than<greater>(val, old, idx, idx_arr_[max_arr_len_ - 1]);
    } else {
      is_better = is_better_than<greater>(val, old);
    }

    if (is_better) {
      old = val;
      idx_arr_[max_arr_len_ - 1] = idx;
    }

    BitonicMerge<capacity, greater, !greater, T, idxT, is_stable>::merge(
        val_arr_, idx_arr_, sg, local_id);

    set_k_th_(sg);
  }

  using WarpSort<capacity, greater, T, idxT, is_stable>::max_arr_len_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::val_arr_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::idx_arr_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::lane_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::k_;
  using WarpSort<capacity, greater, T, idxT, is_stable>::dummy_;

  T* val_smem_;
  idxT* idx_smem_;
  int smem_buf_len_ = 0;

  T k_th_;
  idxT k_th_idx_;
  int const k_th_lane_;
};  // end class WarpSelect
}  // namespace warp_topk

template <typename T_OUT, typename T_IN>
[[intel::device_indirectly_callable]] inline T_OUT sycl_cast(T_IN val) {
  return val;
}

template <>
[[intel::device_indirectly_callable]] inline float
sycl_cast<float, sycl::ext::oneapi::bfloat16>(sycl::ext::oneapi::bfloat16 val) {
  return static_cast<float>(val);
}

[[intel::device_indirectly_callable]] inline float sigmoid_accurate(float x) {
  return 0.5f * sycl::tanh(0.5f * x) + 0.5f;
}

template <typename T>
[[intel::device_indirectly_callable]] inline T apply_sigmoid(T val) {
  float f = sycl_cast<float, T>(val);
  return sycl_cast<T, float>(sigmoid_accurate(f));
}

template <ScoringFunc SF, typename T>
[[intel::device_indirectly_callable]] inline T apply_scoring(T val) {
  if constexpr (SF == SCORING_NONE) {
    return val;
  } else {
    return apply_sigmoid(val);
  }
}

// fp32 scoring: keeps the sigmoid entirely in fp32 (no intermediate cast back
// to the input dtype). Used by the WarpSelect fallback path so that scoring,
// bias add and top-k selection match the fp32 reference oracle.
template <ScoringFunc SF, typename T>
[[intel::device_indirectly_callable]] inline float apply_scoring_f32(T val) {
  float f = sycl_cast<float, T>(val);
  if constexpr (SF == SCORING_NONE) {
    return f;
  } else {
    return sigmoid_accurate(f);
  }
}

// -------------------------------------------------------------------------
// topk_with_k2: compute sum of top-2 biased scores for one expert group.
// Used as phase-1 in the fused kernel (one sub_group per expert group).
// -------------------------------------------------------------------------
template <typename T, typename BiasT, ScoringFunc SF>
[[intel::device_indirectly_callable]] inline void topk_with_k2_biased(
    float* output,
    T const* input,
    BiasT const* bias,
    sycl::sub_group const& sg,
    int32_t const lane_id,
    int const num_experts_per_group) {
  float largest = -INFINITY;
  float second_largest = -INFINITY;

  // Scoring, bias add and comparison are performed in fp32 to match the
  // reference contract and the other dispatch paths. Doing this in the input
  // dtype (e.g. bf16) breaks top-k ties differently and diverges from the
  // oracle.
  if (num_experts_per_group > WARP_SIZE) {
    for (int i = lane_id; i < num_experts_per_group; i += WARP_SIZE) {
      float valuef = apply_scoring_f32<SF, T>(input[i]);
      valuef = valuef + static_cast<float>(bias[i]);
      if (valuef > largest) {
        second_largest = largest;
        largest = valuef;
      } else if (valuef > second_largest) {
        second_largest = valuef;
      }
    }
  } else {
    // Each lane holds exactly one value (num_experts_per_group <= WARP_SIZE).
    for (int i = lane_id; i < num_experts_per_group; i += WARP_SIZE) {
      float valuef = apply_scoring_f32<SF, T>(input[i]);
      valuef = valuef + static_cast<float>(bias[i]);
      largest = valuef;
    }
  }

  float max1 = sycl::reduce_over_group(sg, largest, sycl::maximum<float>());

  float max2 = max1;
  bool equal_to_max1 = (max1 == largest);
  int count_max1 =
      sycl::reduce_over_group(sg, equal_to_max1 ? 1 : 0, sycl::plus<>());

  if (count_max1 == 1) {
    largest = (largest == max1) ? second_largest : largest;
    max2 = sycl::reduce_over_group(sg, largest, sycl::maximum<float>());
  }

  if (lane_id == 0) {
    *output = max1 + max2;
  }
}

// -------------------------------------------------------------------------
// Fused grouped_topk kernel (mirrors CUDA grouped_topk_fused_kernel).
//
// Launch parameters:
//   - one work-group per token
//   - work-group size = n_group * WARP_SIZE  (one sub_group per expert group)
//
// Shared-local memory layout (same as CUDA dynamic smem layout):
//   [0 .. val_bytes_aligned-1]          : WarpSelect val staging (float)
//   [val_bytes_aligned .. internal-1]   : WarpSelect idx staging (int32_t)
//   [internal .. internal+align-1]      : padding to 16-byte boundary
//   [internal+align .. end]             : s_group_scores[n_group] (float)
// -------------------------------------------------------------------------
template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
class grouped_topk_fused_kernel_impl
    : public vllm::xpu::SyclKernelScratchConvention {
 public:
  grouped_topk_fused_kernel_impl(
      size_t slm_bytes,
      T* scores,
      float* topk_values,
      IdxT* topk_indices,
      BiasT const* bias,
      int64_t const num_tokens,
      int64_t const num_experts,
      int64_t const n_group,
      int64_t const topk_group,
      int64_t const topk,
      bool renormalize,
      double routed_scaling_factor)
      : slm_bytes(slm_bytes),
        scores(scores),
        topk_values(topk_values),
        topk_indices(topk_indices),
        bias(bias),
        num_tokens(num_tokens),
        num_experts(num_experts),
        n_group(n_group),
        topk_group(topk_group),
        topk(topk),
        renormalize(renormalize),
        routed_scaling_factor(routed_scaling_factor) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        VLLM_SUB_GROUP_SIZE_PROP(WARP_SIZE)};
  }

  void operator()(sycl::nd_item<1> item) const {
    int32_t const token_id = static_cast<int32_t>(item.get_group(0));
    if (token_id >= static_cast<int32_t>(num_tokens)) {
      return;
    }

    int32_t const local_id = static_cast<int32_t>(item.get_local_id(0));
    int32_t const local_range = static_cast<int32_t>(item.get_local_range(0));
    int32_t const warp_id = local_id / WARP_SIZE;
    int32_t const lane_id = local_id % WARP_SIZE;
    int32_t const n_group_i32 = static_cast<int32_t>(n_group);
    int32_t const topk_group_i32 = static_cast<int32_t>(topk_group);
    int32_t const topk_i32 = static_cast<int32_t>(topk);
    int32_t const num_experts_i32 = static_cast<int32_t>(num_experts);
    int32_t const num_warps = local_range / WARP_SIZE;

    // Each work-group is launched with exactly n_group sub_groups.
    if (warp_id >= n_group_i32 || num_warps < n_group_i32) {
      return;
    }

    int32_t const num_experts_per_group = num_experts_i32 / n_group_i32;

    T* scores_token = scores + static_cast<int64_t>(token_id) * num_experts;

    auto sg = item.get_sub_group();

    // --- Shared memory layout ---
    char* smem_buf = vllm::xpu::scratch_ptr<char>();

    // WarpSelect internal staging occupies the first `internal_bytes`.
    // Group scores, expert candidates and the WarpSelect comparisons are all
    // carried in fp32, so size the staging for float.
    size_t const val_bytes =
        static_cast<size_t>(num_warps) * WARP_SIZE * sizeof(float);
    size_t const val_bytes_aligned =
        warp_topk::round_up_to_multiple_of<256>(val_bytes);
    size_t const idx_bytes =
        static_cast<size_t>(num_warps) * WARP_SIZE * sizeof(int32_t);
    size_t const internal_bytes = val_bytes_aligned + idx_bytes;

    // User-managed smem starts after internal staging, aligned to 16 bytes.
    uintptr_t ptr_u = reinterpret_cast<uintptr_t>(smem_buf + internal_bytes);
    ptr_u = (ptr_u + 15) & ~static_cast<uintptr_t>(15);
    float* s_group_scores = reinterpret_cast<float*>(ptr_u);

    // --- Phase 1: per-group scan (each sub_group handles one expert group) ---
    int32_t const group_offset = warp_id * num_experts_per_group;
    topk_with_k2_biased<T, BiasT, SF>(
        s_group_scores + warp_id,
        scores_token + group_offset,
        bias + group_offset,
        sg,
        lane_id,
        num_experts_per_group);

    sycl::group_barrier(item.get_group());

    // --- Phase 2: sub_group 0 selects groups and experts ---
    if (warp_id != 0) {
      return;
    }

    float* topk_values_token =
        topk_values + static_cast<int64_t>(token_id) * topk;
    IdxT* topk_indices_token =
        topk_indices + static_cast<int64_t>(token_id) * topk;

    // Select topk_group groups by group score using WarpSelect.
    warp_topk::WarpSelect<
        /*capacity*/ WARP_SIZE,
        /*greater*/ true,
        float,
        int32_t,
        /*is_stable*/ true>
        group_sel(topk_group_i32, -INFINITY, smem_buf, local_id, local_range);

    // All lanes must participate; lanes beyond n_group feed -inf.
    float gscore =
        (lane_id < n_group_i32) ? s_group_scores[lane_id] : -INFINITY;
    group_sel.add(gscore, lane_id, sg, local_id);
    group_sel.done(sg, local_id);

    // Proceed only if k-th selected group score is not -inf.
    bool proceed = false;
    if (topk_group_i32 > 0) {
      int const kth_lane = topk_group_i32 - 1;
      float kth_val =
          sycl::select_from_group(sg, group_sel.get_val(0), kth_lane);
      proceed = (kth_val != -INFINITY);
    }

    if (!proceed) {
      for (int i = lane_id; i < topk_i32; i += WARP_SIZE) {
        topk_indices_token[i] = static_cast<IdxT>(i);
        topk_values_token[i] = 1.0f / static_cast<float>(topk_i32);
      }
      return;
    }

    // Merge per-group topk candidates from selected groups, then select topk.
    warp_topk::WarpSelect<
        /*capacity*/ WARP_SIZE,
        /*greater*/ true,
        float,
        int32_t,
        /*is_stable*/ true>
        expert_sel(topk_i32, -INFINITY, smem_buf, local_id, local_range);

    // Selected group ids reside in lanes [0, topk_group).
    int32_t sel_gid_lane =
        (lane_id < topk_group_i32) ? group_sel.get_idx(0) : 0;

    int32_t const align_num_experts_per_group =
        warp_topk::round_up_to_multiple_of<WARP_SIZE>(num_experts_per_group);

    for (int32_t g = 0; g < topk_group_i32; ++g) {
      int32_t gid = sycl::select_from_group(sg, sel_gid_lane, g);
      int32_t const offset = gid * num_experts_per_group;
      for (int32_t i = lane_id; i < align_num_experts_per_group;
           i += WARP_SIZE) {
        // All lanes must call add() the same number of times.
        // Scoring + bias add + comparison are done in fp32.
        float cand = -INFINITY;
        int32_t idx = 0;
        if (i < num_experts_per_group) {
          idx = offset + i;
          T input_val = scores_token[idx];
          float input_f = sycl_cast<float, T>(input_val);
          if (sycl::isinf(input_f) == 0) {
            float score = apply_scoring_f32<SF, T>(input_val);
            cand = score + static_cast<float>(bias[idx]);
          }
        }
        expert_sel.add(cand, idx, sg, local_id);
      }
    }
    expert_sel.done(sg, local_id);

    // Compute unbiased routing weights + optional renorm.
    // A selected candidate is "finite" only if its selection score is not
    // -inf (i.e. it was a real, non-masked expert). This mirrors Path 1's
    // write_outputs: when every selected candidate is invalid and renormalize
    // is set, emit uniform 1/topk weights instead of all-zero, so masked /
    // empty-selection tokens are handled identically across all paths.
    float lane_unbiased = 0.0f;
    IdxT lane_idx = 0;
    bool finite_selection = false;
    if (lane_id < topk_i32) {
      lane_idx = static_cast<IdxT>(expert_sel.get_idx(0));
      finite_selection = (expert_sel.get_val(0) != -INFINITY);
      if (finite_selection) {
        T in = scores_token[static_cast<int32_t>(lane_idx)];
        lane_unbiased = apply_scoring_f32<SF, T>(in);
      }
    }

    int const finite_count = sycl::reduce_over_group(
        sg, finite_selection ? 1 : 0, sycl::plus<int>());

    float topk_sum = 1e-20f;
    if (renormalize) {
      topk_sum +=
          sycl::reduce_over_group(sg, lane_unbiased, sycl::plus<float>());
    }

    float scale = static_cast<float>(routed_scaling_factor);
    if (renormalize) {
      scale /= topk_sum;
    }

    if (lane_id < topk_i32) {
      float output;
      if (finite_count == 0) {
        output = renormalize ? 1.0f / static_cast<float>(topk_i32) : 0.0f;
      } else {
        output = finite_selection ? lane_unbiased * scale : 0.0f;
      }
      topk_indices_token[lane_id] = lane_idx;
      topk_values_token[lane_id] = output;
    }
  }

 public:
  size_t sycl_ker_scratch_bytes() const { return slm_bytes; }

 private:
  size_t slm_bytes;
  T* scores;
  float* topk_values;
  IdxT* topk_indices;
  BiasT const* bias;
  int64_t const num_tokens;
  int64_t const num_experts;
  int64_t const n_group;
  int64_t const topk_group;
  int64_t const topk;
  bool renormalize;
  double routed_scaling_factor;
};

// -------------------------------------------------------------------------
// launchGroupedTopkWarpSelect: WarpSelect fallback path (path 3).
// Mirrors CUDA grouped_topk_fused_kernel. One work-group per token; one
// sub_group (warp) per expert group.
// -------------------------------------------------------------------------
template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
void launchGroupedTopkWarpSelect(
    T* scores,
    float* topk_values,
    IdxT* topk_indices,
    BiasT const* bias,
    int64_t const num_tokens,
    int64_t const num_experts,
    int64_t const n_group,
    int64_t const topk_group,
    int64_t const topk,
    bool const renormalize,
    double const routed_scaling_factor,
    sycl::queue& queue) {
  int32_t const num_warps = static_cast<int32_t>(n_group);
  int32_t const block_size = num_warps * WARP_SIZE;

  // Compute dynamic shared memory size (mirrors CUDA).
  // Group scores and WarpSelect comparisons run in fp32, so the staging and
  // the s_group_scores buffer are sized for float.
  size_t const val_bytes =
      static_cast<size_t>(num_warps) * WARP_SIZE * sizeof(float);
  size_t const val_bytes_aligned =
      warp_topk::round_up_to_multiple_of<256>(val_bytes);
  size_t const idx_bytes =
      static_cast<size_t>(num_warps) * WARP_SIZE * sizeof(int32_t);
  size_t const internal_bytes = val_bytes_aligned + idx_bytes;
  // extra: 16-byte alignment padding + s_group_scores[n_group]
  size_t const extra_bytes = 16 + static_cast<size_t>(n_group) * sizeof(float);
  size_t const smem_bytes = internal_bytes + extra_bytes;

  sycl::range<1> grid(static_cast<size_t>(num_tokens));
  sycl::range<1> block(static_cast<size_t>(block_size));

  vllm::xpu::sycl_kernel_submit(
      queue,
      sycl::nd_range<1>(grid * block, block),
      grouped_topk_fused_kernel_impl<T, BiasT, IdxT, SF>(
          smem_bytes,
          scores,
          topk_values,
          topk_indices,
          bias,
          num_tokens,
          num_experts,
          n_group,
          topk_group,
          topk,
          renormalize,
          routed_scaling_factor));
}

// =========================================================================
// Path 2: grouped_topk_fused_small_expert_count kernel.
// Register-resident top-K via reduce_topk::reduceTopK (mirrors CUDA
// grouped_topk_fused_small_expert_count_kernel).
//
// NOTE on barrier safety: SYCL group_barrier is a collective over the whole
// work-group, so the CUDA `if (warpIdx >= numGroup) return;` early-exit
// (which precedes a __syncthreads) is converted into a `warp_active` guard so
// every work-item still reaches the barrier.
// =========================================================================
template <
    typename T,
    typename BiasT,
    typename IdxT,
    ScoringFunc SF,
    int MaxNumExperts,
    bool UseGroups,
    int MaxNumTopExperts = DefaultMaxNumTopExperts>
class grouped_topk_fused_small_expert_count_impl {
 public:
  grouped_topk_fused_small_expert_count_impl(
      T* scores,
      float* topk_values,
      IdxT* topk_indices,
      BiasT const* routing_bias,
      int64_t num_tokens,
      int64_t num_group,
      int64_t topk_group,
      int64_t topk,
      int64_t num_experts,
      int64_t num_experts_per_group,
      bool renormalize,
      double routed_scaling_factor)
      : scores(scores),
        topk_values(topk_values),
        topk_indices(topk_indices),
        routing_bias(routing_bias),
        num_tokens(num_tokens),
        num_group(num_group),
        topk_group(topk_group),
        topk(topk),
        num_experts(num_experts),
        num_experts_per_group(num_experts_per_group),
        renormalize(renormalize),
        routed_scaling_factor(routed_scaling_factor) {}

  void operator()
      [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    constexpr int NumWarps = MaxNumExperts / WARP_SIZE;
    const float invalidScoreFloat = -INFINITY;

    auto& smemScoreSigmoid =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<
            float[MaxNumExperts]>(item.get_group());
    auto& smemScoreBias = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[MaxNumExperts]>(item.get_group());
    auto& smemGroupScores =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[NumWarps]>(
            item.get_group());

    auto sg = item.get_sub_group();
    int32_t const block_idx = static_cast<int32_t>(item.get_group(0));
    int32_t const local_id = static_cast<int32_t>(item.get_local_id(0));
    int32_t const laneIdx = local_id % WARP_SIZE;
    int32_t const warpIdx = local_id / WARP_SIZE;
    int32_t const numGroup_i32 = static_cast<int32_t>(num_group);
    int32_t const numExperts_i32 = static_cast<int32_t>(num_experts);
    int32_t const numExpertsPerGroup_i32 =
        static_cast<int32_t>(num_experts_per_group);
    int32_t const topk_i32 = static_cast<int32_t>(topk);
    int32_t const topkGroup_i32 = static_cast<int32_t>(topk_group);

    bool warp_active = true;
    if constexpr (UseGroups) {
      warp_active = (warpIdx < numGroup_i32);
    }

    // Determine this thread's expert + whether it maps to a valid expert.
    int32_t threadExpert = local_id;
    bool expertSelected = threadExpert < numExperts_i32;
    if constexpr (UseGroups) {
      threadExpert = warpIdx * numExpertsPerGroup_i32 + laneIdx;
      expertSelected = warp_active && (laneIdx < numExpertsPerGroup_i32);
    }

    int64_t const scoreIdx =
        static_cast<int64_t>(block_idx) * numExperts_i32 + threadExpert;
    float const biasVal =
        expertSelected ? sycl_cast<float, BiasT>(routing_bias[threadExpert])
                       : invalidScoreFloat;

    float* topk_values_token =
        topk_values + static_cast<int64_t>(block_idx) * topk;
    IdxT* topk_indices_token =
        topk_indices + static_cast<int64_t>(block_idx) * topk;

    float const score = expertSelected ? sycl_cast<float, T>(scores[scoreIdx])
                                       : invalidScoreFloat;
    float const scoreSigmoid = apply_scoring<SF>(score);
    if (expertSelected) {
      smemScoreSigmoid[threadExpert] = scoreSigmoid;
    }
    float const scoreBias = scoreSigmoid + biasVal;
    if (expertSelected) {
      smemScoreBias[threadExpert] = scoreBias;
    }

    // Register staging for top group / expert reductions.
    float topExpGroupScores[NumTopGroupScores];
    int32_t topExpGroupIdx[NumTopGroupScores];
    float topGroups[MaxNumTopGroups];
    int32_t topGroupIdx[MaxNumTopGroups];
    float expertScoreGroup[MaxNumTopGroups];
    int32_t expertIdxGroup[MaxNumTopGroups];
    float topScores[MaxNumTopExperts];
    int32_t topExperts[MaxNumTopExperts];

    if constexpr (UseGroups) {
      if (warp_active) {
        reduce_topk::reduceTopK(
            sg,
            topExpGroupScores,
            topExpGroupIdx,
            scoreBias,
            threadExpert,
            invalidScoreFloat);
        if (laneIdx == 0) {
          smemGroupScores[warpIdx] =
              topExpGroupScores[0] + topExpGroupScores[1];
        }
      }
    }

    sycl::group_barrier(item.get_group());

    if constexpr (UseGroups) {
      if (warpIdx == 0) {
        float groupScore = laneIdx < numGroup_i32 ? smemGroupScores[laneIdx]
                                                  : invalidScoreFloat;
        reduce_topk::reduceTopK(
            sg, topGroups, topGroupIdx, groupScore, laneIdx, invalidScoreFloat);
#pragma unroll
        for (int ii = 0; ii < MaxNumTopGroups; ++ii) {
          int32_t groupIdx = topGroupIdx[ii];
          expertIdxGroup[ii] = groupIdx * numExpertsPerGroup_i32 + laneIdx;
          expertScoreGroup[ii] = (ii < topkGroup_i32) && expertSelected
                                     ? smemScoreBias[expertIdxGroup[ii]]
                                     : invalidScoreFloat;
        }
        reduce_topk::reduceTopK(
            sg,
            topScores,
            topExperts,
            expertScoreGroup,
            expertIdxGroup,
            invalidScoreFloat,
            topk_i32);
      }
    } else if constexpr (MaxNumExperts > MaxNumExpertsUnit) {
      constexpr int NumExpertWarps =
          (MaxNumExperts - 1) / MaxNumExpertsUnit + 1;
      constexpr int NumInterTopK = NumExpertWarps * MaxNumTopExperts;
      auto& smemInterTopScores =
          *sycl::ext::oneapi::group_local_memory_for_overwrite<
              float[NumInterTopK]>(item.get_group());
      auto& smemInterTopExperts =
          *sycl::ext::oneapi::group_local_memory_for_overwrite<
              int32_t[NumInterTopK]>(item.get_group());
      if (warpIdx < NumExpertWarps) {
        int offset = warpIdx * WARP_SIZE * MaxNumTopGroups;
#pragma unroll
        for (int ii = 0; ii < MaxNumTopGroups; ++ii) {
          int32_t expertIdx = ii * WARP_SIZE + laneIdx;
          expertIdxGroup[ii] = offset + expertIdx;
          expertScoreGroup[ii] = offset + expertIdx < numExperts_i32
                                     ? smemScoreBias[offset + expertIdx]
                                     : invalidScoreFloat;
        }
        reduce_topk::reduceTopK(
            sg,
            topScores,
            topExperts,
            expertScoreGroup,
            expertIdxGroup,
            invalidScoreFloat,
            topk_i32);

        if (laneIdx < topk_i32) {
          smemInterTopScores[warpIdx * MaxNumTopExperts + laneIdx] =
              topScores[laneIdx];
          smemInterTopExperts[warpIdx * MaxNumTopExperts + laneIdx] =
              topExperts[laneIdx];
        } else if (laneIdx >= topk_i32 && laneIdx < MaxNumTopExperts) {
          smemInterTopScores[warpIdx * MaxNumTopExperts + laneIdx] =
              invalidScoreFloat;
          smemInterTopExperts[warpIdx * MaxNumTopExperts + laneIdx] =
              MaxNumExperts - 1;
        }
      }
      sycl::group_barrier(item.get_group());
      if (warpIdx == 0) {
        constexpr int NumInterTopKPerThread =
            (NumInterTopK - 1) / WARP_SIZE + 1;
        float intermediateScore[NumInterTopKPerThread];
        int32_t intermediateExpert[NumInterTopKPerThread];
        for (int i = laneIdx; i < NumInterTopKPerThread * WARP_SIZE;
             i += WARP_SIZE) {
          int ii = i / WARP_SIZE;
          if (i < NumInterTopK) {
            intermediateScore[ii] = smemInterTopScores[i];
            intermediateExpert[ii] = smemInterTopExperts[i];
          } else {
            intermediateScore[ii] = invalidScoreFloat;
            intermediateExpert[ii] = MaxNumExperts - 1;
          }
        }
        reduce_topk::reduceTopK(
            sg,
            topScores,
            topExperts,
            intermediateScore,
            intermediateExpert,
            invalidScoreFloat,
            topk_i32);
      }
    } else {
      if (warpIdx == 0) {
#pragma unroll
        for (int ii = 0; ii < MaxNumTopGroups; ++ii) {
          int32_t expertIdx = ii * WARP_SIZE + laneIdx;
          expertIdxGroup[ii] = expertIdx;
          expertScoreGroup[ii] = expertIdx < numExperts_i32
                                     ? smemScoreBias[expertIdx]
                                     : invalidScoreFloat;
        }
        reduce_topk::reduceTopK(
            sg,
            topScores,
            topExperts,
            expertScoreGroup,
            expertIdxGroup,
            invalidScoreFloat,
            topk_i32);
      }
    }

    if (warpIdx == 0) {
      int32_t expertIdx =
          laneIdx < topk_i32 ? topExperts[laneIdx] : MaxNumExperts - 1;
      float scoreNorm = laneIdx < topk_i32 ? smemScoreSigmoid[expertIdx] : 0.0f;
      float finalScore = static_cast<float>(scoreNorm * routed_scaling_factor);
      if (renormalize) {
        float redNorm =
            sycl::reduce_over_group(sg, scoreNorm, sycl::plus<float>());
        finalScore /= (redNorm + 1e-20f);
      }
      if (laneIdx < topk_i32) {
        topk_values_token[laneIdx] = finalScore;
        topk_indices_token[laneIdx] = static_cast<IdxT>(expertIdx);
      }
    }
  }

 private:
  T* scores;
  float* topk_values;
  IdxT* topk_indices;
  BiasT const* routing_bias;
  int64_t num_tokens;
  int64_t num_group;
  int64_t topk_group;
  int64_t topk;
  int64_t num_experts;
  int64_t num_experts_per_group;
  bool renormalize;
  double routed_scaling_factor;
};

template <
    typename T,
    typename BiasT,
    typename IdxT,
    ScoringFunc SF,
    int MaxNumExperts,
    bool UseGroups,
    int MaxNumTopExperts = DefaultMaxNumTopExperts>
void submitSmallExpertCount(
    sycl::queue& queue,
    T* scores,
    float* topk_values,
    IdxT* topk_indices,
    BiasT const* bias,
    int64_t num_tokens,
    int64_t n_group,
    int64_t topk_group,
    int64_t topk,
    int64_t num_experts,
    int64_t num_experts_per_group,
    bool renormalize,
    double routed_scaling_factor) {
  sycl::range<1> grid(static_cast<size_t>(num_tokens));
  sycl::range<1> block(static_cast<size_t>(MaxNumExperts));
  vllm::xpu::sycl_kernel_submit(
      queue,
      sycl::nd_range<1>(grid * block, block),
      grouped_topk_fused_small_expert_count_impl<
          T,
          BiasT,
          IdxT,
          SF,
          MaxNumExperts,
          UseGroups,
          MaxNumTopExperts>(
          scores,
          topk_values,
          topk_indices,
          bias,
          num_tokens,
          n_group,
          topk_group,
          topk,
          num_experts,
          num_experts_per_group,
          renormalize,
          routed_scaling_factor));
}

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
bool launchSmallExpertCount(
    sycl::queue& queue,
    T* scores,
    float* topk_values,
    IdxT* topk_indices,
    BiasT const* bias,
    int64_t num_tokens,
    int64_t n_group,
    int64_t topk_group,
    int64_t topk,
    int64_t num_experts,
    bool renormalize,
    double routed_scaling_factor,
    bool is_single_group) {
  int64_t const experts_per_group = num_experts / n_group;
  if (!is_single_group) {
    // Multi-group path: UseGroups=true, bounded by NumDeepseekExperts threads.
    if constexpr (SG_P2_ENABLE_MULTI_GROUP) {
      submitSmallExpertCount<T, BiasT, IdxT, SF, NumDeepseekExperts, true>(
          queue,
          scores,
          topk_values,
          topk_indices,
          bias,
          num_tokens,
          n_group,
          topk_group,
          topk,
          num_experts,
          experts_per_group,
          renormalize,
          routed_scaling_factor);
      return true;
    } else {
      TORCH_WARN_ONCE(
          "grouped_topk: path-2 multi-group tier (256 experts) is not "
          "compiled in this build; falling back to a slower path. To enable "
          "it, set SG_P2_ENABLE_MULTI_GROUP to 1 in "
          "csrc/moe/grouped_topk.cpp and rebuild.");
      return false;
    }
  }

  // Single-group path: UseGroups=false, tier by expert count.
  if (num_experts == NumNemotronExperts && n_group == 1 &&
      topk == MaxSupportedTopExperts) {
    if constexpr (SG_P2_ENABLE_SINGLE_NEMOTRON) {
      submitSmallExpertCount<
          T,
          BiasT,
          IdxT,
          SF,
          NumNemotronExperts,
          false,
          MaxSupportedTopExperts>(
          queue,
          scores,
          topk_values,
          topk_indices,
          bias,
          num_tokens,
          n_group,
          topk_group,
          topk,
          num_experts,
          experts_per_group,
          renormalize,
          routed_scaling_factor);
      return true;
    } else {
      TORCH_WARN_ONCE(
          "grouped_topk: path-2 single-group Nemotron tier (512 experts, "
          "topk 22) is not compiled in this build; falling back to a slower "
          "path. To enable it, set SG_P2_ENABLE_SINGLE_NEMOTRON to 1 in "
          "csrc/moe/grouped_topk.cpp and rebuild.");
      return false;
    }
  } else if (
      num_experts > NumKimiK2Experts &&
      num_experts <= MaxSupportedExpertCount) {
    if constexpr (SG_P2_ENABLE_SINGLE_512) {
      submitSmallExpertCount<
          T,
          BiasT,
          IdxT,
          SF,
          MaxSupportedExpertCount,
          false>(
          queue,
          scores,
          topk_values,
          topk_indices,
          bias,
          num_tokens,
          n_group,
          topk_group,
          topk,
          num_experts,
          experts_per_group,
          renormalize,
          routed_scaling_factor);
      return true;
    } else {
      TORCH_WARN_ONCE(
          "grouped_topk: path-2 single-group tier (experts in (384, 512]) is "
          "not compiled in this build; falling back to a slower path. To "
          "enable it, set SG_P2_ENABLE_SINGLE_512 to 1 in "
          "csrc/moe/grouped_topk.cpp and rebuild.");
      return false;
    }
  } else if (
      num_experts > MaxNumExpertsUnit && num_experts <= NumKimiK2Experts) {
    if constexpr (SG_P2_ENABLE_SINGLE_384) {
      submitSmallExpertCount<T, BiasT, IdxT, SF, NumKimiK2Experts, false>(
          queue,
          scores,
          topk_values,
          topk_indices,
          bias,
          num_tokens,
          n_group,
          topk_group,
          topk,
          num_experts,
          experts_per_group,
          renormalize,
          routed_scaling_factor);
      return true;
    } else {
      TORCH_WARN_ONCE(
          "grouped_topk: path-2 single-group tier (experts in (128, 384]) is "
          "not compiled in this build; falling back to a slower path. To "
          "enable it, set SG_P2_ENABLE_SINGLE_384 to 1 in "
          "csrc/moe/grouped_topk.cpp and rebuild.");
      return false;
    }
  } else {
    if constexpr (SG_P2_ENABLE_SINGLE_128) {
      submitSmallExpertCount<T, BiasT, IdxT, SF, MaxNumExpertsUnit, false>(
          queue,
          scores,
          topk_values,
          topk_indices,
          bias,
          num_tokens,
          n_group,
          topk_group,
          topk,
          num_experts,
          experts_per_group,
          renormalize,
          routed_scaling_factor);
      return true;
    } else {
      TORCH_WARN_ONCE(
          "grouped_topk: path-2 single-group tier (experts <= 128) is not "
          "compiled in this build; falling back to a slower path. To enable "
          "it, set SG_P2_ENABLE_SINGLE_128 to 1 in "
          "csrc/moe/grouped_topk.cpp and rebuild.");
      return false;
    }
  }
}

// =========================================================================
// Path 1: single_group_topk (n_group == 1 && topk_group == 1).
// flashinfer-adapted block / warp kernels with tiered (experts, topk)
// dispatch. Mirrors CUDA namespace single_group_topk.
// =========================================================================
namespace single_group_topk {

static constexpr int BlockDim = 256;
static constexpr float InvalidScore = -INFINITY;

template <int MaxNumExperts, int MaxNumTopExperts>
inline constexpr bool use_tuned_block_path() {
  return MaxNumTopExperts == 16 &&
         (MaxNumExperts == 896 || MaxNumExperts == 1024);
}

template <typename T, typename BiasT, ScoringFunc SF>
[[intel::device_indirectly_callable]] inline void preprocess_score(
    T input,
    BiasT correction_bias,
    float& unbiased_score,
    float& selection_score) {
  unbiased_score = 0.0f;
  selection_score = InvalidScore;
  float const input_float = sycl_cast<float, T>(input);
  float const bias = sycl_cast<float, BiasT>(correction_bias);
  if (!sycl::isfinite(input_float) || !sycl::isfinite(bias)) {
    return;
  }
  float const unbiased = apply_scoring<SF>(input_float);
  float const biased = unbiased + bias;
  if constexpr (SF == SCORING_NONE) {
    if (!sycl::isfinite(biased)) {
      return;
    }
  }
  unbiased_score = unbiased;
  selection_score = biased == 0.0f ? 0.0f : biased;
}

template <typename IdxT>
[[intel::device_indirectly_callable]] inline void write_outputs(
    sycl::sub_group const& sg,
    float lane_selection_score,
    float lane_unbiased,
    int32_t lane_expert,
    int32_t lane,
    int32_t token,
    int32_t topk,
    float* topk_values,
    IdxT* topk_indices,
    bool renormalize,
    float routed_scaling_factor) {
  bool const finite_selection =
      lane < topk && lane_selection_score != InvalidScore;
  lane_unbiased = finite_selection ? lane_unbiased : 0.0f;
  int const finite_count =
      sycl::reduce_over_group(sg, finite_selection ? 1 : 0, sycl::plus<int>());
  float const sum =
      sycl::reduce_over_group(sg, lane_unbiased, sycl::plus<float>());

  if (lane < topk) {
    float output = 0.0f;
    if (finite_count == 0) {
      if (renormalize) {
        output = 1.0f / static_cast<float>(topk);
      }
    } else if (finite_selection) {
      float scale = routed_scaling_factor;
      if (renormalize) {
        scale /= sum + 1e-20f;
      }
      output = lane_unbiased * scale;
    }
    int64_t const output_index = static_cast<int64_t>(token) * topk + lane;
    topk_values[output_index] = output;
    topk_indices[output_index] = static_cast<IdxT>(lane_expert);
  }
}

template <int MaxNumExperts>
struct WarpTopKLaunchConfig {
  static constexpr int DefaultBlockDim =
      MaxNumExperts <= 1024 ? MaxNumExperts : 1024;
  static constexpr int BlockDim = DefaultBlockDim > 256 ? 256 : DefaultBlockDim;
  static constexpr int NumWarps = BlockDim / WARP_SIZE;
  static constexpr int MaxBlockScale =
      (DefaultBlockDim + BlockDim - 1) / BlockDim;
  static constexpr int MaxBlocks = 1024 * MaxBlockScale;

  static int grid_dim(int64_t num_tokens) {
    int64_t const token_blocks = (num_tokens + NumWarps - 1) / NumWarps;
    int64_t const selected =
        token_blocks < MaxBlocks ? token_blocks : MaxBlocks;
    return static_cast<int>(selected > 0 ? selected : 1);
  }
};

template <
    typename T,
    typename BiasT,
    typename IdxT,
    ScoringFunc SF,
    int MaxNumExperts,
    int MaxNumTopExperts>
class single_group_topk_block_impl {
 public:
  single_group_topk_block_impl(
      T const* scores,
      float* topk_values,
      IdxT* topk_indices,
      BiasT const* bias,
      int64_t num_experts,
      int64_t topk,
      bool renormalize,
      float routed_scaling_factor)
      : scores(scores),
        topk_values(topk_values),
        topk_indices(topk_indices),
        bias(bias),
        num_experts(num_experts),
        topk(topk),
        renormalize(renormalize),
        routed_scaling_factor(routed_scaling_factor) {}

  void operator()
      [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    constexpr int NumChunks = (MaxNumExperts + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int WorkerValuesPerLane =
        use_tuned_block_path<MaxNumExperts, MaxNumTopExperts>() ? 8 : 4;
    constexpr int ExpertsPerWorkerWarp = WorkerValuesPerLane * WARP_SIZE;
    using LaneOwnedRange = reduce_topk::
        HighExpertLaneOwnedTopKRange<MaxNumExperts, MaxNumTopExperts>;
    constexpr int NumWorkerWarps =
        (MaxNumExperts + ExpertsPerWorkerWarp - 1) / ExpertsPerWorkerWarp;
    constexpr int NumIntermediate = NumWorkerWarps * MaxNumTopExperts;
    constexpr int MergeValuesPerLane =
        (NumIntermediate + WARP_SIZE - 1) / WARP_SIZE;
    constexpr bool LaneOwnedResourcesFit =
        NumWorkerWarps <= BlockDim / WARP_SIZE && MergeValuesPerLane <= 64;
    constexpr bool UseHierarchicalLaneTopK =
        LaneOwnedRange::kEnabled && LaneOwnedResourcesFit;

    auto& biased_scores = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[MaxNumExperts]>(item.get_group());
    auto& unbiased_scores =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<
            float[MaxNumExperts]>(item.get_group());

    int32_t const token = static_cast<int32_t>(item.get_group(0));
    int32_t const local_id = static_cast<int32_t>(item.get_local_id(0));
    int32_t const lane = local_id % WARP_SIZE;
    int32_t const warp_id = local_id / WARP_SIZE;
    int32_t const num_experts_i32 = static_cast<int32_t>(num_experts);
    int32_t const topk_i32 = static_cast<int32_t>(topk);
    T const* token_scores = scores + static_cast<int64_t>(token) * num_experts;
    auto sg = item.get_sub_group();

    for (int32_t expert = local_id; expert < num_experts_i32;
         expert += BlockDim) {
      preprocess_score<T, BiasT, SF>(
          token_scores[expert],
          bias[expert],
          unbiased_scores[expert],
          biased_scores[expert]);
    }
    sycl::group_barrier(item.get_group());

    if constexpr (UseHierarchicalLaneTopK) {
      auto& intermediate_scores =
          *sycl::ext::oneapi::group_local_memory_for_overwrite<
              float[NumIntermediate]>(item.get_group());
      auto& intermediate_indices =
          *sycl::ext::oneapi::group_local_memory_for_overwrite<
              int32_t[NumIntermediate]>(item.get_group());

      if (warp_id < NumWorkerWarps) {
        float local_scores[WorkerValuesPerLane];
        int32_t local_indices[WorkerValuesPerLane];
#pragma unroll
        for (int index = 0; index < WorkerValuesPerLane; ++index) {
          int32_t const expert =
              warp_id * ExpertsPerWorkerWarp + index * WARP_SIZE + lane;
          local_scores[index] =
              expert < num_experts_i32 ? biased_scores[expert] : InvalidScore;
          local_indices[index] = expert;
        }

        float lane_score;
        int32_t lane_expert;
        reduce_topk::reduceTopKForLane<MaxNumTopExperts>(
            sg,
            lane_score,
            lane_expert,
            local_scores,
            local_indices,
            InvalidScore,
            lane);
        if (lane < MaxNumTopExperts) {
          int32_t const intermediate = warp_id * MaxNumTopExperts + lane;
          bool const active = lane < topk_i32;
          intermediate_scores[intermediate] =
              active ? lane_score : InvalidScore;
          intermediate_indices[intermediate] =
              active ? lane_expert : MaxNumExperts;
        }
      }
      sycl::group_barrier(item.get_group());

      if (warp_id != 0) {
        return;
      }

      float merge_scores[MergeValuesPerLane];
      int32_t merge_indices[MergeValuesPerLane];
#pragma unroll
      for (int index = 0; index < MergeValuesPerLane; ++index) {
        int32_t const intermediate = index * WARP_SIZE + lane;
        bool const active = intermediate < NumIntermediate;
        merge_scores[index] =
            active ? intermediate_scores[intermediate] : InvalidScore;
        merge_indices[index] =
            active ? intermediate_indices[intermediate] : MaxNumExperts;
      }

      float lane_score;
      int32_t lane_expert;
      reduce_topk::reduceTopKForLane<MaxNumTopExperts>(
          sg,
          lane_score,
          lane_expert,
          merge_scores,
          merge_indices,
          InvalidScore,
          lane);
      float const lane_unbiased =
          lane < topk_i32 && lane_expert >= 0 && lane_expert < num_experts_i32
              ? unbiased_scores[lane_expert]
              : 0.0f;
      write_outputs(
          sg,
          lane_score,
          lane_unbiased,
          lane_expert,
          lane,
          token,
          topk_i32,
          topk_values,
          topk_indices,
          renormalize,
          routed_scaling_factor);
    } else {
      if (warp_id != 0) {
        return;
      }

      float local_scores[NumChunks];
      int32_t local_indices[NumChunks];
#pragma unroll
      for (int index = 0; index < NumChunks; ++index) {
        int32_t const expert = index * WARP_SIZE + lane;
        local_scores[index] =
            expert < num_experts_i32 ? biased_scores[expert] : InvalidScore;
        local_indices[index] = expert;
      }

      float top_scores[MaxNumTopExperts];
      int32_t top_experts[MaxNumTopExperts];
      reduce_topk::reduceTopK(
          sg,
          top_scores,
          top_experts,
          local_scores,
          local_indices,
          InvalidScore,
          topk_i32);
      float const lane_score =
          lane < topk_i32 ? top_scores[lane] : InvalidScore;
      int32_t const lane_expert = lane < topk_i32 ? top_experts[lane] : -1;
      float const lane_unbiased =
          lane < topk_i32 && lane_expert >= 0 && lane_expert < num_experts_i32
              ? unbiased_scores[lane_expert]
              : 0.0f;
      write_outputs(
          sg,
          lane_score,
          lane_unbiased,
          lane_expert,
          lane,
          token,
          topk_i32,
          topk_values,
          topk_indices,
          renormalize,
          routed_scaling_factor);
    }
  }

 private:
  T const* scores;
  float* topk_values;
  IdxT* topk_indices;
  BiasT const* bias;
  int64_t num_experts;
  int64_t topk;
  bool renormalize;
  float routed_scaling_factor;
};

template <
    typename T,
    typename BiasT,
    typename IdxT,
    ScoringFunc SF,
    int MaxNumExperts,
    int MaxNumTopExperts>
class single_group_topk_warp_impl {
 public:
  single_group_topk_warp_impl(
      T const* scores,
      float* topk_values,
      IdxT* topk_indices,
      BiasT const* bias,
      int64_t num_tokens,
      int64_t num_experts,
      int64_t topk,
      bool renormalize,
      float routed_scaling_factor)
      : scores(scores),
        topk_values(topk_values),
        topk_indices(topk_indices),
        bias(bias),
        num_tokens(num_tokens),
        num_experts(num_experts),
        topk(topk),
        renormalize(renormalize),
        routed_scaling_factor(routed_scaling_factor) {}

  void operator()
      [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    constexpr int NumChunks = (MaxNumExperts + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int WarpBlockDim = WarpTopKLaunchConfig<MaxNumExperts>::BlockDim;
    using LaneOwnedRange = reduce_topk::
        HighExpertLaneOwnedTopKRange<MaxNumExperts, MaxNumTopExperts>;

    int32_t const local_id = static_cast<int32_t>(item.get_local_id(0));
    int32_t const lane = local_id % WARP_SIZE;
    int32_t const warp_id = local_id / WARP_SIZE;
    int32_t const global_warp =
        static_cast<int32_t>(item.get_group(0)) * WarpBlockDim / WARP_SIZE +
        warp_id;
    int32_t const global_warp_stride =
        static_cast<int32_t>(item.get_group_range(0)) * WarpBlockDim /
        WARP_SIZE;
    int32_t const num_experts_i32 = static_cast<int32_t>(num_experts);
    int32_t const topk_i32 = static_cast<int32_t>(topk);
    int32_t const num_tokens_i32 = static_cast<int32_t>(num_tokens);
    auto sg = item.get_sub_group();

    for (int32_t token = global_warp; token < num_tokens_i32;
         token += global_warp_stride) {
      T const* token_scores =
          scores + static_cast<int64_t>(token) * num_experts;
      float local_scores[NumChunks];
      int32_t local_indices[NumChunks];
#pragma unroll
      for (int index = 0; index < NumChunks; ++index) {
        int32_t const expert = index * WARP_SIZE + lane;
        float unbiased;
        float selection;
        if (expert < num_experts_i32) {
          preprocess_score<T, BiasT, SF>(
              token_scores[expert], bias[expert], unbiased, selection);
        } else {
          selection = InvalidScore;
        }
        local_scores[index] = selection;
        local_indices[index] = expert;
      }

      float lane_score;
      int32_t lane_expert;
      if constexpr (LaneOwnedRange::kEnabled) {
        reduce_topk::reduceTopKForLane<MaxNumTopExperts>(
            sg,
            lane_score,
            lane_expert,
            local_scores,
            local_indices,
            InvalidScore,
            lane);
      } else {
        float top_scores[MaxNumTopExperts];
        int32_t top_experts[MaxNumTopExperts];
        reduce_topk::reduceTopK(
            sg,
            top_scores,
            top_experts,
            local_scores,
            local_indices,
            InvalidScore,
            topk_i32);
        lane_score = lane < topk_i32 ? top_scores[lane] : InvalidScore;
        lane_expert = lane < topk_i32 ? top_experts[lane] : -1;
      }

      float lane_unbiased = 0.0f;
      if (lane < topk_i32 && lane_expert >= 0 &&
          lane_expert < num_experts_i32) {
        lane_unbiased = lane_score - sycl_cast<float, BiasT>(bias[lane_expert]);
      }
      write_outputs(
          sg,
          lane_score,
          lane_unbiased,
          lane_expert,
          lane,
          token,
          topk_i32,
          topk_values,
          topk_indices,
          renormalize,
          routed_scaling_factor);
    }
  }

 private:
  T const* scores;
  float* topk_values;
  IdxT* topk_indices;
  BiasT const* bias;
  int64_t num_tokens;
  int64_t num_experts;
  int64_t topk;
  bool renormalize;
  float routed_scaling_factor;
};

template <
    typename T,
    typename BiasT,
    typename IdxT,
    ScoringFunc SF,
    int MaxNumExperts,
    int MaxNumTopExperts>
void launch_tier(
    sycl::queue& queue,
    T* scores,
    float* topk_values,
    IdxT* topk_indices,
    BiasT const* bias,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t topk,
    bool renormalize,
    double routed_scaling_factor) {
  // Only instantiate the kernel(s) a tier can actually reach. Some selection
  // predicates are compile-time constant per tier, so we skip emitting (and AOT
  // compiling) kernels that are provably never launched, with no behavior
  // change:
  //   * block-only when use_tuned_block_path() or MaxNumExperts > 1024.
  //   * warp-only  when MaxNumExperts < 256 (the runtime predicates
  //     num_experts >= 1024 / >= 256 can never hold since num_experts <=
  //     MaxNumExperts for this tier).
  constexpr bool kBlockOnly =
      use_tuned_block_path<MaxNumExperts, MaxNumTopExperts>() ||
      MaxNumExperts > 1024;
  constexpr bool kWarpOnly = !kBlockOnly && MaxNumExperts < 256;
  float const scale = static_cast<float>(routed_scaling_factor);
  // One work-group per token only pays off for small batches: on both BMG
  // and CRI the warp kernel is faster from ~128 tokens on.
  bool const use_block_kernel = kBlockOnly || num_experts >= 1024 ||
                                (num_experts >= 256 && num_tokens <= 64);

  auto submit_block = [&]() {
    sycl::range<1> grid(static_cast<size_t>(num_tokens));
    sycl::range<1> block(static_cast<size_t>(BlockDim));
    vllm::xpu::sycl_kernel_submit(
        queue,
        sycl::nd_range<1>(grid * block, block),
        single_group_topk_block_impl<
            T,
            BiasT,
            IdxT,
            SF,
            MaxNumExperts,
            MaxNumTopExperts>(
            scores,
            topk_values,
            topk_indices,
            bias,
            num_experts,
            topk,
            renormalize,
            scale));
  };
  auto submit_warp = [&]() {
    using WarpConfig = WarpTopKLaunchConfig<MaxNumExperts>;
    sycl::range<1> grid(static_cast<size_t>(WarpConfig::grid_dim(num_tokens)));
    sycl::range<1> block(static_cast<size_t>(WarpConfig::BlockDim));
    vllm::xpu::sycl_kernel_submit(
        queue,
        sycl::nd_range<1>(grid * block, block),
        single_group_topk_warp_impl<
            T,
            BiasT,
            IdxT,
            SF,
            MaxNumExperts,
            MaxNumTopExperts>(
            scores,
            topk_values,
            topk_indices,
            bias,
            num_tokens,
            num_experts,
            topk,
            renormalize,
            scale));
  };

  if constexpr (kBlockOnly) {
    submit_block();
  } else if constexpr (kWarpOnly) {
    submit_warp();
  } else {
    if (use_block_kernel) {
      submit_block();
    } else {
      submit_warp();
    }
  }
}

template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
bool invoke(
    sycl::queue& queue,
    T* scores,
    float* topk_values,
    IdxT* topk_indices,
    BiasT const* bias,
    int64_t num_tokens,
    int64_t num_experts,
    int64_t topk,
    bool renormalize,
    double routed_scaling_factor) {
  // Tiered (experts, topk) dispatch table. Each tier is an (E, TK)
  // specialization that instantiates heavy, fully unrolled SYCL kernels and is
  // AOT-compiled for every target device, so binary size grows roughly
  // linearly with the number of ENABLED tiers. We compile only the tiers our
  // shipped models exercise; the rest stay in the table as disabled entry
  // points so the dispatch never silently loses a case.
  //
  // SG_TIER(ENABLED, E, TK):
  //   ENABLED == 1 : compiled; a matching request launches it.
  //   ENABLED == 0 : NOT compiled (no kernel instantiated). A matching request
  //                  logs a one-time hint naming the tier, then returns false
  //                  so the caller falls back to the (correct but slower)
  //                  path 2 / path 3 kernels. Behavior stays correct.
  //
  // To (re-)enable a tier for a new model: set its flag to 1 and rebuild.
#define SG_TIER(ENABLED, E, TK)                                        \
  if (num_experts <= (E) && topk <= (TK)) {                            \
    if constexpr ((ENABLED) != 0) {                                    \
      launch_tier<T, BiasT, IdxT, SF, (E), (TK)>(                      \
          queue,                                                       \
          scores,                                                      \
          topk_values,                                                 \
          topk_indices,                                                \
          bias,                                                        \
          num_tokens,                                                  \
          num_experts,                                                 \
          topk,                                                        \
          renormalize,                                                 \
          routed_scaling_factor);                                      \
      return true;                                                     \
    } else {                                                           \
      TORCH_WARN_ONCE(                                                 \
          "grouped_topk: single-group fast-path tier (experts<=" #E    \
          ", topk<=" #TK                                               \
          ") is not compiled in this build; falling "                  \
          "back to a slower path. To enable it, set its SG_TIER flag " \
          "to 1 in csrc/moe/grouped_topk.cpp and rebuild.");           \
      return false;                                                    \
    }                                                                  \
  }
  if constexpr (SF == SCORING_SIGMOID) {
    // Shipped sigmoid single-group models: GLM-5-next (288/topk7),
    // Hunyuan-V3 (192/topk8), Hunyuan-V4 (256/topk8), DeepSeek (256/topk8).
    SG_TIER(1, 128, 8)
    SG_TIER(1, 256, 8)
    SG_TIER(1, 384, 8)
    SG_TIER(0, 512, 8)
    SG_TIER(0, 512, 22)
    SG_TIER(0, 768, 16)
    SG_TIER(0, 896, 16)
    SG_TIER(0, 1024, 16)
  } else {
    // No shipped model currently uses the softmax (SCORING_NONE) single-group
    // fast path, so every tier here is a disabled entry point.
    SG_TIER(0, 128, 4)
    SG_TIER(0, 128, 8)
    SG_TIER(0, 160, 8)
    SG_TIER(0, 256, 8)
    SG_TIER(0, 256, 16)
    SG_TIER(0, 512, 8)
    SG_TIER(0, 512, 16)
    SG_TIER(0, 512, 22)
    SG_TIER(0, 512, 32)
    SG_TIER(0, 576, 8)
    SG_TIER(0, 768, 16)
    SG_TIER(0, 896, 16)
    SG_TIER(0, 1024, 16)
  }
#undef SG_TIER
  return false;
}

}  // namespace single_group_topk

// -------------------------------------------------------------------------
// invokeNoAuxTcFused: 3-way dispatch entry (mirrors CUDA invokeNoAuxTc).
//   1. single_group_topk fast path  (n_group==1 && topk_group==1, tiered)
//   2. grouped_topk_fused_small_expert_count  (register reduceTopK)
//   3. WarpSelect fallback
// -------------------------------------------------------------------------
template <typename T, typename BiasT, typename IdxT, ScoringFunc SF>
void invokeNoAuxTcFused(
    T* scores,
    float* topk_values,
    IdxT* topk_indices,
    BiasT const* bias,
    int64_t const num_tokens,
    int64_t const num_experts,
    int64_t const n_group,
    int64_t const topk_group,
    int64_t const topk,
    bool const renormalize,
    double const routed_scaling_factor,
    sycl::queue& queue) {
  // Path 1: single-group tiered fast path.
  if (n_group == 1 && topk_group == 1 &&
      single_group_topk::invoke<T, BiasT, IdxT, SF>(
          queue,
          scores,
          topk_values,
          topk_indices,
          bias,
          num_tokens,
          num_experts,
          topk,
          renormalize,
          routed_scaling_factor)) {
    return;
  }

  // Path 2: register-resident small-expert-count kernel.
  // topk == MaxSupportedTopExperts (22) is only valid for the 512-expert
  // Nemotron specialization, whose register arrays are sized for 22. Any
  // smaller expert count with topk > DefaultMaxNumTopExperts must fall through
  // to WarpSelect (path 3); otherwise it would reach a path-2 tier whose
  // capacity is only 8 and overrun topScores/topExperts.
  bool const is_single_group =
      (n_group == 1) && (topk_group == 1) &&
      (num_experts <= MaxSupportedExpertCount) &&
      (topk <= DefaultMaxNumTopExperts ||
       (topk == MaxSupportedTopExperts && num_experts == NumNemotronExperts));

  int64_t const experts_per_group = num_experts / n_group;
  bool const is_multi_group =
      (n_group > 1) && (num_experts <= NumDeepseekExperts) &&
      (experts_per_group <= WARP_SIZE) &&
      (experts_per_group * topk_group <= MaxNumExpertsUnit) &&
      (topk <= DefaultMaxNumTopExperts) && (topk_group <= MaxNumTopGroups);

  if ((is_single_group || is_multi_group) &&
      launchSmallExpertCount<T, BiasT, IdxT, SF>(
          queue,
          scores,
          topk_values,
          topk_indices,
          bias,
          num_tokens,
          n_group,
          topk_group,
          topk,
          num_experts,
          renormalize,
          routed_scaling_factor,
          is_single_group)) {
    return;
  }

  // Path 3: WarpSelect fallback.
  launchGroupedTopkWarpSelect<T, BiasT, IdxT, SF>(
      scores,
      topk_values,
      topk_indices,
      bias,
      num_tokens,
      num_experts,
      n_group,
      topk_group,
      topk,
      renormalize,
      routed_scaling_factor,
      queue);
}

#define INSTANTIATE_NOAUX_TC_FUSED(T, BiasT, IdxT, SF)  \
  template void invokeNoAuxTcFused<T, BiasT, IdxT, SF>( \
      T * scores,                                       \
      float* topk_values,                               \
      IdxT* topk_indices,                               \
      BiasT const* bias,                                \
      int64_t const num_tokens,                         \
      int64_t const num_experts,                        \
      int64_t const n_group,                            \
      int64_t const topk_group,                         \
      int64_t const topk,                               \
      bool const renormalize,                           \
      double const routed_scaling_factor,               \
      sycl::queue& queue);

// The correction bias (e_score_correction_bias) is always float32 in every
// caller, and every kernel converts it to float on first use, so BiasT is
// fixed to float. This avoids a 3x template-instantiation blow-up (and the
// corresponding AOT binary size increase) over bias dtype.
INSTANTIATE_NOAUX_TC_FUSED(float, float, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC_FUSED(sycl::half, float, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC_FUSED(
    sycl::ext::oneapi::bfloat16, float, int32_t, SCORING_SIGMOID);
INSTANTIATE_NOAUX_TC_FUSED(float, float, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC_FUSED(sycl::half, float, int32_t, SCORING_NONE);
INSTANTIATE_NOAUX_TC_FUSED(
    sycl::ext::oneapi::bfloat16, float, int32_t, SCORING_NONE);

}  // end namespace moe
}  // namespace vllm

// -------------------------------------------------------------------------
// Python binding: fused grouped topk with separate bias + scoring_func.
// Mirrors the CUDA grouped_topk signature in grouped_topk_kernels.cu.
// topk_values output is always float32.
// -------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> grouped_topk(
    torch::Tensor const& scores,
    int64_t n_group,
    int64_t topk_group,
    int64_t topk,
    bool renormalize,
    double routed_scaling_factor,
    torch::Tensor const& bias,
    int64_t scoring_func) {
  auto data_type = scores.scalar_type();
  auto bias_type = bias.scalar_type();
  auto input_size = scores.sizes();
  int64_t num_tokens = input_size[0];
  int64_t num_experts = input_size[1];
  TORCH_CHECK(input_size.size() == 2, "scores must be a 2D Tensor");
  TORCH_CHECK(
      num_experts % n_group == 0, "num_experts should be divisible by n_group");
  TORCH_CHECK(
      n_group <= 32, "n_group should be smaller than or equal to 32 for now");
  TORCH_CHECK(topk <= 32, "topk should be smaller than or equal to 32 for now");
  TORCH_CHECK(
      topk <= topk_group * (num_experts / n_group),
      "topk must be <= topk_group * (num_experts / n_group)");
  TORCH_CHECK(
      scoring_func == vllm::moe::SCORING_NONE ||
          scoring_func == vllm::moe::SCORING_SIGMOID,
      "scoring_func must be SCORING_NONE (0) or SCORING_SIGMOID (1)");

  // topk_values is always float32 (matches CUDA behavior).
  torch::Tensor topk_values = torch::empty(
      {num_tokens, topk}, torch::dtype(torch::kFloat32).device(torch::kXPU));
  torch::Tensor topk_indices = torch::empty(
      {num_tokens, topk}, torch::dtype(torch::kInt32).device(torch::kXPU));

  auto& queue = vllm::xpu::vllmGetQueue();

  auto sf = static_cast<vllm::moe::ScoringFunc>(scoring_func);

#define LAUNCH_FUSED_SF(T, BiasT, IdxT)                                     \
  do {                                                                      \
    switch (sf) {                                                           \
      case vllm::moe::SCORING_NONE:                                         \
        vllm::moe::                                                         \
            invokeNoAuxTcFused<T, BiasT, IdxT, vllm::moe::SCORING_NONE>(    \
                reinterpret_cast<T*>(scores.mutable_data_ptr()),            \
                reinterpret_cast<float*>(topk_values.mutable_data_ptr()),   \
                reinterpret_cast<IdxT*>(topk_indices.mutable_data_ptr()),   \
                reinterpret_cast<BiasT const*>(bias.data_ptr()),            \
                num_tokens,                                                 \
                num_experts,                                                \
                n_group,                                                    \
                topk_group,                                                 \
                topk,                                                       \
                renormalize,                                                \
                routed_scaling_factor,                                      \
                queue);                                                     \
        break;                                                              \
      case vllm::moe::SCORING_SIGMOID:                                      \
        vllm::moe::                                                         \
            invokeNoAuxTcFused<T, BiasT, IdxT, vllm::moe::SCORING_SIGMOID>( \
                reinterpret_cast<T*>(scores.mutable_data_ptr()),            \
                reinterpret_cast<float*>(topk_values.mutable_data_ptr()),   \
                reinterpret_cast<IdxT*>(topk_indices.mutable_data_ptr()),   \
                reinterpret_cast<BiasT const*>(bias.data_ptr()),            \
                num_tokens,                                                 \
                num_experts,                                                \
                n_group,                                                    \
                topk_group,                                                 \
                topk,                                                       \
                renormalize,                                                \
                routed_scaling_factor,                                      \
                queue);                                                     \
        break;                                                              \
      default:                                                              \
        throw std::invalid_argument("Unsupported scoring_func");            \
        break;                                                              \
    }                                                                       \
  } while (0)

#define LAUNCH_FUSED(T, IdxT)                                           \
  do {                                                                  \
    /* The correction bias is always float32 (every caller allocates it \
     * as float32 and the kernels immediately cast it to float), so     \
     * only the float BiasT specialization is instantiated. */          \
    TORCH_CHECK(                                                        \
        bias_type == torch::kFloat32,                                   \
        "Invalid bias dtype, grouped_topk only supports float32 bias"); \
    LAUNCH_FUSED_SF(T, float, IdxT);                                    \
  } while (0)

  switch (data_type) {
    case torch::kFloat16:
      LAUNCH_FUSED(sycl::half, int32_t);
      break;
    case torch::kFloat32:
      LAUNCH_FUSED(float, int32_t);
      break;
    case torch::kBFloat16:
      LAUNCH_FUSED(sycl::ext::oneapi::bfloat16, int32_t);
      break;
    default:
      throw std::invalid_argument(
          "Invalid dtype, only supports float16, float32, and bfloat16");
      break;
  }
#undef LAUNCH_FUSED
#undef LAUNCH_FUSED_SF

  return {topk_values, topk_indices};
}
