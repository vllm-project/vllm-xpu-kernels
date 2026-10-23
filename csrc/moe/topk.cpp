#include <sycl/sycl.hpp>

#include "../utils.h"
#include "../dispatch_utils.h"
#include "sycl_launch.h"
#include "packed_topk.hpp"
#include "topk_net.hpp"

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
static constexpr int WARP_SIZE = 32;

namespace vllm {
namespace moe {
enum class ScoringFunc {
  SOFTMAX = 0,
  SIGMOID = 1,
};

static inline float sigmoid(float x) { return 1.0f / (1.0f + sycl::exp(-x)); }

template <typename T>
static inline float sigmoid_typed(T x) {
  const float val = sigmoid(static_cast<float>(x));
  return static_cast<float>(static_cast<T>(val));
}
// ====================== Softmax things ===============================
// We have our own implementation of softmax here so we can support transposing
// the output in the softmax kernel when we extend this module to support
// expert-choice routing.
template <int TPB, typename InputdType>
class MoeSoftmax {
 public:
  MoeSoftmax(
      sycl::local_accessor<float, 1>& slm,
      const InputdType* input,
      const bool* finished,
      float* output,
      const int num_cols)
      : slm(slm),
        input(input),
        finished(finished),
        output(output),
        num_cols(num_cols) {}

  void operator()
      [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    void* slm_ptr = static_cast<void*>(
        slm.template get_multi_ptr<sycl::access::decorated::no>().get());

    float* normalizing_factor = reinterpret_cast<float*>(slm_ptr);
    float* float_max = normalizing_factor + 1;

    auto group = item.get_group();
    auto local_id_x = item.get_local_id(0);
    auto group_id_x = item.get_group(0);

    const int thread_row_offset = group_id_x * num_cols;

    float threadData(INFINITY * -1);

    // Don't touch finished rows.
    if ((finished != nullptr) && finished[group_id_x]) {
      return;
    }

    for (int ii = local_id_x; ii < num_cols; ii += TPB) {
      const int idx = thread_row_offset + ii;
      threadData = MAX(static_cast<float>(input[idx]), threadData);
    }

    const float maxElem =
        sycl::reduce_over_group(group, threadData, sycl::maximum<float>());
    if (local_id_x == 0) {
      *float_max = maxElem;
    }
    sycl::group_barrier(item.get_group());

    threadData = 0;

    for (int ii = local_id_x; ii < num_cols; ii += TPB) {
      const int idx = thread_row_offset + ii;
      threadData += sycl::exp((static_cast<float>(input[idx]) - *float_max));
    }

    const auto Z = sycl::reduce_over_group(group, threadData, sycl::plus<>());

    if (local_id_x == 0) {
      *normalizing_factor = 1.f / Z;
    }
    sycl::group_barrier(item.get_group());

    for (int ii = local_id_x; ii < num_cols; ii += TPB) {
      const int idx = thread_row_offset + ii;
      const float val =
          sycl::exp((static_cast<float>(input[idx]) - (*float_max))) *
          (*normalizing_factor);
      output[idx] = val;
    }
  }

 private:
  sycl::local_accessor<float, 1> slm;
  const InputdType* input;
  const bool* finished;
  float* output;
  const int num_cols;
};

template <int TPB, typename InputdType>
class MoeSigmoid {
 public:
  MoeSigmoid(
      const InputdType* input,
      const bool* finished,
      float* output,
      const int num_cols)
      : input(input), finished(finished), output(output), num_cols(num_cols) {}

  void operator()
      [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    auto local_id_x = item.get_local_id(0);
    auto group_id_x = item.get_group(0);

    const int thread_row_offset = group_id_x * num_cols;

    // Don't touch finished rows.
    if ((finished != nullptr) && finished[group_id_x]) {
      return;
    }

    for (int ii = local_id_x; ii < num_cols; ii += TPB) {
      const int idx = thread_row_offset + ii;
      output[idx] = sigmoid_typed(input[idx]);
    }
  }

 private:
  const InputdType* input;
  const bool* finished;
  float* output;
  const int num_cols;
};

template <int TPB, typename IndType>
class MoeTopK {
 public:
  MoeTopK(
      const float* inputs_after_softmax,
      const bool* finished,
      float* output,
      IndType* indices,
      int* source_rows,
      const int num_experts,
      const int k,
      const int start_expert,
      const int end_expert,
      const bool renormalize,
      const float* bias,
      const double routed_scaling_factor,
      const bool* is_padding)
      : inputs_after_softmax(inputs_after_softmax),
        finished(finished),
        output(output),
        indices(indices),
        source_rows(source_rows),
        num_experts(num_experts),
        k(k),
        start_expert(start_expert),
        end_expert(end_expert),
        renormalize(renormalize),
        bias(bias),
        routed_scaling_factor(routed_scaling_factor),
        is_padding(is_padding) {}

  void operator()
      [[sycl::reqd_sub_group_size(WARP_SIZE)]] (sycl::nd_item<1> item) const {
    int kIdx;
    float kVal;

    auto group = item.get_group();
    auto local_id_x = item.get_local_id(0);
    auto group_id_x = item.get_group(0);

    const int num_rows = item.get_group_range(0);
    const int block_row = group_id_x;

    const bool row_is_active = finished ? !finished[block_row] : true;
    const bool is_pad_row = is_padding != nullptr && is_padding[block_row];
    const int thread_read_offset = group_id_x * num_experts;
    float sum_val = 0.0f;
    for (int k_idx = 0; k_idx < k; ++k_idx) {
      kIdx = 0;
      kVal = -1.f;  // This is OK because inputs are probabilities

      int inpIdx;
      float inpVal;
      for (int expert = local_id_x; expert < num_experts; expert += TPB) {
        const int idx = thread_read_offset + expert;
        inpIdx = expert;
        inpVal =
            inputs_after_softmax[idx] + (bias != nullptr ? bias[expert] : 0.0f);

        for (int prior_k = 0; prior_k < k_idx; ++prior_k) {
          const int prior_winning_expert = indices[k * block_row + prior_k];

          if (prior_winning_expert == expert) {
            inpIdx = kIdx;
            inpVal = kVal;
          }
        }

        if (inpVal > kVal) {
          kIdx = inpIdx;
          kVal = inpVal;
        }
      }

      const float resultVal =
          sycl::reduce_over_group(group, kVal, sycl::maximum<float>());
      const int resultIdx = sycl::reduce_over_group(
          group, resultVal == kVal ? kIdx : 0x7FFFFFFF, sycl::minimum<int>());
      sum_val += is_pad_row
                     ? 0.0f
                     : inputs_after_softmax[thread_read_offset + resultIdx];

      if (local_id_x == 0) {
        // Ignore experts the node isn't responsible for with expert parallelism
        const int expert = resultIdx;
        const bool node_uses_expert =
            expert >= start_expert && expert < end_expert;
        const bool should_process_row = row_is_active && node_uses_expert;

        const int idx = k * block_row + k_idx;
        output[idx] = is_pad_row
                          ? 0.0f
                          : inputs_after_softmax[thread_read_offset + expert];
        indices[idx] =
            is_pad_row
                ? static_cast<IndType>(-1)
                : (should_process_row ? (expert - start_expert) : num_experts);
        assert(is_pad_row || indices[idx] >= 0);
        source_rows[idx] = k_idx * num_rows + block_row;
      }
      sycl::group_barrier(item.get_group());
    }

    if (local_id_x == 0) {
      float scale = static_cast<float>(routed_scaling_factor);
      if (renormalize) {
        const float denom = sum_val > 0.0f ? sum_val : 1.0f;
        scale /= denom;
      }
      for (int k_idx = 0; k_idx < k; ++k_idx) {
        const int idx = k * block_row + k_idx;
        output[idx] *= scale;
      }
    }
  }

 private:
  const float* inputs_after_softmax;
  const bool* finished;
  float* output;
  IndType* indices;
  int* source_rows;
  const int num_experts;
  const int k;
  const int start_expert;
  const int end_expert;
  const bool renormalize;
  const float* bias;
  const double routed_scaling_factor;
  const bool* is_padding;
};

// ====================== TopK softmax things ===============================

/*
  A Top-K gating softmax written to exploit when the number of experts in the
  MoE layers are a small power of 2. This allows us to cleanly share the rows
  among the threads in a single warp and eliminate communication between warps
  (so no need to use shared mem).

  It fuses the softmax, max and argmax into a single kernel.

  Limitations:
  1) This implementation is optimized for when the number of experts is a small
  power of 2. Additionally it also supports when number of experts is multiple
  of 64 which is still faster than the computing softmax and topK separately. 2)
  This implementation assumes k is small, but will work for any k.
*/

struct EmptyTopkScratch {};

template <
    int VPT,
    int NUM_EXPERTS,
    int WARPS_PER_CTA,
    int BYTES_PER_LDG,
    int WARP_SIZE_PARAM,
    typename InputdType,
    typename IndType,
    ScoringFunc ScoringFuncParam,
    bool HAS_BIAS,
    bool COMPACT>
class TopKGating {
  using Scratch = std::conditional_t<
      COMPACT,
      sycl::local_accessor<uint64_t, 1>,
      EmptyTopkScratch>;

 public:
  TopKGating(
      Scratch candidate_scratch,
      const InputdType* input,
      const bool* finished,
      float* output,
      const int num_rows,
      IndType* indices,
      int* source_rows,
      const int k,
      const int start_expert,
      const int end_expert,
      const bool renormalize,
      const float* bias,
      const double routed_scaling_factor,
      const bool* is_padding)
      : candidate_scratch(candidate_scratch),
        input(input),
        finished(finished),
        output(output),
        num_rows(num_rows),
        indices(indices),
        source_rows(source_rows),
        k(k),
        start_expert(start_expert),
        end_expert(end_expert),
        renormalize(renormalize),
        bias(bias),
        routed_scaling_factor(routed_scaling_factor),
        is_padding(is_padding) {}

  void operator() [[sycl::reqd_sub_group_size(WARP_SIZE_PARAM)]] (
      sycl::nd_item<2> item) const {
    auto sg = item.get_sub_group();
    auto local_id_x = item.get_local_id(1);
    auto local_id_y = item.get_local_id(0);
    auto group_id_x = item.get_group(1);
    // We begin by enforcing compile time assertions and setting up compile time
    // constants.
    static_assert(
        BYTES_PER_LDG == (BYTES_PER_LDG & -BYTES_PER_LDG),
        "BYTES_PER_LDG must be power of 2");
    static_assert(BYTES_PER_LDG <= 16, "BYTES_PER_LDG must be leq 16");

    // Number of bytes each thread pulls in per load
    static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(InputdType);
    static constexpr int ELTS_PER_ROW = NUM_EXPERTS;
    static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
    static constexpr int LDG_PER_THREAD = VPT / ELTS_PER_LDG;

    // Restrictions based on previous section.
    static_assert(
        VPT % ELTS_PER_LDG == 0,
        "The elements per thread must be a multiple of the elements per ldg");
    static_assert(
        WARP_SIZE_PARAM % THREADS_PER_ROW == 0,
        "The threads per row must cleanly divide the threads per warp");
    static_assert(
        THREADS_PER_ROW == (THREADS_PER_ROW & -THREADS_PER_ROW),
        "THREADS_PER_ROW must be power of 2");
    static_assert(
        THREADS_PER_ROW <= WARP_SIZE_PARAM,
        "THREADS_PER_ROW can be at most warp size");

    // We have NUM_EXPERTS elements per row. We specialize for small #experts
    static constexpr int ELTS_PER_WARP = WARP_SIZE_PARAM * VPT;
    static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;
    static constexpr int ROWS_PER_CTA = WARPS_PER_CTA * ROWS_PER_WARP;

    // Restrictions for previous section.
    static_assert(
        ELTS_PER_WARP % ELTS_PER_ROW == 0,
        "The elts per row must cleanly divide the total elt per warp");

    // ===================== From this point, we finally start computing
    // run-time variables. ========================

    // Compute CTA and warp rows. We pack multiple rows into a single warp, and
    // a block contains WARPS_PER_CTA warps. This, each block processes a chunk
    // of rows. We start by computing the start row for each block.
    const int cta_base_row = group_id_x * ROWS_PER_CTA;

    // Now, using the base row per thread block, we compute the base row per
    // warp.
    const int warp_base_row = cta_base_row + local_id_y * ROWS_PER_WARP;

    // The threads in a warp are split into sub-groups that will work on a row.
    // We compute row offset for each thread sub-group
    const int thread_row_in_warp = local_id_x / THREADS_PER_ROW;
    const int thread_row = warp_base_row + thread_row_in_warp;

    // Threads with indices out of bounds should early exit here.
    if (thread_row >= num_rows) {
      return;
    }
    const bool row_is_active = finished ? !finished[thread_row] : true;
    const bool is_pad_row = is_padding != nullptr && is_padding[thread_row];

    // We finally start setting up the read pointers for each thread. First,
    // each thread jumps to the start of the row it will read.
    const InputdType* thread_row_ptr = input + thread_row * ELTS_PER_ROW;

    // Now, we compute the group each thread belong to in order to determine the
    // first column to start loads.
    const int thread_group_idx = local_id_x % THREADS_PER_ROW;
    const int first_elt_read_by_thread = thread_group_idx * ELTS_PER_LDG;
    const InputdType* thread_read_ptr =
        thread_row_ptr + first_elt_read_by_thread;

    // Finally, we pull in the data from global mem
    InputdType row_chunk_load[VPT];
#pragma unroll
    for (int ii = 0; ii < LDG_PER_THREAD; ++ii) {
#pragma unroll
      for (int jj = 0; jj < ELTS_PER_LDG; ++jj) {
        row_chunk_load[ii * ELTS_PER_LDG + jj] =
            thread_read_ptr[ii * THREADS_PER_ROW * ELTS_PER_LDG + jj];
      }
    }

    float row_chunk[VPT];
#pragma unroll
    for (int ii = 0; ii < VPT; ++ii) {
      row_chunk[ii] = static_cast<float>(row_chunk_load[ii]);
    }

    // First, we perform a max reduce within the thread. We can do the max in
    // fp16 safely (I think) and just convert to float afterwards for the exp +
    // sum reduction.
    if constexpr (ScoringFuncParam == ScoringFunc::SOFTMAX) {
      float thread_max = row_chunk[0];
#pragma unroll
      for (int ii = 1; ii < VPT; ++ii) {
        thread_max = MAX(thread_max, row_chunk[ii]);
      }

      // Now, we find the max within the thread group and distribute among the
      // threads. We use a butterfly reduce.
      if constexpr (THREADS_PER_ROW == WARP_SIZE_PARAM) {
        thread_max =
            sycl::reduce_over_group(sg, thread_max, sycl::maximum<float>());
      } else {
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
          auto other_thread_max =
              sycl::permute_group_by_xor(sg, thread_max, mask);
          thread_max =
              thread_max > other_thread_max ? thread_max : other_thread_max;
        }
      }

      // From this point, thread max in all the threads have the max within the
      // row. Now, we subtract the max from each element in the thread and take
      // the exp. We also compute the thread local sum.
      float row_sum = 0;
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk[ii] = sycl::native::exp(row_chunk[ii] - thread_max);
        row_sum += row_chunk[ii];
      }

      // Now, we perform the sum reduce within each thread group. Similar to the
      // max reduce, we use a bufferfly pattern.
      if constexpr (THREADS_PER_ROW == WARP_SIZE_PARAM) {
        row_sum = sycl::reduce_over_group(sg, row_sum, sycl::plus<float>());
      } else {
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
          row_sum += sycl::permute_group_by_xor(sg, row_sum, mask);
        }
      }

      // From this point, all threads have the max and the sum for their rows in
      // the thread_max and thread_sum variables respectively. Finally, we can
      // scale the rows for the softmax. Technically, for top-k gating we don't
      // need to compute the entire softmax row. We can likely look at the maxes
      // and only compute for the top-k values in the row. However, this kernel
      // will likely not be a bottle neck and it seems better to closer match
      // torch and find the argmax after computing the softmax.
      const float reciprocal_row_sum = 1.f / row_sum;

#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk[ii] = row_chunk[ii] * reciprocal_row_sum;
      }
    } else {
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk[ii] = sigmoid_typed(static_cast<InputdType>(row_chunk[ii]));
      }
    }

    static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;

    if constexpr (COMPACT) {
      if (compact_topk<ELTS_PER_LDG, COLS_PER_GROUP_LDG>(
              row_chunk,
              sg,
              local_id_y * WARP_SIZE_PARAM,
              first_elt_read_by_thread,
              thread_row,
              row_is_active,
              is_pad_row)) {
        return;
      }
    }

    // If bias is not null, use biased value for selection
    float row_chunk_with_bias[VPT];
    // Apply correction bias
    if constexpr (HAS_BIAS) {
#pragma unroll
      for (int ldg = 0; ldg < LDG_PER_THREAD; ++ldg) {
#pragma unroll
        for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
          const int expert =
              first_elt_read_by_thread + ldg * COLS_PER_GROUP_LDG + ii;
          float bias_val = expert < NUM_EXPERTS ? bias[expert] : 0.0f;
          row_chunk_with_bias[ldg * ELTS_PER_LDG + ii] =
              row_chunk[ldg * ELTS_PER_LDG + ii] + bias_val;
        }
      }
    } else {
#pragma unroll
      for (int ii = 0; ii < VPT; ++ii) {
        row_chunk_with_bias[ii] = row_chunk[ii];
      }
    }

    // Now, softmax_res contains the softmax of the row chunk. Now, I want to
    // find the topk elements in each row, along with the max index.
    int start_col = first_elt_read_by_thread;
    float sum_val = 0.0f;
    float selected_weight = 0.0f;
    int selected_expert = 0;

    for (int k_idx = 0; k_idx < k; ++k_idx) {
      // First, each thread does the local argmax
      float max_val_with_bias = row_chunk_with_bias[0];
      float max_val = row_chunk[0];
      int expert_local = start_col;
      if constexpr (
          !HAS_BIAS && VPT >= 8 && VPT % 4 == 0 &&
          THREADS_PER_ROW == WARP_SIZE_PARAM) {
        local_argmax<ELTS_PER_LDG, COLS_PER_GROUP_LDG>(
            row_chunk_with_bias, start_col, max_val_with_bias, expert_local);
      } else {
#pragma unroll
        for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD;
             ++ldg, col += COLS_PER_GROUP_LDG) {
#pragma unroll
          for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
            float val_with_bias = row_chunk_with_bias[ldg * ELTS_PER_LDG + ii];
            float val = row_chunk[ldg * ELTS_PER_LDG + ii];

            // Columns with the smallest index are processed first and only
            // updated if > (not >=).
            if (val_with_bias > max_val_with_bias) {
              max_val_with_bias = val_with_bias;
              max_val = val;
              expert_local = col + ii;
            }
          }
        }
      }

      // Now, we perform the argmax reduce. We use the butterfly pattern so
      // threads reach consensus about the max. This will be useful for K > 1 so
      // that the threads can agree on "who" had the max value. That thread can
      // then blank out their max with -inf and the warp can run more
      // iterations...
      int expert = expert_local;
      if constexpr (THREADS_PER_ROW == WARP_SIZE_PARAM) {
        const float local_max_with_bias = max_val_with_bias;
        max_val_with_bias = sycl::reduce_over_group(
            sg, max_val_with_bias, sycl::maximum<float>());
        expert = sycl::reduce_over_group(
            sg,
            local_max_with_bias == max_val_with_bias ? expert_local
                                                     : 0x7fffffff,
            sycl::minimum<int>());
        if constexpr (HAS_BIAS) {
          max_val = sycl::select_from_group(
              sg, max_val, (expert / ELTS_PER_LDG) % THREADS_PER_ROW);
        } else {
          max_val = max_val_with_bias;
        }
      } else {
#pragma unroll
        for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
          float other_max_with_bias =
              sycl::permute_group_by_xor(sg, max_val_with_bias, mask);
          float other_max = sycl::permute_group_by_xor(sg, max_val, mask);
          int other_expert = sycl::permute_group_by_xor(sg, expert, mask);

          // Lower indices win ties in every thread.
          if (other_max_with_bias > max_val_with_bias ||
              (other_max_with_bias == max_val_with_bias &&
               other_expert < expert)) {
            max_val_with_bias = other_max_with_bias;
            max_val = other_max;
            expert = other_expert;
          }
        }
      }

      sum_val += is_pad_row ? 0.0f : max_val;

      if (k <= THREADS_PER_ROW) {
        if (thread_group_idx == k_idx) {
          selected_weight = max_val;
          selected_expert = expert;
        }
      } else if (thread_group_idx == 0) {
        store_result(
            thread_row, k_idx, expert, max_val, row_is_active, is_pad_row);
      }

      // Finally, we clear the value in the thread with the current max if there
      // is another iteration to run.
#pragma unroll
      for (int ldg = 0; ldg < LDG_PER_THREAD; ++ldg) {
#pragma unroll
        for (int element = 0; element < ELTS_PER_LDG; ++element) {
          const int column = start_col + ldg * COLS_PER_GROUP_LDG + element;
          if (expert == column) {
            row_chunk_with_bias[ldg * ELTS_PER_LDG + element] = -10000.f;
          }
        }
      }
    }

    float scale = static_cast<float>(routed_scaling_factor);
    if (renormalize) {
      const float denom = sum_val > 0.0f ? sum_val : 1.0f;
      scale /= denom;
    }
    if (k <= THREADS_PER_ROW) {
      if (thread_group_idx < k) {
        store_result(
            thread_row,
            thread_group_idx,
            selected_expert,
            selected_weight * scale,
            row_is_active,
            is_pad_row);
      }
    } else if (
        thread_group_idx == 0 &&
        (renormalize || routed_scaling_factor != 1.0)) {
      for (int k_idx = 0; k_idx < k; ++k_idx) {
        const int idx = k * thread_row + k_idx;
        output[idx] *= scale;
      }
    }
  }

 private:
  template <int ELTS_PER_LDG, int COLS_PER_GROUP_LDG>
  bool compact_topk(
      const float (&values)[VPT],
      sycl::sub_group subgroup,
      int scratch_base,
      int start_col,
      int row,
      bool row_is_active,
      bool is_pad_row) const {
    float maximum = values[0];
#pragma unroll
    for (int position = 1; position < VPT; ++position) {
      maximum = MAX(maximum, values[position]);
    }
    maximum =
        sycl::reduce_over_group(subgroup, maximum, sycl::maximum<float>());

    float lower = 0.0f;
    float upper = maximum;
    float threshold = 0.0f;
    int local_count = 0;
    int candidate_count = 0;
    for (int iteration = 0; iteration < 8; ++iteration) {
      threshold = (lower + upper) * 0.5f;
      local_count = 0;
#pragma unroll
      for (int position = 0; position < VPT; ++position) {
        local_count += values[position] > threshold;
      }
      candidate_count =
          sycl::reduce_over_group(subgroup, local_count, sycl::plus<int>());
      if (candidate_count >= k && candidate_count <= WARP_SIZE_PARAM) {
        break;
      }
      if (candidate_count < k) {
        upper = threshold;
      } else {
        lower = threshold;
      }
    }
    if (candidate_count < k || candidate_count > WARP_SIZE_PARAM) {
      return false;
    }

    int offset = sycl::exclusive_scan_over_group(
        subgroup, local_count, sycl::plus<int>());
#pragma unroll
    for (int position = 0; position < VPT; ++position) {
      if (values[position] > threshold) {
        const int expert = start_col +
                           position / ELTS_PER_LDG * COLS_PER_GROUP_LDG +
                           position % ELTS_PER_LDG;
        candidate_scratch[scratch_base + offset++] =
            (static_cast<uint64_t>(sycl::bit_cast<uint32_t>(values[position]))
             << 32) |
            static_cast<uint32_t>(expert);
      }
    }
    sycl::group_barrier(subgroup);

    const int lane = subgroup.get_local_linear_id();
    float value = -INFINITY;
    int expert = 0x7fffffff;
    if (lane < candidate_count) {
      const uint64_t candidate = candidate_scratch[scratch_base + lane];
      value = sycl::bit_cast<float>(static_cast<uint32_t>(candidate >> 32));
      expert = static_cast<uint32_t>(candidate);
    }
    int rank = 0;
#pragma unroll
    for (int source = 0; source < WARP_SIZE_PARAM; ++source) {
      const float other_value =
          sycl::select_from_group(subgroup, value, source);
      const int other_expert =
          sycl::select_from_group(subgroup, expert, source);
      rank += other_value > value ||
              (other_value == value && other_expert < expert);
    }
    const bool selected = lane < candidate_count && rank < k;
    const float sum = sycl::reduce_over_group(
        subgroup, selected && !is_pad_row ? value : 0.0f, sycl::plus<float>());
    float scale = static_cast<float>(routed_scaling_factor);
    if (renormalize) {
      scale /= sum > 0.0f ? sum : 1.0f;
    }
    if (selected) {
      store_result(row, rank, expert, value * scale, row_is_active, is_pad_row);
    }
    return true;
  }

  template <int ELTS_PER_LDG, int COLS_PER_GROUP_LDG>
  static void local_argmax(
      const float (&values)[VPT], int start_col, float& maximum, int& expert) {
    constexpr int CHUNKS = 4;
    constexpr int CHUNK_SIZE = VPT / CHUNKS;
    float chunk_max[CHUNKS];
    int chunk_expert[CHUNKS];
#pragma unroll
    for (int chunk = 0; chunk < CHUNKS; ++chunk) {
      const int position = chunk * CHUNK_SIZE;
      chunk_max[chunk] = values[position];
      chunk_expert[chunk] = start_col +
                            position / ELTS_PER_LDG * COLS_PER_GROUP_LDG +
                            position % ELTS_PER_LDG;
    }
#pragma unroll
    for (int offset = 1; offset < CHUNK_SIZE; ++offset) {
#pragma unroll
      for (int chunk = 0; chunk < CHUNKS; ++chunk) {
        const int position = chunk * CHUNK_SIZE + offset;
        const float value = values[position];
        if (value > chunk_max[chunk]) {
          chunk_max[chunk] = value;
          chunk_expert[chunk] = start_col +
                                position / ELTS_PER_LDG * COLS_PER_GROUP_LDG +
                                position % ELTS_PER_LDG;
        }
      }
    }
#pragma unroll
    for (int stride = 1; stride < CHUNKS; stride *= 2) {
#pragma unroll
      for (int chunk = 0; chunk < CHUNKS; chunk += 2 * stride) {
        if (chunk_max[chunk + stride] > chunk_max[chunk]) {
          chunk_max[chunk] = chunk_max[chunk + stride];
          chunk_expert[chunk] = chunk_expert[chunk + stride];
        }
      }
    }
    maximum = chunk_max[0];
    expert = chunk_expert[0];
  }

  void store_result(
      int row,
      int rank,
      int expert,
      float weight,
      bool row_is_active,
      bool is_pad_row) const {
    const bool node_uses_expert = expert >= start_expert && expert < end_expert;
    const bool should_process_row = row_is_active && node_uses_expert;
    const int offset = k * row + rank;
    output[offset] = is_pad_row ? 0.0f : weight;
    indices[offset] =
        is_pad_row ? static_cast<IndType>(-1)
                   : (should_process_row ? expert - start_expert : NUM_EXPERTS);
    source_rows[offset] = rank * num_rows + row;
  }

  Scratch candidate_scratch;
  const InputdType* input;
  const bool* finished;
  float* output;
  const int num_rows;
  IndType* indices;
  int* source_rows;
  const int k;
  const int start_expert;
  const int end_expert;
  const bool renormalize;
  const float* bias;
  const double routed_scaling_factor;
  const bool* is_padding;
};

namespace detail {
// Constructs some constants needed to partition the work across threads at
// compile time.
template <
    int EXPERTS,
    int BYTES_PER_LDG,
    int WARP_SIZE_PARAM,
    typename InputdType>
struct TopkConstants {
  static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(InputdType);
  static_assert(
      EXPERTS / (ELTS_PER_LDG * WARP_SIZE_PARAM) == 0 ||
          EXPERTS % (ELTS_PER_LDG * WARP_SIZE_PARAM) == 0,
      "");
  static constexpr int VECs_PER_THREAD =
      MAX(1, EXPERTS / (ELTS_PER_LDG * WARP_SIZE_PARAM));
  static constexpr int VPT = VECs_PER_THREAD * ELTS_PER_LDG;
  static constexpr int THREADS_PER_ROW = EXPERTS / VPT;
  static const int ROWS_PER_WARP = WARP_SIZE_PARAM / THREADS_PER_ROW;
};
}  // namespace detail

template <
    int EXPERTS,
    int WARPS_PER_TB,
    int WARP_SIZE_PARAM,
    int MAX_BYTES_PER_LDG,
    typename InputdType,
    typename IndType,
    ScoringFunc ScoringFuncParam>
void topk_gating_launcher_helper(
    const InputdType* input,
    const bool* finished,
    float* output,
    IndType* indices,
    int* source_row,
    const int num_rows,
    const int k,
    const int start_expert,
    const int end_expert,
    bool renormalize,
    float* bias,
    double routed_scaling_factor,
    const bool* is_padding,
    sycl::queue& queue) {
  static constexpr int BYTES_PER_LDG =
      MIN(MAX_BYTES_PER_LDG, sizeof(InputdType) * EXPERTS);
  using Constants = detail::
      TopkConstants<EXPERTS, BYTES_PER_LDG, WARP_SIZE_PARAM, InputdType>;
  static constexpr int VPT = Constants::VPT;
  static constexpr int ROWS_PER_WARP = Constants::ROWS_PER_WARP;
  const int num_warps = (num_rows + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
  const int num_blocks = (num_warps + WARPS_PER_TB - 1) / WARPS_PER_TB;

  sycl::range<2> grid(1, num_blocks);
  sycl::range<2> block(WARPS_PER_TB, WARP_SIZE_PARAM);
  auto submit = [&]<bool HAS_BIAS, bool COMPACT>() {
    queue.submit([&](sycl::handler& cgh) {
      auto candidate_scratch = [&]() {
        if constexpr (COMPACT) {
          return sycl::local_accessor<uint64_t, 1>(
              sycl::range<1>(WARPS_PER_TB * WARP_SIZE_PARAM), cgh);
        } else {
          return EmptyTopkScratch{};
        }
      }();
      cgh.parallel_for(
          sycl::nd_range<2>(grid * block, block),
          TopKGating<
              VPT,
              EXPERTS,
              WARPS_PER_TB,
              BYTES_PER_LDG,
              WARP_SIZE_PARAM,
              InputdType,
              IndType,
              ScoringFuncParam,
              HAS_BIAS,
              COMPACT>(
              candidate_scratch,
              input,
              finished,
              output,
              num_rows,
              indices,
              source_row,
              k,
              start_expert,
              end_expert,
              renormalize,
              bias,
              routed_scaling_factor,
              is_padding));
    });
  };
  if (bias != nullptr) {
    submit.template operator()<true, false>();
  } else {
    if constexpr (
        EXPERTS == 512 && std::is_same_v<InputdType, float> &&
        ScoringFuncParam == ScoringFunc::SOFTMAX && ROWS_PER_WARP == 1) {
      if (num_rows >= 4096 && k == 10) {
        submit.template operator()<false, true>();
        return;
      }
    }
    submit.template operator()<false, false>();
  }
}

#define LAUNCH_TOPK(NUM_EXPERTS, WARPS_PER_TB, MAX_BYTES, SCORING_FUNC)        \
  static_assert(                                                               \
      WARP_SIZE == 32, "Unsupported warp size. Only 32 is supported for XPU"); \
  topk_gating_launcher_helper<                                                 \
      NUM_EXPERTS,                                                             \
      WARPS_PER_TB,                                                            \
      WARP_SIZE,                                                               \
      MAX_BYTES,                                                               \
      InputdType,                                                              \
      IndType,                                                                 \
      SCORING_FUNC>(                                                           \
      gating_output,                                                           \
      nullptr,                                                                 \
      topk_weights,                                                            \
      topk_indices,                                                            \
      token_expert_indices,                                                    \
      num_tokens,                                                              \
      topk,                                                                    \
      0,                                                                       \
      num_experts,                                                             \
      renormalize,                                                             \
      bias,                                                                    \
      routed_scaling_factor,                                                   \
      is_padding,                                                              \
      queue);

template <typename InputdType, typename IndType, ScoringFunc ScoringFuncParam>
void topk_gating_kernel_launcher(
    const InputdType* gating_output,
    float* topk_weights,
    IndType* topk_indices,
    int* token_expert_indices,
    float* scoring_workspace,
    const int num_tokens,
    const int num_experts,
    const int topk,
    const bool renormalize,
    float* bias,
    const double routed_scaling_factor,
    const bool* is_padding,
    sycl::queue& queue) {
  if constexpr (
      ScoringFuncParam == ScoringFunc::SOFTMAX && sizeof(InputdType) == 2 &&
      std::is_same_v<IndType, int>) {
    if (num_experts == 512 && bias == nullptr && num_tokens > 0 &&
        num_tokens <= 2048 && (topk == 3 || topk == 10)) {
      const bool narrow_subgroup = num_tokens > 512;
      constexpr int wg = 64;
      auto submit = [&]<int TOPK, int SG_SIZE>() {
        const size_t groups = (num_tokens + wg / SG_SIZE - 1) / (wg / SG_SIZE);
        queue.parallel_for(
            sycl::nd_range<1>{{groups * wg}, {wg}},
            packed_topk::PackedTopK<InputdType, TOPK, SG_SIZE>{
                gating_output,
                topk_weights,
                topk_indices,
                token_expert_indices,
                is_padding,
                {renormalize},
                routed_scaling_factor,
                num_tokens});
      };
      if (topk == 3) {
        if (narrow_subgroup) {
          submit.template operator()<3, 16>();
        } else {
          submit.template operator()<3, 32>();
        }
      } else if (narrow_subgroup) {
        submit.template operator()<10, 16>();
      } else {
        submit.template operator()<10, 32>();
      }
      return;
    }
  }
  if constexpr (std::is_same_v<IndType, int>) {
    constexpr auto score = ScoringFuncParam == ScoringFunc::SOFTMAX
                               ? topk_net::Score::SOFTMAX
                               : topk_net::Score::SIGMOID;
    const topk_net::Args net_args{
        bias,
        topk_weights,
        topk_indices,
        token_expert_indices,
        is_padding,
        num_tokens,
        renormalize,
        static_cast<float>(routed_scaling_factor)};
    if (topk_net::try_launch<score>(
            queue, gating_output, net_args, num_experts, topk)) {
      return;
    }
  }
  static constexpr int WARPS_PER_TB = 4;
  static constexpr int BYTES_PER_LDG_POWER_OF_2 = 16;
  static constexpr int BYTES_PER_LDG_MULTIPLE_64 = 2 * sizeof(InputdType);
  static constexpr int BYTES_PER_LDG_512 = std::is_same_v<InputdType, float>
                                               ? 4 * sizeof(InputdType)
                                               : sizeof(InputdType);

  switch (num_experts) {
    case 1:
      LAUNCH_TOPK(1, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2, ScoringFuncParam);
      break;
    case 2:
      LAUNCH_TOPK(2, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2, ScoringFuncParam);
      break;
    case 4:
      LAUNCH_TOPK(4, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2, ScoringFuncParam);
      break;
    case 8:
      LAUNCH_TOPK(8, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2, ScoringFuncParam);
      break;
    case 16:
      LAUNCH_TOPK(16, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2, ScoringFuncParam);
      break;
    case 32:
      LAUNCH_TOPK(32, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2, ScoringFuncParam);
      break;
    case 64:
      LAUNCH_TOPK(64, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2, ScoringFuncParam);
      break;
    case 128:
      LAUNCH_TOPK(
          128, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2, ScoringFuncParam);
      break;
    case 256:
      LAUNCH_TOPK(
          256, WARPS_PER_TB, BYTES_PER_LDG_POWER_OF_2, ScoringFuncParam);
      break;
    case 512:
      LAUNCH_TOPK(512, WARPS_PER_TB, BYTES_PER_LDG_512, ScoringFuncParam);
      break;
    case 192:
      LAUNCH_TOPK(
          192, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64, ScoringFuncParam);
      break;
    case 320:
      LAUNCH_TOPK(
          320, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64, ScoringFuncParam);
      break;
    case 384:
      LAUNCH_TOPK(
          384, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64, ScoringFuncParam);
      break;
    case 448:
      LAUNCH_TOPK(
          448, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64, ScoringFuncParam);
      break;
    case 576:
      LAUNCH_TOPK(
          576, WARPS_PER_TB, BYTES_PER_LDG_MULTIPLE_64, ScoringFuncParam);
      break;
    default: {
      TORCH_CHECK(
          scoring_workspace != nullptr,
          "scoring_workspace must be provided for num_experts that are "
          "not a power of 2 or multiple of 64.");
      static constexpr int TPB = 256;
      sycl::range<1> grid1(num_tokens);
      sycl::range<1> block1(TPB);
      if constexpr (ScoringFuncParam == ScoringFunc::SOFTMAX) {
        queue.submit([&](sycl::handler& cgh) {
          sycl::local_accessor<float, 1> slm(sycl::range<1>(2), cgh);
          cgh.parallel_for(
              sycl::nd_range<1>(grid1 * block1, block1),
              MoeSoftmax<TPB, InputdType>(
                  slm, gating_output, nullptr, scoring_workspace, num_experts));
        });
      } else {
        vllm::xpu::sycl_kernel_submit(
            queue,
            sycl::nd_range<1>(grid1 * block1, block1),
            MoeSigmoid<TPB, InputdType>(
                gating_output, nullptr, scoring_workspace, num_experts));
      }

      sycl::range<1> grid2(num_tokens);
      sycl::range<1> block2(TPB);
      vllm::xpu::sycl_kernel_submit(
          queue,
          sycl::nd_range<1>(grid2 * block2, block2),
          MoeTopK<TPB, IndType>(
              scoring_workspace,
              nullptr,
              topk_weights,
              topk_indices,
              token_expert_indices,
              num_experts,
              topk,
              0,
              num_experts,
              renormalize,
              bias,
              routed_scaling_factor,
              is_padding));
    }
  }
}

#undef LAUNCH_TOPK

}  // namespace moe
}  // namespace vllm

#define LAUNCH_TOPK(INPUTDTYPE, INDTYPE, SCORING_FUNC)                       \
  vllm::moe::topk_gating_kernel_launcher<INPUTDTYPE, INDTYPE, SCORING_FUNC>( \
      reinterpret_cast<INPUTDTYPE*>(gating_output.mutable_data_ptr()),       \
      topk_weights.data_ptr<float>(),                                        \
      topk_indices.data_ptr<INDTYPE>(),                                      \
      token_expert_indices.data_ptr<int>(),                                  \
      scoring_workspace.data_ptr<float>(),                                   \
      num_tokens,                                                            \
      num_experts,                                                           \
      topk,                                                                  \
      renormalize,                                                           \
      bias.has_value() ? bias->data_ptr<float>() : nullptr,                  \
      routed_scaling_factor,                                                 \
      is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr,       \
      queue);

static void check_is_padding(
    const std::optional<torch::Tensor>& is_padding, int64_t num_tokens) {
  if (!is_padding.has_value()) {
    return;
  }
  const torch::Tensor& is_padding_tensor = is_padding.value();
  TORCH_CHECK(
      is_padding_tensor.scalar_type() == at::ScalarType::Bool,
      "is_padding tensor must be bool");
  TORCH_CHECK(is_padding_tensor.dim() == 1, "is_padding tensor must be 1D");
  TORCH_CHECK(
      is_padding_tensor.size(0) == num_tokens,
      "is_padding size mismatch, expected: ",
      num_tokens);
  TORCH_CHECK(
      is_padding_tensor.is_contiguous(),
      "is_padding tensor must be contiguous");
}

void topk_softmax(
    torch::Tensor& topk_weights,          // [num_tokens, topk]
    torch::Tensor& topk_indices,          // [num_tokens, topk]
    torch::Tensor& token_expert_indices,  // [num_tokens, topk]
    torch::Tensor& gating_output,         // [num_tokens, num_experts]
    const bool renormalize,
    std::optional<torch::Tensor> bias,
    std::optional<torch::Tensor> is_padding) {
  constexpr double routed_scaling_factor = 1.0;
  const int num_experts = gating_output.size(-1);
  const auto num_tokens = gating_output.numel() / num_experts;
  const int topk = topk_weights.size(-1);
  check_is_padding(is_padding, num_tokens);

  const bool is_pow_2 =
      (num_experts != 0) && ((num_experts & (num_experts - 1)) == 0);
  const bool needs_workspace = !is_pow_2 || num_experts > 256;
  const int64_t workspace_size = needs_workspace ? num_tokens * num_experts : 0;

  const at::DeviceGuard device_guard(gating_output.device());
  auto& queue = vllm::xpu::vllmGetQueue();
  torch::Tensor scoring_workspace = torch::empty(
      {workspace_size}, gating_output.options().dtype(torch::kFloat));

  if (topk_indices.scalar_type() == at::ScalarType::Int) {
    if (gating_output.scalar_type() == at::ScalarType::Float)
      LAUNCH_TOPK(float, int, vllm::moe::ScoringFunc::SOFTMAX)
    else if (gating_output.scalar_type() == at::ScalarType::Half)
      LAUNCH_TOPK(sycl::half, int, vllm::moe::ScoringFunc::SOFTMAX)
    else
      LAUNCH_TOPK(
          sycl::ext::oneapi::bfloat16, int, vllm::moe::ScoringFunc::SOFTMAX)
  } else if (topk_indices.scalar_type() == at::ScalarType::UInt32) {
    if (gating_output.scalar_type() == at::ScalarType::Float)
      LAUNCH_TOPK(float, uint32_t, vllm::moe::ScoringFunc::SOFTMAX)
    else if (gating_output.scalar_type() == at::ScalarType::Half)
      LAUNCH_TOPK(sycl::half, uint32_t, vllm::moe::ScoringFunc::SOFTMAX)
    else
      LAUNCH_TOPK(
          sycl::ext::oneapi::bfloat16,
          uint32_t,
          vllm::moe::ScoringFunc::SOFTMAX)
  } else {
    TORCH_CHECK(topk_indices.scalar_type() == at::ScalarType::Long);
    if (gating_output.scalar_type() == at::ScalarType::Float)
      LAUNCH_TOPK(float, int64_t, vllm::moe::ScoringFunc::SOFTMAX)
    else if (gating_output.scalar_type() == at::ScalarType::Half)
      LAUNCH_TOPK(sycl::half, int64_t, vllm::moe::ScoringFunc::SOFTMAX)
    else
      LAUNCH_TOPK(
          sycl::ext::oneapi::bfloat16, int64_t, vllm::moe::ScoringFunc::SOFTMAX)
  }
}

void topk_sigmoid(
    torch::Tensor& topk_weights,          // [num_tokens, topk]
    torch::Tensor& topk_indices,          // [num_tokens, topk]
    torch::Tensor& token_expert_indices,  // [num_tokens, topk]
    torch::Tensor& gating_output,         // [num_tokens, num_experts]
    const bool renormalize,
    std::optional<torch::Tensor> bias,
    const double routed_scaling_factor,
    std::optional<torch::Tensor> is_padding) {
  const int num_experts = gating_output.size(-1);
  const auto num_tokens = gating_output.numel() / num_experts;
  const int topk = topk_weights.size(-1);
  check_is_padding(is_padding, num_tokens);

  const bool is_pow_2 =
      (num_experts != 0) && ((num_experts & (num_experts - 1)) == 0);
  const bool needs_workspace = !is_pow_2 || num_experts > 256;
  const int64_t workspace_size = needs_workspace ? num_tokens * num_experts : 0;

  const at::DeviceGuard device_guard(gating_output.device());
  auto& queue = vllm::xpu::vllmGetQueue();
  torch::Tensor scoring_workspace = torch::empty(
      {workspace_size}, gating_output.options().dtype(torch::kFloat));

  if (topk_indices.scalar_type() == at::ScalarType::Int) {
    if (gating_output.scalar_type() == at::ScalarType::Float)
      LAUNCH_TOPK(float, int, vllm::moe::ScoringFunc::SIGMOID)
    else if (gating_output.scalar_type() == at::ScalarType::Half)
      LAUNCH_TOPK(sycl::half, int, vllm::moe::ScoringFunc::SIGMOID)
    else
      LAUNCH_TOPK(
          sycl::ext::oneapi::bfloat16, int, vllm::moe::ScoringFunc::SIGMOID)
  } else if (topk_indices.scalar_type() == at::ScalarType::UInt32) {
    if (gating_output.scalar_type() == at::ScalarType::Float)
      LAUNCH_TOPK(float, uint32_t, vllm::moe::ScoringFunc::SIGMOID)
    else if (gating_output.scalar_type() == at::ScalarType::Half)
      LAUNCH_TOPK(sycl::half, uint32_t, vllm::moe::ScoringFunc::SIGMOID)
    else
      LAUNCH_TOPK(
          sycl::ext::oneapi::bfloat16,
          uint32_t,
          vllm::moe::ScoringFunc::SIGMOID)
  } else {
    TORCH_CHECK(topk_indices.scalar_type() == at::ScalarType::Long);
    if (gating_output.scalar_type() == at::ScalarType::Float)
      LAUNCH_TOPK(float, int64_t, vllm::moe::ScoringFunc::SIGMOID)
    else if (gating_output.scalar_type() == at::ScalarType::Half)
      LAUNCH_TOPK(sycl::half, int64_t, vllm::moe::ScoringFunc::SIGMOID)
    else
      LAUNCH_TOPK(
          sycl::ext::oneapi::bfloat16, int64_t, vllm::moe::ScoringFunc::SIGMOID)
  }

#undef LAUNCH_TOPK
}
