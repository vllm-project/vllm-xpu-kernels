#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>

#include <cstdint>

#include "kda_common.hpp"

// Token-serial KDA recurrence. It backs `kda_recurrent` (decode and spec
// decode on vLLM's state pool) and every `kda_prefill` the Xe2 FlashKDA
// pipeline does not take.
//
// Per token: decay the state per key channel, read it with `k`, write back the
// rank-1 delta scaled by `beta`, then read the result out with `q` (see
// kda_gate.hpp for the gate). One work-group of 8 sub-groups covers 32 value
// rows of one (sequence, head); each lane owns `KBucket` consecutive key
// channels and every sub-group 4 consecutive value rows, so the state stays in
// registers and all reductions are intra-sub-group. `head_dim` is a
// compile-time constant (`KBucket * sub_group_size`).

namespace kda {

// Where the state lives and how it is addressed.
//   pool    `kda_recurrent` with 1D indices: `state_indices[n]` is read and
//           the state after the sequence is written back to it.
//   spec    `kda_recurrent` with 2D indices: the state is read from
//           `state_indices[n, num_accepted_tokens[n] - 1]` (column 0 without
//           `num_accepted_tokens`) and the state after token `i` is written
//           to `state_indices[n, i]`.
//   prefill `kda_prefill`: row `n` of a dense fp32 working buffer.
// Pool and spec skip slots <= 0, zeroing the first token's output, like the
// Triton `fused_recurrent_kda`.
//
// Metadata is validated on the device rather than trusted: sequence bounds are
// clamped to `[0, num_tokens]` and made non-decreasing (so sequences never
// share tokens), and a slot past the pool or a spec column past
// `state_indices_cols` is treated like a padding slot (reads) or skipped
// (writes), so malformed metadata cannot touch memory outside the tensors.
static constexpr int state_mode_pool = 0;
static constexpr int state_mode_spec = 1;
static constexpr int state_mode_prefill = 2;

template <typename T>
struct RecurrentArgs {
  // Activations are `[1, tokens, heads, dim]` with dense heads; only the token
  // strides (in elements) are free, so q/k/v may be views of a packed buffer.
  T* out;
  int64_t out_stride;
  const T* q;
  int64_t q_stride;
  const T* k;
  int64_t k_stride;
  const T* v;
  int64_t v_stride;
  const T* raw_gate;
  int64_t gate_stride;
  RawBeta raw_beta;
  const float* a_log;    // [heads]
  const float* dt_bias;  // [heads * dim] or null
  float lower_bound;
  float scale;
  bool use_qk_l2norm;
  // True when every activation pointer and token stride allows vector
  // messages; uniform across the launch.
  bool vectorized_io;
  const int* cu_seqlens;
  int num_seqs;
  int num_heads;
  int num_tokens;
  // pool / spec
  const int* state_indices;
  int64_t state_indices_stride;
  int state_indices_cols;  // columns of 2D indices, 1 for 1D
  int64_t num_state_slots;
  const int* num_accepted_tokens;
  // prefill
  bool has_initial_state;
  PrefillCheckpoints checkpoints;
};

// `N` is always a power of two in {1, 2, 4, 8}, so the vector path maps onto a
// single wide message. Page-strided caches and packed activations do not
// always satisfy its alignment, hence the uniform `vectorized` switch.
template <typename ElementT, int N>
inline void
load_to_float(const ElementT* ptr, float (&dst)[N], bool vectorized) {
  if (N > 1 && vectorized) {
    const sycl::vec<ElementT, N> in =
        *reinterpret_cast<const sycl::vec<ElementT, N>*>(ptr);
#pragma unroll
    for (int i = 0; i < N; ++i) {
      dst[i] = static_cast<float>(in[i]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      dst[i] = static_cast<float>(ptr[i]);
    }
  }
}

template <typename ElementT, int N>
inline void
store_from_float(ElementT* ptr, const float (&src)[N], bool vectorized) {
  if (N > 1 && vectorized) {
    sycl::vec<ElementT, N> out;
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out[i] = static_cast<ElementT>(src[i]);
    }
    *reinterpret_cast<sycl::vec<ElementT, N>*>(ptr) = out;
  } else {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      ptr[i] = static_cast<ElementT>(src[i]);
    }
  }
}

template <typename T, typename StateT, int KBucket, int Mode>
struct recurrent_kda_kernel {
  static constexpr int head_dim = KBucket * sub_group_size;
  static constexpr int value_buckets = head_dim / values_per_work_group > 0
                                           ? head_dim / values_per_work_group
                                           : 1;

  recurrent_kda_kernel(
      const RecurrentArgs<T>& args,
      StateT* state,
      int64_t state_stride,
      bool state_vectorized)
      : args(args),
        state(state),
        state_stride(state_stride),
        state_vectorized(state_vectorized) {}

  // At head_dim 256 a lane holds 8 key channels of 4 fp32 state rows plus
  // their operands, which spills in the default register file, so that
  // instantiation takes the large one through kernel properties, which then
  // also carry its sub-group size (an attribute next to properties draws a
  // warning). The other head_dims keep the attribute and the compiler's
  // register file choice.
  auto get(sycl::ext::oneapi::experimental::properties_tag) const
    requires(KBucket == 8)
  {
    namespace syclex = sycl::ext::oneapi::experimental;
    return syclex::properties{
        syclex::sub_group_size<sub_group_size>,
        sycl::ext::intel::experimental::maximum_registers<256>};
  }

  static sycl::nd_range<3> get_nd_range(int num_seqs, int num_heads) {
    return sycl::nd_range<3>(
        sycl::range<3>(num_seqs, num_heads, value_buckets * work_group_size),
        sycl::range<3>(1, 1, work_group_size));
  }

  [[sycl::reqd_sub_group_size(sub_group_size)]] void
  operator()(sycl::nd_item<3> item) const
    requires(KBucket != 8)
  {
    run(item);
  }

  void operator()(sycl::nd_item<3> item) const
    requires(KBucket == 8)
  {
    run(item);
  }

  void run(sycl::nd_item<3> item) const {
    const int seq = item.get_group(0);
    const int head = item.get_group(1);
    const int value_bucket = item.get_group(2);
    const auto sub_group = item.get_sub_group();
    const int lane = sub_group.get_local_id();
    const int value_start = value_bucket * values_per_work_group +
                            sub_group.get_group_id() * values_per_sub_group;
    const bool io_vec = args.vectorized_io;

    // The slot and the end bound do not depend on the scan below, so their
    // loads are issued first and overlap it.
    int64_t state_row = seq;
    if constexpr (Mode != state_mode_prefill) {
      int column = 0;
      if (Mode == state_mode_spec && args.num_accepted_tokens != nullptr) {
        // A negative count marks padding, like a column past the row (the
        // slot then reads as 0). vLLM never passes 0, which Triton would
        // read from the column before the row; it resumes from column 0.
        const int accepted = args.num_accepted_tokens[seq];
        column =
            accepted < 0 ? args.state_indices_cols : sycl::max(accepted, 1) - 1;
      }
      state_row =
          column < args.state_indices_cols
              ? args.state_indices[seq * args.state_indices_stride + column]
              : 0;
    }

    const int end_bound = args.cu_seqlens[seq + 1];
    int seq_start;
    if constexpr (Mode == state_mode_prefill) {
      // `kda_prefill` passes bounds that are already sanitized.
      seq_start = sycl::clamp(args.cu_seqlens[seq], 0, args.num_tokens);
    } else {
      // The bounds `sanitize_cu_seqlens` would produce: the running maximum
      // of the clamped boundaries. Every sub-group scans them redundantly, so
      // decode needs neither an extra launch nor a work-group barrier. Each
      // lane loads `scan_unroll` boundaries per round, so up to 128 sequences
      // take a single round.
      constexpr int scan_unroll = 4;
      constexpr int scan_round = scan_unroll * sub_group_size;
      int prefix = 0;
      auto scan = [&](int base) {
#pragma unroll
        for (int u = 0; u < scan_unroll; ++u) {
          const int i = base + u * sub_group_size;
          if (i <= seq) {
            prefix = sycl::max(
                prefix, sycl::clamp(args.cu_seqlens[i], 0, args.num_tokens));
          }
        }
      };
      scan(lane);
      for (int base = lane + scan_round; base <= seq; base += scan_round) {
        scan(base);
      }
      seq_start =
          sycl::reduce_over_group(sub_group, prefix, sycl::maximum<int>());
    }
    const int seq_end = sycl::clamp(end_bound, seq_start, args.num_tokens);
    if (seq_end <= seq_start) {
      return;
    }

    bool load_state = args.has_initial_state;
    if constexpr (Mode != state_mode_prefill) {
      if (state_row <= 0 || state_row >= args.num_state_slots) {
        if (lane == 0) {
          const float zeros[values_per_sub_group] = {};
          store_from_float<T, values_per_sub_group>(
              args.out + seq_start * args.out_stride +
                  static_cast<int64_t>(head) * head_dim + value_start,
              zeros,
              io_vec);
        }
        return;
      }
      load_state = true;
    }

    // Lane-local slice of the [head][value][key] state block.
    const int64_t state_lane_offset =
        static_cast<int64_t>(head) * head_dim * head_dim +
        static_cast<int64_t>(value_start) * head_dim + lane * KBucket;
    auto state_ptr = [&](int64_t row) {
      return state + row * state_stride + state_lane_offset;
    };
    auto store_state = [&](int64_t row,
                           const float (&src)[values_per_sub_group][KBucket]) {
#pragma unroll
      for (int value = 0; value < values_per_sub_group; ++value) {
        store_from_float<StateT, KBucket>(
            state_ptr(row) + value * head_dim, src[value], state_vectorized);
      }
    };

    float s[values_per_sub_group][KBucket];
#pragma unroll
    for (int value = 0; value < values_per_sub_group; ++value) {
      if (load_state) {
        load_to_float<StateT, KBucket>(
            state_ptr(state_row) + value * head_dim,
            s[value],
            state_vectorized);
      } else {
#pragma unroll
        for (int key = 0; key < KBucket; ++key) {
          s[value][key] = 0.0f;
        }
      }
    }

    const float head_a = -sycl::native::exp(args.a_log[head]);
    float bias[KBucket];
#pragma unroll
    for (int key = 0; key < KBucket; ++key) {
      bias[key] = args.dt_bias == nullptr
                      ? 0.0f
                      : args.dt_bias
                            [static_cast<int64_t>(head) * head_dim +
                             lane * KBucket + key];
    }
    const int checkpoint_tokens =
        Mode == state_mode_prefill
            ? args.checkpoints.resolve(seq, seq_end - seq_start)
            : 0;

    for (int token = seq_start; token < seq_end; ++token) {
      const int64_t head_offset = static_cast<int64_t>(head) * head_dim;
      const int64_t key_offset = head_offset + lane * KBucket;

      float q[KBucket];
      float k[KBucket];
      float decay[KBucket];
      load_to_float<T, KBucket>(
          args.q + token * args.q_stride + key_offset, q, io_vec);
      load_to_float<T, KBucket>(
          args.k + token * args.k_stride + key_offset, k, io_vec);
      load_to_float<T, KBucket>(
          args.raw_gate + token * args.gate_stride + key_offset, decay, io_vec);

      float q_sum = 0.0f;
      float k_sum = 0.0f;
#pragma unroll
      for (int key = 0; key < KBucket; ++key) {
        q_sum += q[key] * q[key];
        k_sum += k[key] * k[key];
        decay[key] = sycl::native::exp(
            kda_gate::native_log_gate(
                decay[key] + bias[key], head_a, args.lower_bound));
      }
      float q_mul = args.scale;
      float k_mul = 1.0f;
      if (args.use_qk_l2norm) {
        q_sum = sycl::reduce_over_group(sub_group, q_sum, sycl::plus<>());
        k_sum = sycl::reduce_over_group(sub_group, k_sum, sycl::plus<>());
        q_mul *= sycl::native::rsqrt(q_sum + l2norm_eps);
        k_mul = sycl::native::rsqrt(k_sum + l2norm_eps);
      }
#pragma unroll
      for (int key = 0; key < KBucket; ++key) {
        q[key] *= q_mul;
        k[key] *= k_mul;
      }

      float kv_memory[values_per_sub_group] = {};
#pragma unroll
      for (int value = 0; value < values_per_sub_group; ++value) {
#pragma unroll
        for (int key = 0; key < KBucket; ++key) {
          s[value][key] *= decay[key];
          kv_memory[value] += s[value][key] * k[key];
        }
      }
      // Reductions are issued after all FMAs so the independent cross-lane
      // shuffles pipeline instead of stalling the value loop one at a time.
#pragma unroll
      for (int value = 0; value < values_per_sub_group; ++value) {
        kv_memory[value] = sycl::reduce_over_group(
            sub_group, kv_memory[value], sycl::plus<>());
      }

      const float beta =
          kda_gate::native_beta_from_logit(args.raw_beta.load(token, head));
      float v[values_per_sub_group];
      load_to_float<T, values_per_sub_group>(
          args.v + token * args.v_stride + head_offset + value_start,
          v,
          io_vec);

      float result[values_per_sub_group] = {};
#pragma unroll
      for (int value = 0; value < values_per_sub_group; ++value) {
        const float delta = (v[value] - kv_memory[value]) * beta;
#pragma unroll
        for (int key = 0; key < KBucket; ++key) {
          s[value][key] += delta * k[key];
          result[value] += s[value][key] * q[key];
        }
      }
#pragma unroll
      for (int value = 0; value < values_per_sub_group; ++value) {
        result[value] =
            sycl::reduce_over_group(sub_group, result[value], sycl::plus<>());
      }
      if (lane == 0) {
        store_from_float<T, values_per_sub_group>(
            args.out + token * args.out_stride + head_offset + value_start,
            result,
            io_vec);
      }

      if constexpr (Mode == state_mode_spec) {
        const int column = token - seq_start;
        const int slot =
            column < args.state_indices_cols
                ? args.state_indices[seq * args.state_indices_stride + column]
                : 0;
        if (slot > 0 && slot < args.num_state_slots) {
          store_state(slot, s);
        }
      }
      if constexpr (Mode == state_mode_prefill) {
        if (token - seq_start + 1 == checkpoint_tokens) {
#pragma unroll
          for (int value = 0; value < values_per_sub_group; ++value) {
#pragma unroll
            for (int key = 0; key < KBucket; ++key) {
              args.checkpoints.state.store(
                  seq,
                  state_lane_offset + value * head_dim + key,
                  s[value][key]);
            }
          }
        }
      }
    }

    if constexpr (Mode != state_mode_spec) {
      store_state(state_row, s);
    }
  }

 private:
  RecurrentArgs<T> args;
  StateT* state;
  int64_t state_stride;
  bool state_vectorized;
};

template <typename T, typename StateT, int KBucket, int Mode>
void launch_recurrent_kda(
    sycl::queue& queue,
    const RecurrentArgs<T>& args,
    StateT* state,
    int64_t state_stride,
    bool state_vectorized) {
  using Kernel = recurrent_kda_kernel<T, StateT, KBucket, Mode>;
  const auto range = Kernel::get_nd_range(args.num_seqs, args.num_heads);
  queue.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        range, Kernel(args, state, state_stride, state_vectorized));
  });
}

}  // namespace kda
