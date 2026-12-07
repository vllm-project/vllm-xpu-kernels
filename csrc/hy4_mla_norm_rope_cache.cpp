#include <sycl/sycl.hpp>

#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include "dispatch_utils.h"
#include "quantization/fp8/fp8_quant_asm.h"
#include "quantization/fp8/quant_utils.h"
#include "quantization/utils.h"
#include "sycl_launch.h"
#include "utils.h"
#include "xpu/sycl/rotary_embedding.hpp"

constexpr float kFp8E4M3ScaleDivisor = 448.f;
constexpr int kDsMlaNopeDim = 512;
constexpr int kDsMlaPeDim = 64;
constexpr int kDsMlaTile = 128;
constexpr int kDsMlaNumTiles = kDsMlaNopeDim / kDsMlaTile;
constexpr int kDsMlaScalesOffset = kDsMlaNopeDim;
constexpr int kDsMlaRopeOffset = kDsMlaScalesOffset + kDsMlaNumTiles * 4;
constexpr int kDsMlaEntryBytes = kDsMlaRopeOffset + kDsMlaPeDim * 2;
constexpr int kMlaQueryVectorPairs = 8;
constexpr int kMlaQueryHeadsPerGroup = 16;
constexpr int64_t kMlaQueryVectorMinHeads = 4096;

namespace vllm {

inline uint8_t float_to_e4m3(float value) {
#ifdef VLLM_FP8_QUANT_ASM_ENABLED
  const uint32_t bits = sycl::bit_cast<uint32_t>(value);
  const uint32_t odd =
      (bits & 0xFFFFE000u) | ((bits & 0x00001FFFu) != 0u ? 0x00002000u : 0u);
  const sycl::half narrowed =
      static_cast<sycl::half>(sycl::bit_cast<float>(odd));
  return vllm::fp8::fcvt_half_e4m3(narrowed);
#else
  return sycl::bit_cast<uint8_t>(static_cast<at::Float8_e4m3fn>(value));
#endif
}

template <
    typename scalar_t,
    bool PACKED_FP8,
    bool VECTOR_QUERY,
    int HEADS,
    bool BATCHED_QUERY = false>
class mla_norm_rope_cache_kernel {
 public:
  static constexpr int kThreads = 64;
  static constexpr int kValuesPerThread = kDsMlaNopeDim / kThreads;
  static constexpr int kTileThreads = kDsMlaTile / kValuesPerThread;
  // RoPE products accumulate in fp32 for bf16, as in rotary_embedding.hpp.
  using acc_t = rotary_acc_t<scalar_t>;

  const scalar_t* kv_c;
  const scalar_t* weight;
  scalar_t* norm_out;
  scalar_t* query;
  scalar_t* key;
  const scalar_t* cos_sin;
  const int64_t* positions;
  const int64_t* slots;
  uint8_t* cache;
  int64_t num_tokens, num_slots, num_heads;
  int64_t kv_stride, query_stride, head_stride, key_stride;
  int64_t cache_block_bytes, cache_entry_bytes, block_size;
  float epsilon;

  void operator()
      [[sycl::reqd_sub_group_size(32)]] (sycl::nd_item<1> item) const {
    const int64_t group = item.get_group(0);
    const int lane = item.get_local_id(0);
    if (group >= num_tokens) {
      const int64_t heads = HEADS > 0 ? HEADS : num_heads;
      const int64_t query_group = group - num_tokens;
      if constexpr (BATCHED_QUERY) {
        static_assert(VECTOR_QUERY && (HEADS == 32 || HEADS == 64));
        constexpr int lanes_per_head = kDsMlaPeDim / (2 * kMlaQueryVectorPairs);
        const int64_t token = query_group;
        const int rot_offset = (lane % lanes_per_head) * kMlaQueryVectorPairs;
        const scalar_t* table = cos_sin + positions[token] * kDsMlaPeDim;
        using table_vec_t = sycl::vec<scalar_t, kMlaQueryVectorPairs>;
        using query_vec_t = sycl::vec<scalar_t, 2 * kMlaQueryVectorPairs>;
        const table_vec_t cosine =
            *reinterpret_cast<const table_vec_t*>(table + rot_offset);
        const table_vec_t sine = *reinterpret_cast<const table_vec_t*>(
            table + kDsMlaPeDim / 2 + rot_offset);
#pragma unroll 1
        for (int batch = 0; batch < HEADS / kMlaQueryHeadsPerGroup; ++batch) {
          const int head =
              lane / lanes_per_head + batch * kMlaQueryHeadsPerGroup;
          scalar_t* row = query + token * query_stride + head * head_stride +
                          2 * rot_offset;
          query_vec_t values = *reinterpret_cast<const query_vec_t*>(row);
#pragma unroll
          for (int pair = 0; pair < kMlaQueryVectorPairs; ++pair) {
            const acc_t even = static_cast<acc_t>(values[2 * pair]);
            const acc_t odd = static_cast<acc_t>(values[2 * pair + 1]);
            const acc_t c = static_cast<acc_t>(cosine[pair]);
            const acc_t s = static_cast<acc_t>(sine[pair]);
            values[2 * pair] = static_cast<scalar_t>(even * c - odd * s);
            values[2 * pair + 1] = static_cast<scalar_t>(odd * c + even * s);
          }
          *reinterpret_cast<query_vec_t*>(row) = values;
        }
      } else if constexpr (VECTOR_QUERY) {
        constexpr int lanes_per_head = kDsMlaPeDim / (2 * kMlaQueryVectorPairs);
        const int64_t query_head =
            query_group * kMlaQueryHeadsPerGroup + lane / lanes_per_head;
        if (query_head >= num_tokens * heads) return;
        const int64_t token = query_head / heads;
        const int64_t head = query_head % heads;
        scalar_t* row = query + token * query_stride + head * head_stride;
        const scalar_t* table = cos_sin + positions[token] * kDsMlaPeDim;
        const int rot_offset = (lane % lanes_per_head) * kMlaQueryVectorPairs;
        apply_token_rotary_embedding_gptj_vec<scalar_t, kMlaQueryVectorPairs>(
            row, row, table, table + kDsMlaPeDim / 2, rot_offset);
      } else {
        const int64_t token = query_group / heads;
        const int64_t head = query_group % heads;
        if (lane < kDsMlaPeDim / 2) {
          scalar_t* row = query + token * query_stride + head * head_stride;
          const scalar_t* table = cos_sin + positions[token] * kDsMlaPeDim;
          const acc_t even = static_cast<acc_t>(row[2 * lane]);
          const acc_t odd = static_cast<acc_t>(row[2 * lane + 1]);
          const acc_t cosine = static_cast<acc_t>(table[lane]);
          const acc_t sine = static_cast<acc_t>(table[lane + kDsMlaPeDim / 2]);
          row[2 * lane] = static_cast<scalar_t>(even * cosine - odd * sine);
          row[2 * lane + 1] = static_cast<scalar_t>(odd * cosine + even * sine);
        }
      }
      return;
    }

    const int64_t token = group;
    using activation_vec_t = vec_n_t<scalar_t, kValuesPerThread>;
    const scalar_t* input = kv_c + token * kv_stride + lane * kValuesPerThread;
    activation_vec_t values;
    if (reinterpret_cast<uintptr_t>(input) % alignof(activation_vec_t) == 0) {
      values = *reinterpret_cast<const activation_vec_t*>(input);
    } else {
#pragma unroll
      for (int element = 0; element < kValuesPerThread; ++element) {
        values.val[element] = input[element];
      }
    }
    float sum = 0.f;
#pragma unroll
    for (int element = 0; element < kValuesPerThread; ++element) {
      const float value = static_cast<float>(values.val[element]);
      sum += value * value;
    }
    sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
    const float inverse_rms = sycl::rsqrt(sum / kDsMlaNopeDim + epsilon);
    const scalar_t* weight_input = weight + lane * kValuesPerThread;
    activation_vec_t weights;
    if (reinterpret_cast<uintptr_t>(weight_input) % alignof(activation_vec_t) ==
        0) {
      weights = *reinterpret_cast<const activation_vec_t*>(weight_input);
    } else {
#pragma unroll
      for (int element = 0; element < kValuesPerThread; ++element) {
        weights.val[element] = weight_input[element];
      }
    }
    float amax = 0.f;
#pragma unroll
    for (int element = 0; element < kValuesPerThread; ++element) {
      values.val[element] = static_cast<scalar_t>(
          static_cast<float>(values.val[element]) * inverse_rms *
          static_cast<float>(weights.val[element]));
      amax =
          sycl::fmax(amax, sycl::fabs(static_cast<float>(values.val[element])));
    }
    scalar_t* output =
        norm_out + token * kDsMlaNopeDim + lane * kValuesPerThread;
    if (reinterpret_cast<uintptr_t>(output) % alignof(activation_vec_t) == 0) {
      *reinterpret_cast<activation_vec_t*>(output) = values;
    } else {
#pragma unroll
      for (int element = 0; element < kValuesPerThread; ++element) {
        output[element] = values.val[element];
      }
    }

    const int64_t slot = token < num_slots ? slots[token] : -1;
    uint8_t* entry = nullptr;
    if (slot >= 0) {
      entry = cache + (slot / block_size) * cache_block_bytes +
              (slot % block_size) * cache_entry_bytes;
    }
    if constexpr (PACKED_FP8) {
      const auto subgroup = item.get_sub_group();
      const uint32_t subgroup_lane = subgroup.get_local_linear_id();
#pragma unroll
      for (uint32_t distance = kTileThreads / 2; distance > 0; distance >>= 1) {
        amax = sycl::fmax(
            amax,
            sycl::select_from_group(subgroup, amax, subgroup_lane ^ distance));
      }
      const float scale = sycl::fmax(
          amax / kFp8E4M3ScaleDivisor, std::numeric_limits<float>::min());
      if (entry != nullptr) {
        if (lane % kTileThreads == 0) {
          reinterpret_cast<float*>(
              entry + kDsMlaScalesOffset)[lane / kTileThreads] = scale;
        }
        const float inverse_scale = 1.f / scale;
        using cache_vec_t = vec_n_t<uint8_t, kValuesPerThread>;
        cache_vec_t quantized;
#pragma unroll
        for (int element = 0; element < kValuesPerThread; ++element) {
          float value = static_cast<float>(values.val[element]) * inverse_scale;
          value = sycl::fmax(-448.f, sycl::fmin(value, 448.f));
          quantized.val[element] = float_to_e4m3(value);
        }
        uint8_t* destination = entry + lane * kValuesPerThread;
        if (reinterpret_cast<uintptr_t>(destination) % alignof(cache_vec_t) ==
            0) {
          *reinterpret_cast<cache_vec_t*>(destination) = quantized;
        } else {
#pragma unroll
          for (int element = 0; element < kValuesPerThread; ++element) {
            destination[element] = quantized.val[element];
          }
        }
      }
    } else if (entry != nullptr) {
      scalar_t* destination =
          reinterpret_cast<scalar_t*>(entry) + lane * kValuesPerThread;
      if (reinterpret_cast<uintptr_t>(destination) %
              alignof(activation_vec_t) ==
          0) {
        *reinterpret_cast<activation_vec_t*>(destination) = values;
      } else {
#pragma unroll
        for (int element = 0; element < kValuesPerThread; ++element) {
          destination[element] = values.val[element];
        }
      }
    }

    if (lane < kDsMlaPeDim / 2) {
      scalar_t* row = key + token * key_stride;
      const scalar_t* table = cos_sin + positions[token] * kDsMlaPeDim;
      const acc_t key_even = static_cast<acc_t>(row[2 * lane]);
      const acc_t key_odd = static_cast<acc_t>(row[2 * lane + 1]);
      const acc_t key_cosine = static_cast<acc_t>(table[lane]);
      const acc_t key_sine = static_cast<acc_t>(table[lane + kDsMlaPeDim / 2]);
      const scalar_t rotated_even =
          static_cast<scalar_t>(key_even * key_cosine - key_odd * key_sine);
      const scalar_t rotated_odd =
          static_cast<scalar_t>(key_odd * key_cosine + key_even * key_sine);
      row[2 * lane] = rotated_even;
      row[2 * lane + 1] = rotated_odd;
      if (entry != nullptr) {
        // The packed fp8_ds_mla RoPE tail is always BF16 (see cache.cpp).
        using rope_t = std::
            conditional_t<PACKED_FP8, sycl::ext::oneapi::bfloat16, scalar_t>;
        constexpr int rope_offset =
            PACKED_FP8 ? kDsMlaRopeOffset : kDsMlaNopeDim * sizeof(scalar_t);
        rope_t* destination = reinterpret_cast<rope_t*>(entry + rope_offset);
        destination[2 * lane] =
            static_cast<rope_t>(static_cast<float>(rotated_even));
        destination[2 * lane + 1] =
            static_cast<rope_t>(static_cast<float>(rotated_odd));
      }
    }
  }
};

}  // namespace vllm

void mla_norm_rope_cache(
    torch::Tensor kv_c,
    torch::Tensor weight,
    torch::Tensor norm_out,
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor positions,
    torch::Tensor cos_sin,
    torch::Tensor kv_cache,
    torch::Tensor slot_mapping,
    double epsilon,
    const std::string& cache_dtype) {
  TORCH_CHECK(kv_c.is_xpu(), "MLA preprocessing requires XPU tensors");
  TORCH_CHECK(
      vllm::xpu::is_xe3p_arch(kv_c.device().index()),
      "MLA preprocessing requires an Xe3p XPU");
  const at::DeviceGuard device_guard(kv_c.device());
  const auto dtype = kv_c.scalar_type();
  TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf);
  TORCH_CHECK(kv_c.dim() == 2 && kv_c.size(1) == kDsMlaNopeDim);
  TORCH_CHECK(kv_c.stride(1) == 1);
  const int64_t tokens = kv_c.size(0);
  for (const auto& tensor : {weight, norm_out, query, key, cos_sin}) {
    TORCH_CHECK(
        tensor.device() == kv_c.device() && tensor.scalar_type() == dtype);
  }
  for (const auto& tensor : {positions, slot_mapping}) {
    TORCH_CHECK(
        tensor.device() == kv_c.device() && tensor.scalar_type() == at::kLong);
    TORCH_CHECK(tensor.dim() == 1 && tensor.is_contiguous());
  }
  TORCH_CHECK(
      weight.dim() == 1 && weight.numel() == kDsMlaNopeDim &&
      weight.is_contiguous());
  TORCH_CHECK(norm_out.sizes() == kv_c.sizes() && norm_out.is_contiguous());
  TORCH_CHECK(
      query.dim() == 3 && query.size(0) == tokens && query.size(1) > 0 &&
      query.size(2) == kDsMlaPeDim && query.stride(2) == 1);
  TORCH_CHECK(
      key.dim() == 2 && key.size(0) == tokens && key.size(1) == kDsMlaPeDim &&
      key.stride(1) == 1);
  TORCH_CHECK(positions.numel() == tokens && slot_mapping.numel() <= tokens);
  TORCH_CHECK(
      cos_sin.dim() == 2 && cos_sin.size(1) == kDsMlaPeDim &&
      cos_sin.is_contiguous());
  TORCH_CHECK(
      kv_cache.device() == kv_c.device() && kv_cache.dim() == 3 &&
      kv_cache.is_contiguous() && kv_cache.size(1) > 0);
  const bool packed = cache_dtype == "fp8_ds_mla";
  TORCH_CHECK(packed || cache_dtype == "auto");
  TORCH_CHECK(
      packed ? (kv_cache.scalar_type() == at::kByte &&
                kv_cache.size(2) == kDsMlaEntryBytes)
             : (kv_cache.scalar_type() == dtype &&
                kv_cache.size(2) == kDsMlaNopeDim + kDsMlaPeDim));
  TORCH_CHECK(epsilon >= 0.0);
  if (tokens == 0) return;
  auto& queue = vllm::xpu::vllmGetQueue();
  const int64_t query_heads = tokens * query.size(1);
  auto launch = [&](auto scalar_value,
                    auto packed_value,
                    auto vector_value,
                    auto heads_value,
                    auto batched_value) {
    using scalar_t = decltype(scalar_value);
    constexpr bool packed_fp8 = decltype(packed_value)::value;
    constexpr bool vector_query = decltype(vector_value)::value;
    constexpr int heads = decltype(heads_value)::value;
    constexpr bool batched_query = decltype(batched_value)::value;
    const int64_t query_groups =
        batched_query
            ? tokens
            : (vector_query ? (query_heads + kMlaQueryHeadsPerGroup - 1) /
                                  kMlaQueryHeadsPerGroup
                            : query_heads);
    const int64_t groups = tokens + query_groups;
    using kernel_t = vllm::mla_norm_rope_cache_kernel<
        scalar_t,
        packed_fp8,
        vector_query,
        heads,
        batched_query>;
    constexpr int threads = kernel_t::kThreads;
    kernel_t kernel{
        reinterpret_cast<const scalar_t*>(kv_c.data_ptr()),
        reinterpret_cast<const scalar_t*>(weight.data_ptr()),
        reinterpret_cast<scalar_t*>(norm_out.data_ptr()),
        reinterpret_cast<scalar_t*>(query.data_ptr()),
        reinterpret_cast<scalar_t*>(key.data_ptr()),
        reinterpret_cast<const scalar_t*>(cos_sin.data_ptr()),
        positions.data_ptr<int64_t>(),
        slot_mapping.data_ptr<int64_t>(),
        reinterpret_cast<uint8_t*>(kv_cache.data_ptr()),
        tokens,
        slot_mapping.numel(),
        query.size(1),
        kv_c.stride(0),
        query.stride(0),
        query.stride(1),
        key.stride(0),
        kv_cache.stride(0) * kv_cache.element_size(),
        kv_cache.stride(1) * kv_cache.element_size(),
        kv_cache.size(1),
        static_cast<float>(epsilon)};
    vllm::xpu::sycl_kernel_submit(
        queue, sycl::nd_range<1>(groups * threads, threads), kernel);
  };
  auto launch_mode = [&](auto scalar_value, auto packed_value) {
    using scalar_t = decltype(scalar_value);
    constexpr int query_align_elements = 2 * kMlaQueryVectorPairs;
    constexpr size_t query_alignment =
        alignof(sycl::vec<scalar_t, query_align_elements>);
    constexpr size_t table_alignment =
        alignof(sycl::vec<scalar_t, kMlaQueryVectorPairs>);
    const bool vector_query =
        query_heads >= kMlaQueryVectorMinHeads &&
        query.stride(0) % query_align_elements == 0 &&
        query.stride(1) % query_align_elements == 0 &&
        reinterpret_cast<uintptr_t>(query.data_ptr()) % query_alignment == 0 &&
        reinterpret_cast<uintptr_t>(cos_sin.data_ptr()) % table_alignment == 0;
    auto launch_heads = [&](auto heads_value) {
      constexpr int heads = decltype(heads_value)::value;
      if constexpr (heads == 32 || heads == 64) {
        constexpr int64_t max_batched_tokens = heads == 32 ? 1024 : 256;
        if (vector_query && tokens >= 256 && tokens <= max_batched_tokens) {
          launch(
              scalar_value,
              packed_value,
              std::true_type{},
              heads_value,
              std::true_type{});
          return;
        }
      }
      if (vector_query) {
        launch(
            scalar_value,
            packed_value,
            std::true_type{},
            heads_value,
            std::false_type{});
      } else {
        launch(
            scalar_value,
            packed_value,
            std::false_type{},
            heads_value,
            std::false_type{});
      }
    };
    switch (query.size(1)) {
      case 8:
        launch_heads(std::integral_constant<int, 8>{});
        break;
      case 16:
        launch_heads(std::integral_constant<int, 16>{});
        break;
      case 32:
        launch_heads(std::integral_constant<int, 32>{});
        break;
      case 64:
        launch_heads(std::integral_constant<int, 64>{});
        break;
      default:
        launch_heads(std::integral_constant<int, 0>{});
        break;
    }
  };
  if (dtype == at::kBFloat16) {
    if (packed)
      launch_mode(sycl::ext::oneapi::bfloat16{}, std::true_type{});
    else
      launch_mode(sycl::ext::oneapi::bfloat16{}, std::false_type{});
  } else {
    if (packed)
      launch_mode(sycl::half{}, std::true_type{});
    else
      launch_mode(sycl::half{}, std::false_type{});
  }
}
