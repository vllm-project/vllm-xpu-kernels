#include <sycl/sycl.hpp>

#include <algorithm>
#include <iostream>
#include <limits>
#include <string>

#include "dispatch_utils.h"
#include "quantization/fp8/fp8_quant_asm.h"
#include "quantization/fp8/quant_utils.h"
#include "quantization/utils.h"
#include "utils.h"
#include "utils/mem_cpy.h"
#include "quant_ns.h"
#include "sycl_launch.h"

// FP8 E4M3 scale divisor for Intel GPU
constexpr float kFp8E4M3ScaleDivisor = 448.f;

// DSV3.2 packed MLA cache entry ("fp8_ds_mla"): 512B fp8-e4m3 NoPE stored as
// 4 tiles of 128 elements, 16B of per-tile fp32 scales, then 128B of BF16 RoPE
// (FP16 inputs are converted so readers can always decode it as BF16).
constexpr int kDsMlaNopeDim = 512;
constexpr int kDsMlaPeDim = 64;
constexpr int kDsMlaTile = 128;
constexpr int kDsMlaNumTiles = kDsMlaNopeDim / kDsMlaTile;
constexpr int kDsMlaScalesOffset = kDsMlaNopeDim;
constexpr int kDsMlaRopeOffset = kDsMlaScalesOffset + kDsMlaNumTiles * 4;
constexpr int kDsMlaEntryBytes = kDsMlaRopeOffset + kDsMlaPeDim * 2;

namespace vllm {
inline namespace VLLM_QUANT_KERNEL_NS {

template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
class reshape_and_cache_kernel {
 public:
  reshape_and_cache_kernel(
      const scalar_t* __restrict__ key,
      const scalar_t* __restrict__ value,
      cache_t* __restrict__ key_cache,
      cache_t* __restrict__ value_cache,
      const int64_t* __restrict__ slot_mapping,
      int key_stride,
      int value_stride,
      int num_heads,
      int head_size,
      int block_size,
      int x,
      const float* k_scale,
      const float* v_scale)
      : key_(key),
        value_(value),
        key_cache_(key_cache),
        value_cache_(value_cache),
        slot_mapping_(slot_mapping),
        key_stride_(key_stride),
        value_stride_(value_stride),
        num_heads_(num_heads),
        head_size_(head_size),
        block_size_(block_size),
        x_(x),
        k_scale_(k_scale),
        v_scale_(v_scale) {}

  void operator()(const sycl::nd_item<1>& item) const {
    int group_idx = item.get_group(0);
    int local_idx = item.get_local_id(0);
    int local_range = item.get_local_range(0);
    int slot_idx = slot_mapping_[group_idx];
    if (slot_idx < 0) return;

    const int block_idx = slot_idx / block_size_;
    const int block_offset = slot_idx % block_size_;
    const int n = num_heads_ * head_size_;
    // fp8 caches are stored as uint8_t, so the fp8 bit pattern has to be
    // written (a plain assignment would convert the fp8 value to an integer).
    // CopyWithScaleOp divides by the dequant scale and saturates.
    const float k_scale_val =
        (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale_;
    const float v_scale_val =
        (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale_;
    const fp8::CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
    const fp8::CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};
    for (int i = local_idx; i < n; i += local_range) {
      const int src_key_idx = group_idx * key_stride_ + i;
      const int src_value_idx = group_idx * value_stride_ + i;
      const int head_idx = i / head_size_;
      const int head_offset = i % head_size_;
      const int x_idx = head_offset / x_;
      const int x_offset = head_offset % x_;
      const int dst_key_idx =
          block_idx * num_heads_ * (head_size_ / x_) * block_size_ * x_ +
          head_idx * (head_size_ / x_) * block_size_ * x_ +
          x_idx * block_size_ * x_ + block_offset * x_ + x_offset;
      const int dst_value_idx = block_idx * n * block_size_ +
                                head_idx * head_size_ * block_size_ +
                                head_offset * block_size_ + block_offset;
      // Load both inputs before storing so the loads are not serialized
      // behind the (possibly aliasing) cache stores.
      const scalar_t tgt_key = key_[src_key_idx];
      const scalar_t tgt_value = value_[src_value_idx];
      k_op(key_cache_[dst_key_idx], tgt_key);
      v_op(value_cache_[dst_value_idx], tgt_value);
    }
  }

 private:
  const scalar_t* __restrict__ key_;    // [num_tokens, num_heads, head_size]
  const scalar_t* __restrict__ value_;  // [num_tokens, num_heads, head_size]
  cache_t* __restrict__ key_cache_;     // [num_blocks, num_heads, head_size/x,
                                        // block_size, x]
  cache_t* __restrict__ value_cache_;   // [num_blocks, num_heads, head_size,
                                        // block_size]
  const int64_t* __restrict__ slot_mapping_;  // [num_tokens]
  const int key_stride_;
  const int value_stride_;
  const int num_heads_;
  const int head_size_;
  const int block_size_;
  const int x_;
  const float* k_scale_;
  const float* v_scale_;
};

template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
class reshape_and_cache_flash_strided_kernel {
 public:
  reshape_and_cache_flash_strided_kernel(
      const scalar_t* __restrict__ key,
      const scalar_t* __restrict__ value,
      cache_t* key_cache,
      cache_t* value_cache,
      const int64_t* __restrict__ slot_mapping,
      const int64_t block_stride,
      const int64_t page_stride,
      const int64_t head_stride,
      const int64_t key_stride,
      const int64_t value_stride,
      const int num_heads,
      const int head_size,
      const int block_size,
      const float* k_scale,
      const float* v_scale)
      : key_(key),
        value_(value),
        key_cache_(key_cache),
        value_cache_(value_cache),
        slot_mapping_(slot_mapping),
        block_stride_(block_stride),
        page_stride_(page_stride),
        head_stride_(head_stride),
        key_stride_(key_stride),
        value_stride_(value_stride),
        num_heads_(num_heads),
        head_size_(head_size),
        block_size_(block_size),
        k_scale_(k_scale),
        v_scale_(v_scale) {}

  void operator()(const sycl::nd_item<1>& item) const {
    int local_idx = item.get_local_id(0);
    int local_range = item.get_local_range(0);

    int token_idx = item.get_group(0);
    int64_t slot_idx = slot_mapping_[token_idx];
    if (slot_idx < 0) return;

    const int64_t block_idx = slot_idx / block_size_;
    const int64_t block_offset = slot_idx % block_size_;

    // Scale ops are identical for every head of this token — construct once.
    constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;
    const float k_scale_val =
        (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale_;
    const float v_scale_val =
        (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale_;
    using KVOp = fp8::CopyWithScaleOp<cache_t, scalar_t, kv_dt>;
    KVOp k_op{k_scale_val};
    KVOp v_op{v_scale_val};

    // Base pointers for this token (head offset applied per-slot below).
    const scalar_t* k_base = key_ + token_idx * key_stride_;
    const scalar_t* v_base = value_ + token_idx * value_stride_;
    // K/V cache bases for this (block_idx, block_offset); head offset added
    // per-slot. Supports both token-interleaved head-major (lbhnc, where
    // value_cache == key_cache + head_size) and dense head-major layouts
    // (lb2hnc [num_blocks, 2, num_heads, block_size, head_size],
    //  2lbhnc [2, num_blocks, num_heads, block_size, head_size], or separate
    //  head-major K/V caches sharing identical strides).
    const int64_t slot_offset =
        block_idx * block_stride_ + block_offset * page_stride_;
    cache_t* k_out_base = key_cache_ + slot_offset;
    cache_t* v_out_base = value_cache_ + slot_offset;

    // Partition all (head, vec) pairs across work-items.
    const int vecs_per_head = head_size_ / VEC_SIZE;
    const int total_vecs = num_heads_ * vecs_per_head;

    using vin_t = vec_n_t<scalar_t, VEC_SIZE>;
    using vout_t = vec_n_t<cache_t, VEC_SIZE>;
    DefaultVecOp<VEC_SIZE, scalar_t, cache_t, KVOp> k_vec_op{k_op};
    DefaultVecOp<VEC_SIZE, scalar_t, cache_t, KVOp> v_vec_op{v_op};

    // Check alignment once for head_idx=0; all other heads are offset by
    // multiples of head_stride_ which is checked for VEC_SIZE alignment below.
    constexpr int WIDTH = VEC_SIZE * sizeof(scalar_t);
    constexpr int WIDTH_CACHE = VEC_SIZE * sizeof(cache_t);
    const bool can_vec =
        ((reinterpret_cast<uintptr_t>(k_base) & (WIDTH - 1)) == 0) &&
        ((reinterpret_cast<uintptr_t>(v_base) & (WIDTH - 1)) == 0) &&
        ((reinterpret_cast<uintptr_t>(k_out_base) & (WIDTH_CACHE - 1)) == 0) &&
        ((reinterpret_cast<uintptr_t>(v_out_base) & (WIDTH_CACHE - 1)) == 0) &&
        ((head_size_ & (VEC_SIZE - 1)) == 0) &&
        ((head_stride_ & (VEC_SIZE - 1)) == 0);

    if (can_vec) {
      for (int slot = local_idx; slot < total_vecs; slot += local_range) {
        const int head_idx = slot / vecs_per_head;
        const int vec_idx = slot % vecs_per_head;

        const vin_t* k_vec_in =
            reinterpret_cast<const vin_t*>(k_base + head_idx * head_size_);
        const vin_t* v_vec_in =
            reinterpret_cast<const vin_t*>(v_base + head_idx * head_size_);
        const int64_t head_off = head_idx * head_stride_;
        vout_t* k_vec_out = reinterpret_cast<vout_t*>(k_out_base + head_off);
        vout_t* v_vec_out = reinterpret_cast<vout_t*>(v_out_base + head_off);

        vout_t k_tmp, v_tmp;
        k_vec_op(k_tmp, k_vec_in[vec_idx]);
        v_vec_op(v_tmp, v_vec_in[vec_idx]);
        k_vec_out[vec_idx] = k_tmp;
        v_vec_out[vec_idx] = v_tmp;
      }
      return;
    }

    // Scalar fallback: distribute individual elements across work-items.
    const int total_elems = num_heads_ * head_size_;
    for (int slot = local_idx; slot < total_elems; slot += local_range) {
      const int head_idx = slot / head_size_;
      const int elem_idx = slot % head_size_;

      const scalar_t* k_src = k_base + head_idx * head_size_;
      const scalar_t* v_src = v_base + head_idx * head_size_;
      const int64_t head_off = head_idx * head_stride_;
      cache_t* k_dst = k_out_base + head_off;
      cache_t* v_dst = v_out_base + head_off;

      k_op(k_dst[elem_idx], k_src[elem_idx]);
      v_op(v_dst[elem_idx], v_src[elem_idx]);
    }
  }

 private:
  const scalar_t* __restrict__ key_;    // [num_tokens, num_heads, head_size]
  const scalar_t* __restrict__ value_;  // [num_tokens, num_heads, head_size]
  cache_t* key_cache_;    // strided [num_blocks, block_size, num_heads,
                          // head_size]
  cache_t* value_cache_;  // strided [num_blocks, block_size, num_heads,
                          // head_size]
  const int64_t* __restrict__ slot_mapping_;  // [num_tokens]
  const int64_t block_stride_;
  const int64_t page_stride_;
  const int64_t head_stride_;
  const int64_t key_stride_;
  const int64_t value_stride_;
  const int num_heads_;
  const int head_size_;
  const int block_size_;
  const float* k_scale_;
  const float* v_scale_;
};

template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
class reshape_and_cache_flash_kernel {
 public:
  reshape_and_cache_flash_kernel(
      const scalar_t* __restrict__ key,
      const scalar_t* __restrict__ value,
      cache_t* __restrict__ key_cache,
      cache_t* __restrict__ value_cache,
      const int64_t* __restrict__ slot_mapping,
      const int64_t block_stride,
      const int64_t page_stride,
      const int64_t key_stride,
      const int64_t value_stride,
      const int num_heads,
      const int head_size,
      const int block_size,
      const float* k_scale,
      const float* v_scale)
      : key_(key),
        value_(value),
        key_cache_(key_cache),
        value_cache_(value_cache),
        slot_mapping_(slot_mapping),
        block_stride_(block_stride),
        page_stride_(page_stride),
        key_stride_(key_stride),
        value_stride_(value_stride),
        num_heads_(num_heads),
        head_size_(head_size),
        block_size_(block_size),
        k_scale_(k_scale),
        v_scale_(v_scale) {}

  void operator()
      [[sycl::reqd_sub_group_size(32)]] (const sycl::nd_item<1>& item) const {
    int64_t group_idx = item.get_group(0);
    int64_t local_idx = item.get_local_id(0);
    int local_range = item.get_local_range(0);
    int64_t slot_idx = slot_mapping_[group_idx];
    if (slot_idx < 0) return;

    const int64_t block_idx = slot_idx / block_size_;
    const int64_t block_offset = slot_idx % block_size_;
    const int n = num_heads_ * head_size_;

    // pointers to the beginning of the source row for this token.
    const scalar_t* __restrict__ key_src = key_ + group_idx * key_stride_;
    const scalar_t* __restrict__ value_src = value_ + group_idx * value_stride_;

    // find the start position inside the kv-cache for this token.
    cache_t* __restrict__ key_dst =
        key_cache_ + block_idx * block_stride_ + block_offset * page_stride_;
    cache_t* __restrict__ value_dst =
        value_cache_ + block_idx * block_stride_ + block_offset * page_stride_;

    constexpr int VEC_SIZE = (sizeof(scalar_t) == 2) ? 8 : 4;
#ifdef VLLM_FP8_QUANT_ASM_ENABLED
    // The Xe3p fcvt path multiplies, so it needs the inverted scale.
    float k_scale_val =
        (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : 1.0f / *k_scale_;
    float v_scale_val =
        (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : 1.0f / *v_scale_;

    fp8::CopyWithInvScaleOpAsm<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
    fp8::CopyWithInvScaleOpAsm<cache_t, scalar_t, kv_dt> v_op{v_scale_val};
#else
    float k_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *k_scale_;
    float v_scale_val = (kv_dt == Fp8KVCacheDataType::kAuto) ? 0.f : *v_scale_;

    fp8::CopyWithScaleOp<cache_t, scalar_t, kv_dt> k_op{k_scale_val};
    fp8::CopyWithScaleOp<cache_t, scalar_t, kv_dt> v_op{v_scale_val};
#endif
    vectorize_with_alignment<VEC_SIZE>(
        key_src, key_dst, n, local_idx, local_range, k_op);
    vectorize_with_alignment<VEC_SIZE>(
        value_src, value_dst, n, local_idx, local_range, v_op);
  }

 private:
  const scalar_t* __restrict__ key_;    // [num_tokens, num_heads, head_size]
  const scalar_t* __restrict__ value_;  // [num_tokens, num_heads, head_size]
  cache_t* __restrict__ key_cache_;     // [num_blocks, block_size, num_heads,
                                        // head_size]
  cache_t* __restrict__ value_cache_;   // [num_blocks, block_size, num_heads,
                                        // head_size]
  const int64_t* __restrict__ slot_mapping_;  // [num_tokens]
  const int64_t block_stride_;
  const int64_t page_stride_;
  const int64_t key_stride_;
  const int64_t value_stride_;
  const int num_heads_;
  const int head_size_;
  const int block_size_;
  const float* k_scale_;
  const float* v_scale_;
};

// index_t is int64_t when the cache or input offsets may exceed INT32_MAX,
// int otherwise (64-bit integer math is emulated and measurably slower).
template <
    typename scalar_t,
    typename cache_t,
    Fp8KVCacheDataType kv_dt,
    typename index_t>
class concat_and_cache_mla_kernel {
 public:
  concat_and_cache_mla_kernel(
      const scalar_t* __restrict__ kv_c,
      const scalar_t* __restrict__ k_pe,
      cache_t* __restrict__ kv_cache,
      const int64_t* __restrict__ slot_mapping,
      const int64_t block_stride,
      const int64_t entry_stride,
      const int64_t kv_c_stride,
      const int64_t k_pe_stride,
      const int kv_lora_rank,
      const int pe_dim,
      const int block_size,
      const float* scale,
      const bool skip_scale)
      : kv_c(kv_c),
        k_pe(k_pe),
        kv_cache(kv_cache),
        slot_mapping(slot_mapping),
        block_stride(static_cast<index_t>(block_stride)),
        entry_stride(static_cast<index_t>(entry_stride)),
        kv_c_stride(static_cast<index_t>(kv_c_stride)),
        k_pe_stride(static_cast<index_t>(k_pe_stride)),
        kv_lora_rank(kv_lora_rank),
        pe_dim(pe_dim),
        block_size(block_size),
        scale(scale),
        skip_scale(skip_scale) {}

  void operator()(const sycl::nd_item<1> item_id) const {
    const int64_t token_idx = item_id.get_group(0);
    const int64_t slot_idx = slot_mapping[token_idx];
    // NOTE: slot_idx can be -1 if the token is padded
    if (slot_idx < 0) {
      return;
    }
    // 64-bit: one layer's cache view can exceed 2^31 elements (e.g. a 5 GiB
    // bf16 GLM-5.3 latent cache); 32-bit offsets wrap and write out of bounds.
    const index_t token = static_cast<index_t>(token_idx);
    const index_t block_idx = static_cast<index_t>(slot_idx / block_size);
    const index_t block_offset = static_cast<index_t>(slot_idx % block_size);

    auto copy = [&](const scalar_t* __restrict__ src,
                    cache_t* dst,
                    index_t src_stride,
                    index_t dst_stride,
                    int size,
                    int offset) {
      const scalar_t* __restrict__ src_row = src + token * src_stride;
      cache_t* dst_row =
          dst + block_idx * block_stride + block_offset * entry_stride + offset;
      for (int i = item_id.get_local_id(0); i < size;
           i += item_id.get_local_range(0)) {
        if constexpr (kv_dt == Fp8KVCacheDataType::kAuto) {
          dst_row[i] = src_row[i];
        } else {
          using fp8_dtype = std::conditional_t<
              kv_dt == Fp8KVCacheDataType::kFp8E5M2,
              at::Float8_e5m2,
              at::Float8_e4m3fn>;
          const float fp8_max = vllm::fp8::quant_type_max_v<fp8_dtype>;
          float x = static_cast<float>(src_row[i]);
          if (!skip_scale) {
            x /= *scale;
          }
          x = sycl::fmax(-fp8_max, sycl::fmin(x, fp8_max));
          auto fp8_val = static_cast<fp8_dtype>(x);
          dst_row[i] = sycl::bit_cast<cache_t>(fp8_val);
        }
      }
    };

    copy(kv_c, kv_cache, kv_c_stride, block_stride, kv_lora_rank, 0);
    copy(k_pe, kv_cache, k_pe_stride, block_stride, pe_dim, kv_lora_rank);
  }

 private:
  const scalar_t* __restrict__ kv_c;  // [num_tokens, kv_lora_rank]
  const scalar_t* __restrict__ k_pe;  // [num_tokens, pe_dim]
  cache_t* __restrict__ kv_cache;  // [num_blocks, block_size, (kv_lora_rank +
                                   // pe_dim)]
  const int64_t* __restrict__ slot_mapping;  // [num_tokens]
  const index_t block_stride;                //
  const index_t entry_stride;                //
  const index_t kv_c_stride;                 //
  const index_t k_pe_stride;                 //
  const int kv_lora_rank;                    //
  const int pe_dim;                          //
  const int block_size;                      //
  const float* scale;                        //
  const bool skip_scale;                     //
};

// grid is launched with dimensions (batch, num_splits)
template <typename scalar_t>
class gather_cache_kernel {
 public:
  gather_cache_kernel(
      const scalar_t* __restrict__ src_cache,
      scalar_t* __restrict__ dst,
      const int32_t* __restrict__ block_table,
      const int32_t* __restrict__ cu_seq_lens,
      const int32_t block_size,
      const int32_t entry_size,
      const int64_t block_table_stride,
      const int64_t cache_block_stride,
      const int64_t cache_entry_stride,
      const int64_t dst_entry_stride,
      const int32_t* __restrict__ seq_starts)
      : src_cache(src_cache),
        dst(dst),
        block_table(block_table),
        cu_seq_lens(cu_seq_lens),
        block_size(block_size),
        entry_size(entry_size),
        block_table_stride(block_table_stride),
        cache_block_stride(cache_block_stride),
        cache_entry_stride(cache_entry_stride),
        dst_entry_stride(dst_entry_stride),
        seq_starts(seq_starts) {}

  void operator()(const sycl::nd_item<2> item_id) const {
    const int64_t bid = item_id.get_group(1);  // Batch ID
    const int32_t num_splits = item_id.get_global_range(0);
    const int32_t split = item_id.get_group(0);
    const int32_t seq_start = cu_seq_lens[bid];
    const int32_t seq_end = cu_seq_lens[bid + 1];
    const int32_t seq_len = seq_end - seq_start;
    const int32_t tot_blocks = (seq_len + block_size - 1) / block_size;
    const int32_t split_blocks = (tot_blocks + num_splits - 1) / num_splits;

    const int32_t split_start = split * split_blocks;
    const int32_t split_end = std::min((split + 1) * split_blocks, tot_blocks);

    const bool is_active_split = (split_start < tot_blocks);
    const bool is_last_split = (split_end == tot_blocks);

    if (!is_active_split) return;

    int32_t full_blocks_end = split_end;
    int32_t partial_block_size = 0;

    // Adjust the pointer for the block_table for this batch.
    // If seq_starts is provided, compute an offset based on (seq_starts[bid] /
    // page_size)
    const int32_t batch_offset = bid * block_table_stride;
    int32_t offset = 0;
    if (seq_starts != nullptr) {
      offset = seq_starts[bid] / block_size;
    }
    const int32_t* batch_block_table = block_table + batch_offset + offset;

    // Adjust dst pointer based on the cumulative sequence lengths.
    scalar_t* dst_ptr = dst + seq_start * dst_entry_stride;

    if (is_last_split) {
      partial_block_size = seq_len % block_size;
      if (partial_block_size) full_blocks_end -= 1;
    }

    auto copy_entry = [&](const scalar_t* __restrict__ _src,
                          scalar_t* __restrict__ _dst) {
      for (int i = item_id.get_local_id(1); i < entry_size;
           i += item_id.get_local_range(1))
        _dst[i] = _src[i];
    };

    for (int pid = split_start; pid < full_blocks_end; ++pid) {
      auto block_id = batch_block_table[pid];
      auto block_start_ptr = src_cache + block_id * cache_block_stride;
      auto block_dst_ptr = dst_ptr + pid * block_size * dst_entry_stride;
      for (int eid = 0; eid < block_size; ++eid) {
        copy_entry(
            block_start_ptr + eid * cache_entry_stride,
            block_dst_ptr + eid * dst_entry_stride);
      }
    }

    if (partial_block_size) {
      auto block_id = batch_block_table[full_blocks_end];
      auto block_start_ptr = src_cache + block_id * cache_block_stride;
      auto block_dst_ptr =
          dst_ptr + full_blocks_end * block_size * dst_entry_stride;
      for (int eid = 0; eid < partial_block_size; ++eid) {
        copy_entry(
            block_start_ptr + eid * cache_entry_stride,
            block_dst_ptr + eid * dst_entry_stride);
      }
    }
  }

 private:
  const scalar_t* __restrict__ src_cache;   // [NUM_BLOCKS, BLOCK_SIZE,
                                            // ENTRIES...]
  scalar_t* __restrict__ dst;               // [TOT_TOKENS, ENTRIES...]
  const int32_t* __restrict__ block_table;  // [BATCH, BLOCK_INDICES]
  const int32_t* __restrict__ cu_seq_lens;  // [BATCH+1]
  const int32_t block_size;
  const int32_t entry_size;
  const int64_t block_table_stride;
  const int64_t cache_block_stride;
  const int64_t cache_entry_stride;
  const int64_t dst_entry_stride;
  const int32_t* __restrict__ seq_starts;  // Optional: starting offsets per
};

// DeepseekV4 K-cache token layout: 448 FP8 e4m3 NoPE values quantized in
// blocks of 64 (7 UE8M0 scale bytes stored in an 8-byte group), followed by
// 64 raw BF16 RoPE values, for 448 + 64 * 2 = 576 data bytes + 8 scale bytes
// = 584 bytes per token.
struct DeepseekV4KCacheLayout {
  static constexpr bool kInterleaved = false;
  static constexpr int kFp8Dim = 448;
  static constexpr int kQuantBlockSize = 64;
  static constexpr int kTokenDataBytes = 576;
  static constexpr int kTokenScaleBytes = 8;
};

// DeepseekV4.1 K-cache token layout: all 512 dims (RoPE included) stored as
// FP8 e4m3 quantized in blocks of 32 (16 UE8M0 scale bytes), no BF16 tail,
// for 512 data bytes + 16 scale bytes = 528 bytes per token. Each token's
// scales immediately follow its own data, unlike V4's separate scale region.
struct DeepseekV41KCacheLayout {
  static constexpr bool kInterleaved = true;
  static constexpr int kFp8Dim = 512;
  static constexpr int kQuantBlockSize = 32;
  static constexpr int kTokenDataBytes = 512;
  static constexpr int kTokenScaleBytes = 16;
};

template <typename Layout>
class dequantize_and_gather_k_cache_kernel_impl {
 public:
  static constexpr int kSubgroupSize = 32;
  static constexpr int kRowsPerGroup = 2;
  static constexpr int kFp8Dim = Layout::kFp8Dim;
  static constexpr int kQuantBlockSize = Layout::kQuantBlockSize;
  static constexpr int kTokenDataBytes = Layout::kTokenDataBytes;
  static constexpr int kTokenScaleBytes = Layout::kTokenScaleBytes;
  static constexpr int kTokenStrideBytes =
      kTokenDataBytes + (Layout::kInterleaved ? kTokenScaleBytes : 0);
  // Trailing raw BF16 values and the resulting dequantized head dim.
  static constexpr int kTailDim =
      (kTokenDataBytes - kFp8Dim) / sizeof(at::BFloat16);
  static constexpr int kHeadDim = kFp8Dim + kTailDim;
  // Each step dequantizes 8 values: an 8-byte load and a 16-byte store.
  static constexpr int kVecSize = 8;
  static constexpr int kNumFp8Vecs = kFp8Dim / kVecSize;

  dequantize_and_gather_k_cache_kernel_impl(
      at::BFloat16* __restrict__ out,
      const uint8_t* __restrict__ k_cache,
      const int32_t* __restrict__ seq_lens,
      const int32_t* __restrict__ gather_lens,
      const int32_t* __restrict__ block_table,
      int64_t out_stride0,
      int64_t out_stride1,
      int64_t cache_block_stride,
      int64_t block_table_stride,
      int32_t cache_block_size,
      int32_t offset,
      int32_t max_rows)
      : out_(out),
        k_cache_(k_cache),
        seq_lens_(seq_lens),
        gather_lens_(gather_lens),
        block_table_(block_table),
        out_stride0_(out_stride0),
        out_stride1_(out_stride1),
        cache_block_stride_(cache_block_stride),
        block_table_stride_(block_table_stride),
        cache_block_size_(cache_block_size),
        offset_(offset),
        max_rows_(max_rows) {}

  void operator() [[sycl::reqd_sub_group_size(kSubgroupSize)]] (
      const sycl::nd_item<2>& item) const {
    const int row_tile = static_cast<int>(item.get_group(0));
    const int batch_idx = static_cast<int>(item.get_group(1));
    const int subgroup_idx = static_cast<int>(item.get_local_id(0));
    const int lane = static_cast<int>(item.get_local_id(1));

    const int seq_len = seq_lens_[batch_idx];
    const int gather_len =
        gather_lens_ == nullptr ? seq_len : gather_lens_[batch_idx];
    const int out_row = row_tile * kRowsPerGroup + subgroup_idx;
    // The grid is rounded up to kRowsPerGroup rows, so also guard against the
    // output/block_table capacity.
    if (out_row >= gather_len || out_row >= max_rows_) {
      return;
    }

    const int start_pos = seq_len - gather_len;
    const int pos = start_pos + out_row;
    const int block_in_seq = pos / cache_block_size_;
    const int pos_in_block = pos % cache_block_size_;

    const int64_t block_table_batch_offset =
        static_cast<int64_t>(batch_idx) * block_table_stride_;
    const int64_t physical_block_idx =
        block_table_[block_table_batch_offset + block_in_seq];

    const uint8_t* cache_block_ptr =
        k_cache_ + physical_block_idx * cache_block_stride_;
    const uint8_t* token_data_ptr =
        cache_block_ptr +
        static_cast<int64_t>(pos_in_block) * kTokenStrideBytes;
    const uint8_t* token_scale_ptr;
    if constexpr (Layout::kInterleaved) {
      token_scale_ptr = token_data_ptr + kTokenDataBytes;
    } else {
      token_scale_ptr =
          cache_block_ptr +
          static_cast<int64_t>(cache_block_size_) * kTokenDataBytes +
          static_cast<int64_t>(pos_in_block) * kTokenScaleBytes;
    }

    at::BFloat16* out_row_ptr =
        out_ + static_cast<int64_t>(batch_idx) * out_stride0_ +
        static_cast<int64_t>(offset_ + out_row) * out_stride1_;

    // V4 keeps all scale bytes in one 8-byte group; V4.1 has 16 scale bytes,
    // so fall back to per-quant-block byte reads for the wider record.
    uint64_t scale_bits = 0;
    if constexpr (kTokenScaleBytes <= 8) {
      scale_bits = *reinterpret_cast<const uint64_t*>(token_scale_ptr);
    }

    // kQuantBlockSize is a multiple of kVecSize, so each vector stays inside
    // one quant block and shares a single scale.
    constexpr int kVecsPerQuantBlock = kQuantBlockSize / kVecSize;
    for (int vec_idx = lane; vec_idx < kNumFp8Vecs; vec_idx += kSubgroupSize) {
      // A UE8M0 byte is the IEEE-754 biased exponent of 2^(byte-127).
      const int scale_idx = vec_idx / kVecsPerQuantBlock;
      uint32_t exponent_bits;
      if constexpr (kTokenScaleBytes <= 8) {
        exponent_bits =
            static_cast<uint32_t>((scale_bits >> (scale_idx * 8)) & 0xFFu);
      } else {
        exponent_bits = static_cast<uint32_t>(token_scale_ptr[scale_idx]);
      }
      // Byte 0 is 2^-127, an fp32 subnormal: apply it as 2^-64 * 2^-63, so
      // neither factor is subnormal and the product rounds once.
      const float scale = exponent_bits != 0
                              ? sycl::bit_cast<float>(exponent_bits << 23)
                              : 0x1p-64f;
      const float scale_lo = exponent_bits != 0 ? 1.0f : 0x1p-63f;

      const vec_n_t<uint8_t, kVecSize> src =
          *reinterpret_cast<const vec_n_t<uint8_t, kVecSize>*>(
              token_data_ptr + vec_idx * kVecSize);

      vec_n_t<at::BFloat16, kVecSize> dst;
#pragma unroll
      for (int i = 0; i < kVecSize; ++i) {
        const at::Float8_e4m3fn fp8_val =
            sycl::bit_cast<at::Float8_e4m3fn>(src.val[i]);
        dst.val[i] = static_cast<at::BFloat16>(
            static_cast<float>(fp8_val) * scale * scale_lo);
      }
      *reinterpret_cast<vec_n_t<at::BFloat16, kVecSize>*>(
          out_row_ptr + vec_idx * kVecSize) = dst;
    }

    // Raw BF16 tail (V4 [448:512]); V4.1 has no tail. Each uint32 word holds
    // two BF16 values and is copied by one work-item.
    if constexpr (kTailDim > 0) {
      constexpr int kTailWords =
          kTailDim * sizeof(at::BFloat16) / sizeof(uint32_t);
      const uint32_t* tail_src =
          reinterpret_cast<const uint32_t*>(token_data_ptr + kFp8Dim);
      uint32_t* tail_dst = reinterpret_cast<uint32_t*>(out_row_ptr + kFp8Dim);
#pragma unroll
      for (int w = lane; w < kTailWords; w += kSubgroupSize) {
        tail_dst[w] = tail_src[w];
      }
    }
  }

 private:
  at::BFloat16* __restrict__ out_;
  const uint8_t* __restrict__ k_cache_;
  const int32_t* __restrict__ seq_lens_;
  const int32_t* __restrict__ gather_lens_;
  const int32_t* __restrict__ block_table_;
  int64_t out_stride0_;
  int64_t out_stride1_;
  int64_t cache_block_stride_;
  int64_t block_table_stride_;
  int32_t cache_block_size_;
  int32_t offset_;
  int32_t max_rows_;
};

// V4 (584 B) is the default record; V4.1 (528 B) is the all-dims MXFP8 record.
using dequantize_and_gather_k_cache_kernel =
    dequantize_and_gather_k_cache_kernel_impl<DeepseekV4KCacheLayout>;
using dequantize_and_gather_k_mxfp8_cache_kernel =
    dequantize_and_gather_k_cache_kernel_impl<DeepseekV41KCacheLayout>;

template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
class indexer_k_quant_and_cache_kernel {
 public:
  indexer_k_quant_and_cache_kernel(
      const scalar_t* __restrict__ k,
      cache_t* __restrict__ kv_cache,
      const int64_t* __restrict__ slot_mapping,
      const int head_dim,
      const int quant_block_size,
      const int cache_block_size,
      const int64_t cache_block_stride,
      bool use_ue8m0)
      : k_(k),
        kv_cache_(kv_cache),
        slot_mapping_(slot_mapping),
        head_dim_(head_dim),
        quant_block_size_(quant_block_size),
        cache_block_size_(cache_block_size),
        cache_block_stride_(cache_block_stride),
        use_ue8m0_(use_ue8m0) {}

  void operator()(const sycl::nd_item<2>& item_id) const {
    constexpr int VEC_SIZE = 4;
    int64_t local_x = item_id.get_local_id(0);
    int64_t local_y = item_id.get_local_id(1);
    int64_t group_x = item_id.get_group(0);
    int64_t token_idx = item_id.get_group(1);
    int64_t head_dim_idx =
        (group_x * item_id.get_local_range(0) * item_id.get_local_range(1) +
         local_x * item_id.get_local_range(1) + local_y) *
        VEC_SIZE;

    int64_t slot_idx = slot_mapping_[token_idx];
    const int64_t block_idx = slot_idx / cache_block_size_;
    const int64_t block_offset = slot_idx % cache_block_size_;

    if (slot_idx < 0 || head_dim_idx >= head_dim_) return;

    // Compute local amax
    float amax = 0.f;
    scalar_t k_vals[VEC_SIZE];
    for (int i = 0; i < VEC_SIZE; i++) {
      k_vals[i] = k_[token_idx * head_dim_ + head_dim_idx + i];
      amax = sycl::fmax(amax, sycl::fabs(static_cast<float>(k_vals[i])));
    }

    // group-level reduction (sub-group reduce max)
    auto sg = item_id.get_sub_group();
    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>{});

    float scale = sycl::fmax(amax, 1e-4f) / kFp8E4M3ScaleDivisor;

    if (use_ue8m0_) {
      scale = sycl::exp2(sycl::ceil(sycl::log2(scale)));
    }
    // Put scale in the back of quanted values for the sake of data contiuity.
    // Blocks may be strided (e.g. a per-layer view into a KV pool shared by
    // several layers), so address blocks with the cache's block stride.
    const int64_t block_base = block_idx * cache_block_stride_;
    const int64_t dst_offset =
        block_base + block_offset * head_dim_ + head_dim_idx;

    fp8::CopyWithScaleOp<cache_t, scalar_t, kv_dt> op{scale};
    for (int i = 0; i < VEC_SIZE; i++) {
      op(kv_cache_[dst_offset + i], k_vals[i]);
    }

    if (local_y == 0) {
      const int64_t dst_scale_idx =
          block_base + cache_block_size_ * head_dim_ +
          (block_offset * head_dim_ + head_dim_idx) * 4 / quant_block_size_;
      *reinterpret_cast<float*>(kv_cache_ + dst_scale_idx) = scale;
    }
  }

 private:
  const scalar_t* __restrict__ k_;  // [num_tokens, head_dim]
  cache_t* __restrict__ kv_cache_;  // [num_blocks, block_size, cache_stride]
  const int64_t* __restrict__ slot_mapping_;  // [num_tokens]
  const int64_t head_dim_;
  const int64_t quant_block_size_;
  const int64_t cache_block_size_;
  const int64_t cache_block_stride_;  // in cache_t (byte) elements
  const bool use_ue8m0_;
};

// Kernel to gather K data and its FP8 block-scales back from the paged KV-cache
// into flat contiguous destination tensors, used during attention prefill.
template <int BLOCK_Y_SIZE>
class cp_gather_indexer_k_quant_cache_kernel {
 public:
  cp_gather_indexer_k_quant_cache_kernel(
      const char* __restrict__ kv_cache,
      char* __restrict__ dst_k,
      char* __restrict__ dst_scale,
      const int32_t* __restrict__ block_table,
      const int32_t* __restrict__ cu_seq_lens,
      sycl::local_accessor<int, 1> batch_idx_acc,
      const int batch_size,
      const int64_t token_stride,
      const int64_t head_dim,
      const int64_t block_stride,
      const int64_t cache_block_size,
      const int num_blocks,
      const int num_tokens,
      const int quant_block_size)
      : kv_cache_(kv_cache),
        dst_k_(dst_k),
        dst_scale_(dst_scale),
        block_table_(block_table),
        cu_seq_lens_(cu_seq_lens),
        batch_idx_acc_(batch_idx_acc),
        batch_size_(batch_size),
        token_stride_(token_stride),
        head_dim_(head_dim),
        block_stride_(block_stride),
        cache_block_size_(cache_block_size),
        num_blocks_(num_blocks),
        num_tokens_(num_tokens),
        quant_block_size_(quant_block_size) {}

  void operator()(sycl::nd_item<2> item) const {
    // VEC_SIZE = sizeof(sycl::float4) / sizeof(char) = 16
    // This matches CUDA's float4 vectorised load/store of fp8 bytes.
    constexpr int VEC_SIZE = 16;

    const int local_x = static_cast<int>(item.get_local_id(0));
    const int local_y = static_cast<int>(item.get_local_id(1));
    const int local_range_x =
        static_cast<int>(item.get_local_range(0));  // BLOCK_Y_SIZE
    const int local_range_y = static_cast<int>(item.get_local_range(1));  // 8

    const int token_idx =
        static_cast<int>(item.get_group(0) * local_range_x + local_x);
    const int head_idx =
        static_cast<int>(item.get_group(1) * local_range_y + local_y) *
        VEC_SIZE;

    // Seed SLM with -1, as CUDA does: num_tokens_ may be an upper bound of
    // cu_seq_lens[-1], and a token no batch matches keeps -1.
    if (local_y == 0 && token_idx < num_tokens_) {
      batch_idx_acc_[local_x] = -1;
    }
    // The seed must land before another local_y writes a match.
    sycl::group_barrier(item.get_group());

    for (int iter = 0; iter < (batch_size_ + local_range_y - 1) / local_range_y;
         ++iter) {
      int tid = iter * local_range_y + local_y;
      if (tid < batch_size_) {
        const int seq_start = cu_seq_lens_[tid];
        const int seq_end = cu_seq_lens_[tid + 1];
        if (token_idx >= seq_start && token_idx < seq_end) {
          batch_idx_acc_[local_x] = tid;
        }
      }
    }

    // Synchronise SLM writes before any thread reads batch_idx_acc_
    sycl::group_barrier(item.get_group());

    // Exit threads after barrier to make sure nothing to write.
    if (head_idx >= static_cast<int>(head_dim_) || token_idx >= num_tokens_) {
      return;
    }

    const int my_batch = batch_idx_acc_[local_x];
    if (my_batch < 0) {
      return;
    }
    const int inbatch_seq_idx = token_idx - cu_seq_lens_[my_batch];
    const int block_idx = block_table_
        [my_batch * num_blocks_ + inbatch_seq_idx / cache_block_size_];

    const int64_t src_block_offset =
        static_cast<int64_t>(block_idx) * block_stride_;
    const int64_t cache_inblock_offset =
        static_cast<int64_t>(inbatch_seq_idx % cache_block_size_) * head_dim_ +
        head_idx;
    const int64_t src_inblock_offset = src_block_offset + cache_inblock_offset;
    const int64_t dst_inblock_offset =
        static_cast<int64_t>(token_idx) * token_stride_ + head_idx;

    // Vectorised 16-byte copy: read 16 fp8 bytes from cache, write to dst_k
    // Use float4 only when both src/dst are 16-byte aligned and full chunk
    // fits.
    const bool src_aligned = (src_inblock_offset % VEC_SIZE) == 0;
    const bool dst_aligned = (dst_inblock_offset % VEC_SIZE) == 0;
    const bool full_chunk =
        (head_idx + VEC_SIZE <= static_cast<int>(head_dim_));
    if (full_chunk && src_aligned && dst_aligned) {
      *reinterpret_cast<sycl::float4*>(dst_k_ + dst_inblock_offset) =
          *reinterpret_cast<const sycl::float4*>(
              kv_cache_ + src_inblock_offset);
    } else {
      int remains =
          full_chunk ? VEC_SIZE : static_cast<int>(head_dim_) - head_idx;
      for (int i = 0; i < remains; i++) {
        dst_k_[dst_inblock_offset + i] = kv_cache_[src_inblock_offset + i];
      }
    }

    // Scale copy: only local_y==0 writes (one scale per quant_block)
    if (local_y == 0) {
      const int64_t src_scale_offset =
          src_block_offset +
          static_cast<int64_t>(cache_block_size_) * head_dim_ +
          cache_inblock_offset * 4 / quant_block_size_;
      reinterpret_cast<float*>(
          dst_scale_)[dst_inblock_offset / quant_block_size_] =
          reinterpret_cast<const float*>(kv_cache_)[src_scale_offset / 4];
    }
  }

 private:
  const char* kv_cache_;
  char* dst_k_;
  char* dst_scale_;
  const int32_t* block_table_;
  const int32_t* cu_seq_lens_;
  sycl::local_accessor<int, 1> batch_idx_acc_;
  int batch_size_;
  int64_t token_stride_;
  int64_t head_dim_;
  int64_t block_stride_;
  int64_t cache_block_size_;
  int num_blocks_;
  int num_tokens_;
  int quant_block_size_;
};

// grid is launched with dimensions (num_tokens)
template <typename scalar_t, typename cache_t, Fp8KVCacheDataType kv_dt>
class gather_and_maybe_dequant_cache_kernel {
 public:
  gather_and_maybe_dequant_cache_kernel(
      const cache_t* __restrict__ src_cache,
      scalar_t* __restrict__ dst,
      const int32_t* __restrict__ block_table,
      const int32_t* __restrict__ cu_seq_lens,
      const int32_t* __restrict__ token_to_seq,
      const int32_t num_tokens,
      const int32_t block_size,
      const int32_t entry_size,
      const int64_t block_table_stride,
      const int64_t cache_block_stride,
      const int64_t cache_entry_stride,
      const int64_t dst_entry_stride,
      const float* __restrict__ scale,
      const int32_t* __restrict__ seq_starts)
      : src_cache_(src_cache),
        dst_(dst),
        block_table_(block_table),
        cu_seq_lens_(cu_seq_lens),
        token_to_seq_(token_to_seq),
        num_tokens_(num_tokens),
        block_size_(block_size),
        entry_size_(entry_size),
        block_table_stride_(block_table_stride),
        cache_block_stride_(cache_block_stride),
        cache_entry_stride_(cache_entry_stride),
        dst_entry_stride_(dst_entry_stride),
        scale_(scale),
        seq_starts_(seq_starts) {}

  void operator()(const sycl::nd_item<1>& item) const {
    const int32_t token_id = item.get_group(0);
    if (token_id >= num_tokens_) return;

    const int64_t batch_id = token_to_seq_[token_id];
    const int64_t batch_start = cu_seq_lens_[batch_id];
    const int64_t batch_end = cu_seq_lens_[batch_id + 1];
    int32_t batch_offset = token_id - static_cast<int32_t>(batch_start);

    if (token_id >= batch_end) return;

    int32_t offset = 0;
    if (seq_starts_ != nullptr) {
      offset = seq_starts_[batch_id];
    }
    batch_offset += offset;
    const int32_t block_table_id = batch_offset / block_size_;
    const int32_t slot_id = batch_offset % block_size_;
    const int32_t block_table_offset =
        batch_id * block_table_stride_ + block_table_id;
    const int32_t block_id = block_table_[block_table_offset];
    const int64_t cache_offset =
        block_id * cache_block_stride_ + slot_id * cache_entry_stride_;

    scalar_t* dst_ptr = dst_ + token_id * dst_entry_stride_;
    const cache_t* src_ptr = src_cache_ + cache_offset;

    const int local_id = item.get_local_id(0);
    const int local_range = item.get_local_range(0);

    for (int i = local_id; i < entry_size_; i += local_range) {
      if constexpr (kv_dt == Fp8KVCacheDataType::kAuto) {
        dst_ptr[i] = static_cast<scalar_t>(src_ptr[i]);
      } else if constexpr (kv_dt == Fp8KVCacheDataType::kFp8E4M3) {
        at::Float8_e4m3fn fp8_val =
            sycl::bit_cast<at::Float8_e4m3fn>(src_ptr[i]);
        dst_ptr[i] =
            static_cast<scalar_t>(static_cast<float>(fp8_val) * (*scale_));
      } else if constexpr (kv_dt == Fp8KVCacheDataType::kFp8E5M2) {
        at::Float8_e5m2 fp8_val = sycl::bit_cast<at::Float8_e5m2>(src_ptr[i]);
        dst_ptr[i] =
            static_cast<scalar_t>(static_cast<float>(fp8_val) * (*scale_));
      }
    }
  }

 private:
  const cache_t* __restrict__ src_cache_;     // [NUM_BLOCKS, BLOCK_SIZE,
                                              // ENTRIES...]
  scalar_t* __restrict__ dst_;                // [TOT_TOKENS, ENTRIES...]
  const int32_t* __restrict__ block_table_;   // [BATCH, BLOCK_INDICES]
  const int32_t* __restrict__ cu_seq_lens_;   // [BATCH+1]
  const int32_t* __restrict__ token_to_seq_;  // [MAX_TOKEN_ACROSS_CHUNKS]
  const int32_t num_tokens_;
  const int32_t block_size_;
  const int32_t entry_size_;
  const int64_t block_table_stride_;
  const int64_t cache_block_stride_;
  const int64_t cache_entry_stride_;
  const int64_t dst_entry_stride_;
  const float* __restrict__ scale_;
  const int32_t* __restrict__ seq_starts_;  // Optional: starting offsets per
                                            // batch
};

// Writes the DSV3.2 packed ("fp8_ds_mla") entry for one token.
// Work-group grid is (kDsMlaNumTiles + 1, num_tokens): groups 0..3 each own one
// 128-element NoPE tile and its fp32 scale, the last group stores the RoPE tail
// unquantized as BF16. Strides are in bytes.
template <typename scalar_t, int TILE_THREADS>
class concat_and_cache_ds_mla_kernel {
 public:
  concat_and_cache_ds_mla_kernel(
      const scalar_t* __restrict__ kv_c,
      const scalar_t* __restrict__ k_pe,
      uint8_t* __restrict__ kv_cache,
      const int64_t* __restrict__ slot_mapping,
      const int64_t block_stride,
      const int64_t entry_stride,
      const int64_t kv_c_stride,
      const int64_t k_pe_stride,
      const int block_size)
      : kv_c_(kv_c),
        k_pe_(k_pe),
        kv_cache_(kv_cache),
        slot_mapping_(slot_mapping),
        block_stride_(block_stride),
        entry_stride_(entry_stride),
        kv_c_stride_(kv_c_stride),
        k_pe_stride_(k_pe_stride),
        block_size_(block_size) {}

  void operator()(const sycl::nd_item<2>& item) const {
    const int64_t token_idx = item.get_group(1);
    const int64_t slot_idx = slot_mapping_[token_idx];
    // NOTE: slot_idx can be -1 if the token is padded
    if (slot_idx < 0) {
      return;
    }
    const int64_t block_idx = slot_idx / block_size_;
    const int64_t block_offset = slot_idx % block_size_;
    uint8_t* __restrict__ entry =
        kv_cache_ + block_idx * block_stride_ + block_offset * entry_stride_;

    const int part = static_cast<int>(item.get_group(0));
    const int lid = static_cast<int>(item.get_local_id(0));

    if (part == kDsMlaNumTiles) {
      using rope_t = sycl::ext::oneapi::bfloat16;
      const scalar_t* __restrict__ src = k_pe_ + token_idx * k_pe_stride_;
      rope_t* __restrict__ dst =
          reinterpret_cast<rope_t*>(entry + kDsMlaRopeOffset);
      for (int i = lid; i < kDsMlaPeDim; i += TILE_THREADS) {
        dst[i] = static_cast<rope_t>(static_cast<float>(src[i]));
      }
      return;
    }

    constexpr int kValsPerItem = kDsMlaTile / TILE_THREADS;
    const scalar_t* __restrict__ src = kv_c_ + token_idx * kv_c_stride_ +
                                       part * kDsMlaTile + lid * kValsPerItem;

    float vals[kValsPerItem];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < kValsPerItem; ++i) {
      vals[i] = static_cast<float>(src[i]);
      amax = sycl::fmax(amax, sycl::fabs(vals[i]));
    }
    amax =
        sycl::reduce_over_group(item.get_group(), amax, sycl::maximum<float>{});

    const float tile_scale = sycl::fmax(
        amax / kFp8E4M3ScaleDivisor, std::numeric_limits<float>::min());
    if (lid == 0) {
      reinterpret_cast<float*>(entry + kDsMlaScalesOffset)[part] = tile_scale;
    }

    const float fp8_max = vllm::fp8::quant_type_max_v<at::Float8_e4m3fn>;
    const float inv_scale = 1.f / tile_scale;
    uint8_t* __restrict__ dst = entry + part * kDsMlaTile + lid * kValsPerItem;
#pragma unroll
    for (int i = 0; i < kValsPerItem; ++i) {
      float x = vals[i] * inv_scale;
      x = sycl::fmax(-fp8_max, sycl::fmin(x, fp8_max));
      dst[i] = sycl::bit_cast<uint8_t>(static_cast<at::Float8_e4m3fn>(x));
    }
  }

 private:
  const scalar_t* __restrict__ kv_c_;         // [num_tokens, 512]
  const scalar_t* __restrict__ k_pe_;         // [num_tokens, 64]
  uint8_t* __restrict__ kv_cache_;            // [num_blocks, block_size, 656]
  const int64_t* __restrict__ slot_mapping_;  // [num_tokens]
  const int64_t block_stride_;
  const int64_t entry_stride_;
  const int64_t kv_c_stride_;
  const int64_t k_pe_stride_;
  const int block_size_;
};

// Gathers DSV3.2 packed entries out of the paged cache into a dense BF16
// workspace, one work-group per destination row. Requests occupy contiguous
// ranges of `dst` starting at their `workspace_starts` offset.
template <typename scalar_t, int THREADS>
class cp_gather_and_upconvert_fp8_kv_cache_kernel {
 public:
  cp_gather_and_upconvert_fp8_kv_cache_kernel(
      const uint8_t* __restrict__ src_cache,
      scalar_t* __restrict__ dst,
      const int32_t* __restrict__ block_table,
      const int32_t* __restrict__ workspace_starts,
      const int32_t* __restrict__ seq_starts,
      const int32_t num_reqs,
      const int32_t block_size,
      const int64_t block_table_stride,
      const int64_t cache_block_stride,
      const int64_t cache_entry_stride,
      const int64_t dst_entry_stride)
      : src_cache_(src_cache),
        dst_(dst),
        block_table_(block_table),
        workspace_starts_(workspace_starts),
        seq_starts_(seq_starts),
        num_reqs_(num_reqs),
        block_size_(block_size),
        block_table_stride_(block_table_stride),
        cache_block_stride_(cache_block_stride),
        cache_entry_stride_(cache_entry_stride),
        dst_entry_stride_(dst_entry_stride) {}

  void operator()(const sycl::nd_item<1>& item) const {
    const int32_t out_token = static_cast<int32_t>(item.get_group(0));

    int32_t req_id = 0;
    for (int32_t lo = 0, hi = num_reqs_ - 1; lo <= hi;) {
      const int32_t mid = (lo + hi) >> 1;
      if (workspace_starts_[mid] <= out_token) {
        req_id = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }

    const int32_t source_begin =
        seq_starts_ == nullptr ? 0 : seq_starts_[req_id];
    const int32_t src_token =
        source_begin + out_token - workspace_starts_[req_id];
    const int32_t physical_block =
        block_table_[req_id * block_table_stride_ + src_token / block_size_];

    const uint8_t* __restrict__ entry =
        src_cache_ + physical_block * cache_block_stride_ +
        (src_token % block_size_) * cache_entry_stride_;
    scalar_t* __restrict__ out = dst_ + out_token * dst_entry_stride_;
    const float* __restrict__ scales =
        reinterpret_cast<const float*>(entry + kDsMlaScalesOffset);

    const int lid = static_cast<int>(item.get_local_id(0));
    for (int i = lid; i < kDsMlaNopeDim; i += THREADS) {
      const auto fp8_val = sycl::bit_cast<at::Float8_e4m3fn>(entry[i]);
      out[i] = static_cast<scalar_t>(
          static_cast<float>(fp8_val) * scales[i / kDsMlaTile]);
    }
    const scalar_t* __restrict__ rope =
        reinterpret_cast<const scalar_t*>(entry + kDsMlaRopeOffset);
    for (int i = lid; i < kDsMlaPeDim; i += THREADS) {
      out[kDsMlaNopeDim + i] = rope[i];
    }
  }

 private:
  const uint8_t* __restrict__ src_cache_;    // [num_blocks, block_size, 656]
  scalar_t* __restrict__ dst_;               // [total_tokens, 576]
  const int32_t* __restrict__ block_table_;  // [num_reqs, max_blocks]
  const int32_t* __restrict__ workspace_starts_;  // [num_reqs]
  const int32_t* __restrict__ seq_starts_;        // optional [num_reqs]
  const int32_t num_reqs_;
  const int32_t block_size_;
  const int64_t block_table_stride_;
  const int64_t cache_block_stride_;
  const int64_t cache_entry_stride_;
  const int64_t dst_entry_stride_;
};

}  // namespace VLLM_QUANT_KERNEL_NS
}  // namespace vllm

// Only reshape_and_cache_flash has an Xe3p asm quant path and is routed through
// the runtime dispatcher (quant_dispatch.cpp). It is emitted under
// VLLM_QUANT_NS so the fallback build (_C) and the asm build
// (libquant_asm_xe_3.so) export distinct symbols. The remaining cache ops have
// no asm path: they stay in the global namespace and are compiled ONLY into _C
// (guarded out of the asm build to avoid duplicate global symbols when _C links
// libquant_asm_xe_3.so).

#ifndef VLLM_QUANT_ASM_BUILD
   // KV_T is the stored data type of kv-cache.
  // CACHE_T is the data type of key and value tensors.
  // KV_DTYPE is the real data type of kv-cache.
  #define CALL_RESHAPE_AND_CACHE(KV_T, CACHE_T, KV_DTYPE)        \
    vllm::xpu::sycl_kernel_submit(                               \
        queue,                                                   \
        sycl::nd_range<1>(grid * block, block),                  \
        vllm::reshape_and_cache_kernel<KV_T, CACHE_T, KV_DTYPE>( \
            reinterpret_cast<KV_T*>(key.data_ptr()),             \
            reinterpret_cast<KV_T*>(value.data_ptr()),           \
            reinterpret_cast<CACHE_T*>(key_cache.data_ptr()),    \
            reinterpret_cast<CACHE_T*>(value_cache.data_ptr()),  \
            slot_mapping.data_ptr<int64_t>(),                    \
            key_stride,                                          \
            value_stride,                                        \
            num_heads,                                           \
            head_size,                                           \
            block_size,                                          \
            x,                                                   \
            reinterpret_cast<const float*>(k_scale.data_ptr()),  \
            reinterpret_cast<const float*>(v_scale.data_ptr())));

void reshape_and_cache(
    torch::Tensor& key,
    torch::Tensor& value,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    torch::Tensor& slot_mapping,
    const std::string& kv_cache_dtype,
    torch::Tensor& k_scale,
    torch::Tensor& v_scale) {
  int num_tokens = slot_mapping.size(0);
  int num_heads = key.size(1);
  int head_size = key.size(2);
  int block_size = key_cache.size(3);
  int x = key_cache.size(4);

  int key_stride = key.stride(0);
  int value_stride = value.stride(0);

  sycl::range<1> grid(num_tokens);
  sycl::range<1> block(std::min(num_heads * head_size, 1024));
  const at::DeviceGuard device_guard(key.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  DISPATCH_BY_KV_CACHE_DTYPE(
      key.scalar_type(), kv_cache_dtype, CALL_RESHAPE_AND_CACHE);
}
#endif  // VLLM_QUANT_ASM_BUILD

// reshape_and_cache_flash: the only cache op with an Xe3p asm quant path.
// Emitted under VLLM_QUANT_NS in both the fallback (_C) and asm builds.
namespace VLLM_QUANT_NS {

#define CALL_RESHAPE_AND_CACHE_FLASH_STRIDED(KV_T, CACHE_T, KV_DTYPE)        \
  vllm::xpu::sycl_kernel_submit(                                             \
      queue,                                                                 \
      sycl::nd_range<1>(grid * block, block),                                \
      vllm::reshape_and_cache_flash_strided_kernel<KV_T, CACHE_T, KV_DTYPE>( \
          reinterpret_cast<KV_T*>(key.data_ptr()),                           \
          reinterpret_cast<KV_T*>(value.data_ptr()),                         \
          reinterpret_cast<CACHE_T*>(key_cache.data_ptr()),                  \
          reinterpret_cast<CACHE_T*>(value_cache.data_ptr()),                \
          slot_mapping.data_ptr<int64_t>(),                                  \
          block_stride,                                                      \
          page_stride,                                                       \
          head_stride,                                                       \
          key_stride,                                                        \
          value_stride,                                                      \
          num_heads,                                                         \
          head_size,                                                         \
          block_size,                                                        \
          reinterpret_cast<const float*>(k_scale.data_ptr()),                \
          reinterpret_cast<const float*>(v_scale.data_ptr())));

// KV_T is the stored data type of kv-cache.
// CACHE_T is the data type of key and value tensors.
// KV_DTYPE is the real data type of kv-cache.
#define CALL_RESHAPE_AND_CACHE_FLASH(KV_T, CACHE_T, KV_DTYPE)        \
  vllm::xpu::sycl_kernel_submit(                                     \
      queue,                                                         \
      sycl::nd_range<1>(grid * block, block),                        \
      vllm::reshape_and_cache_flash_kernel<KV_T, CACHE_T, KV_DTYPE>( \
          reinterpret_cast<KV_T*>(key.data_ptr()),                   \
          reinterpret_cast<KV_T*>(value.data_ptr()),                 \
          reinterpret_cast<CACHE_T*>(key_cache.data_ptr()),          \
          reinterpret_cast<CACHE_T*>(value_cache.data_ptr()),        \
          slot_mapping.data_ptr<int64_t>(),                          \
          block_stride,                                              \
          page_stride,                                               \
          key_stride,                                                \
          value_stride,                                              \
          num_heads,                                                 \
          head_size,                                                 \
          block_size,                                                \
          reinterpret_cast<const float*>(k_scale.data_ptr()),        \
          reinterpret_cast<const float*>(v_scale.data_ptr())));

void reshape_and_cache_flash(
    torch::Tensor& key,
    torch::Tensor& value,
    torch::Tensor& key_cache,
    torch::Tensor& value_cache,
    torch::Tensor& slot_mapping,
    const std::string& kv_cache_dtype,
    torch::Tensor& k_scale,
    torch::Tensor& v_scale) {
  int num_tokens = slot_mapping.size(0);
  int num_heads = key.size(1);
  int head_size = key.size(2);

  const at::DeviceGuard device_guard(key.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  // cache: [num_blocks, block_size, num_heads, head_size]
  // token-major strides: [B * N * D, N * D, D, 1]
  // head-major strides:  lbhnc  [2 * B * N * D, 2 * D, 2 * B * D, 1]
  //                      lb2hnc [2 * B * N * D, D, B * D, 1]
  //                      2lbhnc [B * N * D, D, B * D, 1]
  int block_size = key_cache.size(1);

  int64_t key_stride = key.stride(0);
  int64_t value_stride = value.stride(0);
  int64_t block_stride = key_cache.stride(0);
  int64_t page_stride = key_cache.stride(1);
  int64_t head_stride = key_cache.stride(2);
  bool is_strided_head = (head_stride != head_size);
  if (is_strided_head) {
    TORCH_CHECK(
        key_cache.strides() == value_cache.strides() &&
            key_cache.stride(3) == 1,
        "strided head layout requires key_cache and value_cache to share "
        "identical strides with contiguous head_size");
    const int vec_size = (key.element_size() == 2) ? 8 : 4;
    sycl::range<1> grid(num_tokens);
    sycl::range<1> block(
        std::max(1, std::min(head_size * num_heads / vec_size, 512)));

    DISPATCH_BY_KV_CACHE_DTYPE(
        key.scalar_type(),
        kv_cache_dtype,
        CALL_RESHAPE_AND_CACHE_FLASH_STRIDED);
  } else {
    sycl::range<1> grid(num_tokens);
    sycl::range<1> block(std::min(num_heads * head_size, 1024));

    TORCH_CHECK(key_cache.stride(0) == value_cache.stride(0));
    DISPATCH_BY_KV_CACHE_DTYPE(
        key.scalar_type(), kv_cache_dtype, CALL_RESHAPE_AND_CACHE_FLASH);
  }
}

}  // namespace VLLM_QUANT_NS

#ifndef VLLM_QUANT_ASM_BUILD

  // KV_T is the data type of key and value tensors.
  // CACHE_T is the stored data type of kv-cache.
  // KV_DTYPE is the real data type of kv-cache.
  #define CALL_CONCAT_AND_CACHE_MLA_IDX(KV_T, CACHE_T, KV_DTYPE, INDEX_T)    \
    vllm::xpu::sycl_kernel_submit(                                           \
        queue,                                                               \
        sycl::nd_range<1>(grid * block, block),                              \
        vllm::concat_and_cache_mla_kernel<KV_T, CACHE_T, KV_DTYPE, INDEX_T>( \
            reinterpret_cast<KV_T*>(kv_c.data_ptr()),                        \
            reinterpret_cast<KV_T*>(k_pe.data_ptr()),                        \
            reinterpret_cast<CACHE_T*>(kv_cache.data_ptr()),                 \
            slot_mapping.data_ptr<int64_t>(),                                \
            block_stride,                                                    \
            entry_stride,                                                    \
            kv_c_stride,                                                     \
            k_pe_stride,                                                     \
            kv_lora_rank,                                                    \
            pe_dim,                                                          \
            block_size,                                                      \
            reinterpret_cast<const float*>(scale.data_ptr()),                \
            skip_scale));

  #define CALL_CONCAT_AND_CACHE_MLA(KV_T, CACHE_T, KV_DTYPE)           \
    if (use_int32_index) {                                             \
      CALL_CONCAT_AND_CACHE_MLA_IDX(KV_T, CACHE_T, KV_DTYPE, int);     \
    } else {                                                           \
      CALL_CONCAT_AND_CACHE_MLA_IDX(KV_T, CACHE_T, KV_DTYPE, int64_t); \
    }

  #define CALL_CONCAT_AND_CACHE_DS_MLA(KV_T)                           \
    vllm::xpu::sycl_kernel_submit(                                     \
        queue,                                                         \
        sycl::nd_range<2>(grid * block, block),                        \
        vllm::concat_and_cache_ds_mla_kernel<KV_T, kDsMlaTileThreads>( \
            reinterpret_cast<const KV_T*>(kv_c.data_ptr()),            \
            reinterpret_cast<const KV_T*>(k_pe.data_ptr()),            \
            reinterpret_cast<uint8_t*>(kv_cache.data_ptr()),           \
            slot_mapping.data_ptr<int64_t>(),                          \
            block_stride,                                              \
            entry_stride,                                              \
            kv_c_stride,                                               \
            k_pe_stride,                                               \
            block_size));

void concat_and_cache_mla(
    torch::Tensor& kv_c,          // [num_tokens, kv_lora_rank]
    torch::Tensor& k_pe,          // [num_tokens, pe_dim]
    torch::Tensor& kv_cache,      // [num_blocks, block_size, (kv_lora_rank +
                                  // pe_dim)]
    torch::Tensor& slot_mapping,  // [num_tokens] or [num_actual_tokens]
    const std::string& kv_cache_dtype,
    torch::Tensor& scale,
    bool skip_scale) {
  // NOTE(woosuk): In vLLM V1, key.size(0) can be different from
  // slot_mapping.size(0) because of padding for CUDA graphs.
  // In vLLM V0, key.size(0) is always equal to slot_mapping.size(0) because
  // both include padding.
  // In vLLM V1, however, key.size(0) can be larger than slot_mapping.size(0)
  // since key includes padding for CUDA graphs, while slot_mapping does not.
  // In this case, slot_mapping.size(0) represents the actual number of tokens
  // before padding.
  // For compatibility with both cases, we use slot_mapping.size(0) as the
  // number of tokens.
  int num_tokens = slot_mapping.size(0);
  int kv_lora_rank = kv_c.size(1);
  int pe_dim = k_pe.size(1);
  int block_size = kv_cache.size(1);

  const bool is_ds_mla = kv_cache_dtype == "fp8_ds_mla";
  if (is_ds_mla) {
    TORCH_CHECK(
        kv_lora_rank == kDsMlaNopeDim,
        "kv_lora_rank must be 512 for fp8_ds_mla");
    TORCH_CHECK(pe_dim == kDsMlaPeDim, "pe_dim must be 64 for fp8_ds_mla");
    TORCH_CHECK(
        kv_cache.size(2) == kDsMlaEntryBytes / kv_cache.element_size(),
        "kv_cache.size(2) must be 656 bytes for fp8_ds_mla");
    TORCH_CHECK(
        kv_c.element_size() == 2,
        "kv_c.element_size() must be 2 for fp8_ds_mla");
    TORCH_CHECK(
        k_pe.scalar_type() == kv_c.scalar_type(),
        "k_pe and kv_c must have the same dtype for fp8_ds_mla");
    TORCH_CHECK(
        kv_cache.stride(2) == 1,
        "kv_cache entries must be contiguous for fp8_ds_mla");
  } else {
    TORCH_CHECK(kv_cache.size(2) == kv_lora_rank + pe_dim);
  }

  int64_t kv_c_stride = kv_c.stride(0);
  int64_t k_pe_stride = k_pe.stride(0);
  int64_t block_stride = kv_cache.stride(0);
  int64_t entry_stride = kv_cache.stride(1);

  const at::DeviceGuard device_guard(kv_c.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  if (is_ds_mla) {
    if (num_tokens == 0) {
      return;
    }
    // The kernel addresses kv_cache as bytes, whatever its element type.
    block_stride *= kv_cache.element_size();
    entry_stride *= kv_cache.element_size();
    constexpr int kDsMlaTileThreads = 32;
    sycl::range<2> grid(kDsMlaNumTiles + 1, num_tokens);
    sycl::range<2> block(kDsMlaTileThreads, 1);
    if (kv_c.scalar_type() == at::ScalarType::BFloat16) {
      CALL_CONCAT_AND_CACHE_DS_MLA(sycl::ext::oneapi::bfloat16);
    } else if (kv_c.scalar_type() == at::ScalarType::Half) {
      CALL_CONCAT_AND_CACHE_DS_MLA(sycl::half);
    } else {
      TORCH_CHECK(
          false, "Unsupported input type for fp8_ds_mla: ", kv_c.scalar_type());
    }
    return;
  }

  // Use 32-bit indexing unless an element offset may exceed INT32_MAX.
  auto max_offset = [](const torch::Tensor& t) {
    int64_t off = 0;
    for (int64_t d = 0; d < t.dim(); ++d) {
      off += std::max<int64_t>(t.size(d) - 1, 0) * t.stride(d);
    }
    return off;
  };
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  const bool use_int32_index = max_offset(kv_cache) <= kInt32Max &&
                               max_offset(kv_c) <= kInt32Max &&
                               max_offset(k_pe) <= kInt32Max;

  sycl::range<1> grid(num_tokens);
  sycl::range<1> block(std::min(kv_lora_rank, 1024));

  DISPATCH_BY_KV_CACHE_DTYPE(
      kv_c.scalar_type(), kv_cache_dtype, CALL_CONCAT_AND_CACHE_MLA);
}

  #define CALL_CP_GATHER_AND_UPCONVERT_FP8_KV_CACHE(DST_T)          \
    vllm::xpu::sycl_kernel_submit(                                  \
        queue,                                                      \
        sycl::nd_range<1>(grid * block, block),                     \
        vllm::cp_gather_and_upconvert_fp8_kv_cache_kernel<          \
            DST_T,                                                  \
            kUpconvertThreads>(                                     \
            reinterpret_cast<const uint8_t*>(src_cache.data_ptr()), \
            reinterpret_cast<DST_T*>(dst.data_ptr()),               \
            block_table.data_ptr<int32_t>(),                        \
            workspace_starts.data_ptr<int32_t>(),                   \
            seq_starts_ptr,                                         \
            static_cast<int32_t>(batch_size),                       \
            block_size,                                             \
            block_table_stride,                                     \
            cache_block_stride,                                     \
            cache_entry_stride,                                     \
            dst_entry_stride));

void cp_gather_and_upconvert_fp8_kv_cache(
    torch::Tensor const& src_cache,         // [num_blocks, block_size, 656]
    torch::Tensor const& dst,               // [total_tokens, 576]
    torch::Tensor const& block_table,       // [batch_size, max_blocks]
    torch::Tensor const& workspace_starts,  // [batch_size]
    int64_t batch_size,
    std::optional<torch::Tensor> seq_starts,
    std::optional<torch::Tensor> host_cache,
    std::optional<torch::Tensor> host_row_ids,
    std::optional<torch::Tensor> device_row_ids) {
  // Host-staged gather of non-resident KV rows is CUDA-only; the XPU kernel
  // reads exclusively from the device-resident src_cache.
  TORCH_CHECK(
      !host_cache.has_value() && !host_row_ids.has_value() &&
          !device_row_ids.has_value(),
      "cp_gather_and_upconvert_fp8_kv_cache on XPU does not support host "
      "offload (host_cache/host_row_ids/device_row_ids); all KV rows must be "
      "device-resident.");
  const int32_t total_tokens = static_cast<int32_t>(dst.size(0));
  if (total_tokens == 0 || batch_size == 0) {
    return;
  }

  TORCH_CHECK(
      block_table.scalar_type() == at::ScalarType::Int,
      "block_table must be int32");
  TORCH_CHECK(
      workspace_starts.scalar_type() == at::ScalarType::Int,
      "workspace_starts must be int32");
  TORCH_CHECK(
      dst.scalar_type() == at::ScalarType::BFloat16, "dst must be bfloat16");
  TORCH_CHECK(
      dst.size(1) == kDsMlaNopeDim + kDsMlaPeDim,
      "dst head_dim must be 576 for MLA");
  TORCH_CHECK(
      src_cache.element_size() == 1 && src_cache.size(2) == kDsMlaEntryBytes,
      "src_cache must be a byte tensor with 656-byte entries");
  TORCH_CHECK(
      src_cache.device() == dst.device() &&
          src_cache.device() == block_table.device() &&
          src_cache.device() == workspace_starts.device(),
      "src_cache, dst, block_table and workspace_starts must share a device");

  const int32_t* seq_starts_ptr = nullptr;
  if (seq_starts.has_value()) {
    TORCH_CHECK(
        seq_starts.value().scalar_type() == at::ScalarType::Int,
        "seq_starts must be int32");
    TORCH_CHECK(
        seq_starts.value().device() == src_cache.device(),
        "src_cache and seq_starts must be on the same device");
    seq_starts_ptr = seq_starts.value().data_ptr<int32_t>();
  }

  const int32_t block_size = static_cast<int32_t>(src_cache.size(1));
  const int64_t block_table_stride = block_table.stride(0);
  const int64_t cache_block_stride = src_cache.stride(0);
  const int64_t cache_entry_stride = src_cache.stride(1);
  const int64_t dst_entry_stride = dst.stride(0);

  constexpr int kUpconvertThreads = 64;
  sycl::range<1> grid(total_tokens);
  sycl::range<1> block(kUpconvertThreads);
  const at::DeviceGuard device_guard(src_cache.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  CALL_CP_GATHER_AND_UPCONVERT_FP8_KV_CACHE(sycl::ext::oneapi::bfloat16);
}

void dequantize_and_gather_k_cache(
    torch::Tensor& out,
    torch::Tensor const& k_cache,
    torch::Tensor const& seq_lens,
    const std::optional<torch::Tensor>& gather_lens,
    torch::Tensor const& block_table,
    int64_t block_size,
    int64_t offset,
    int64_t bytes_per_token) {
  using V4Kernel = vllm::dequantize_and_gather_k_cache_kernel;
  using V41Kernel = vllm::dequantize_and_gather_k_mxfp8_cache_kernel;
  constexpr int64_t kV4BytesPerToken =
      V4Kernel::kTokenDataBytes + V4Kernel::kTokenScaleBytes;
  constexpr int64_t kV41BytesPerToken =
      V41Kernel::kTokenDataBytes + V41Kernel::kTokenScaleBytes;

  // bytes_per_token == -1 (the default) means "auto-detect": V4 and V4.1
  // MXFP8 k_cache records are the only two layouts this op understands, and
  // they are indistinguishable from out/head_dim alone (both report
  // kHeadDim == 512). Each record size is an exact multiple of the kernel's
  // cache_vec_bytes alignment (8 bytes), so a k_cache row is never padded and
  // k_cache.size(1) / block_size recovers the exact per-token byte width.
  // Callers may still pass bytes_per_token explicitly to force a layout or to
  // fail fast on a malformed k_cache shape.
  if (bytes_per_token == -1) {
    TORCH_CHECK(
        block_size > 0 && k_cache.size(1) % block_size == 0,
        "cannot auto-detect bytes_per_token: k_cache block bytes (",
        k_cache.size(1),
        ") is not an exact multiple of block_size (",
        block_size,
        "); pass bytes_per_token explicitly");
    bytes_per_token = k_cache.size(1) / block_size;
  }
  TORCH_CHECK(
      bytes_per_token == kV4BytesPerToken ||
          bytes_per_token == kV41BytesPerToken,
      "bytes_per_token must be 584 (V4) or 528 (V4.1), got ",
      bytes_per_token);
  const bool is_v41 = bytes_per_token == kV41BytesPerToken;
  CHECK_DEVICE(out);
  CHECK_CONTIGUOUS(seq_lens);
  if (gather_lens.has_value()) {
    CHECK_CONTIGUOUS(gather_lens.value());
  }

  TORCH_CHECK(
      out.scalar_type() == at::ScalarType::BFloat16, "out must be bfloat16");
  TORCH_CHECK(
      k_cache.scalar_type() == at::ScalarType::Byte, "k_cache must be uint8");
  TORCH_CHECK(
      seq_lens.scalar_type() == at::ScalarType::Int, "seq_lens must be int32");
  TORCH_CHECK(
      block_table.scalar_type() == at::ScalarType::Int,
      "block_table must be int32");
  if (gather_lens.has_value()) {
    TORCH_CHECK(
        gather_lens.value().scalar_type() == at::ScalarType::Int,
        "gather_lens must be int32");
  }

  TORCH_CHECK(out.dim() == 3, "out must be [batch, tokens, head_dim]");
  TORCH_CHECK(k_cache.dim() == 2, "k_cache must be [num_blocks, block_bytes]");
  TORCH_CHECK(seq_lens.dim() == 1, "seq_lens must be 1D");
  TORCH_CHECK(block_table.dim() == 2, "block_table must be 2D");
  if (gather_lens.has_value()) {
    TORCH_CHECK(gather_lens.value().dim() == 1, "gather_lens must be 1D");
    TORCH_CHECK(
        gather_lens.value().size(0) == seq_lens.size(0),
        "gather_lens batch must match seq_lens");
  }

  TORCH_CHECK(
      out.device() == k_cache.device(),
      "out and k_cache must be on the same device");
  TORCH_CHECK(
      out.device() == seq_lens.device(),
      "out and seq_lens must be on the same device");
  TORCH_CHECK(
      out.device() == block_table.device(),
      "out and block_table must be on the same device");
  if (gather_lens.has_value()) {
    TORCH_CHECK(
        out.device() == gather_lens.value().device(),
        "out and gather_lens must be on the same device");
  }

  TORCH_CHECK(out.size(0) == seq_lens.size(0), "out batch must match seq_lens");
  TORCH_CHECK(
      block_table.size(0) == seq_lens.size(0),
      "block_table batch must match seq_lens");
  constexpr int64_t head_dim =
      vllm::dequantize_and_gather_k_cache_kernel::kHeadDim;
  TORCH_CHECK(out.size(2) == head_dim, "out head dim must be ", head_dim);
  TORCH_CHECK(block_size > 0, "block_size must be > 0");
  TORCH_CHECK(offset >= 0, "offset must be >= 0");
  TORCH_CHECK(offset < out.size(1), "offset must be < out token dimension");
  TORCH_CHECK(
      block_table.size(1) > 0,
      "block_table must have at least one block per sequence");

  const int64_t min_block_bytes = block_size * bytes_per_token;
  TORCH_CHECK(
      k_cache.stride(1) == 1,
      "k_cache must be byte-addressable contiguous on the last dimension");
  TORCH_CHECK(
      block_table.stride(1) == 1,
      "block_table last dim must be contiguous (stride==1)");
  TORCH_CHECK(
      k_cache.size(1) >= min_block_bytes,
      "k_cache block_bytes is too small for DeepseekV4 layout. required >= ",
      min_block_bytes,
      ", got ",
      k_cache.size(1));

  // The kernel dequantizes with kVecSize-wide loads from k_cache and
  // kVecSize-wide stores into out, so both must stay naturally aligned for
  // every token row.
  constexpr int64_t vec_size =
      vllm::dequantize_and_gather_k_cache_kernel::kVecSize;
  constexpr int64_t cache_vec_bytes = vec_size * sizeof(uint8_t);
  constexpr int64_t out_vec_bytes = vec_size * sizeof(at::BFloat16);
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % cache_vec_bytes == 0 &&
          k_cache.stride(0) % cache_vec_bytes == 0,
      "k_cache must be ",
      cache_vec_bytes,
      "-byte aligned with a row stride that is a multiple of ",
      cache_vec_bytes,
      " bytes");
  TORCH_CHECK(
      reinterpret_cast<uintptr_t>(out.data_ptr()) % out_vec_bytes == 0 &&
          out.stride(0) % vec_size == 0 && out.stride(1) % vec_size == 0,
      "out must be ",
      out_vec_bytes,
      "-byte aligned with strides that are multiples of ",
      vec_size,
      " elements");
  TORCH_CHECK(
      out.stride(2) == 1, "out must be contiguous in the head dimension");

  const int64_t num_reqs = seq_lens.size(0);
  if (num_reqs == 0) return;
  const int64_t max_token_hint =
      std::min<int64_t>(block_table.size(1) * block_size, out.size(1) - offset);
  constexpr int rows_per_group =
      vllm::dequantize_and_gather_k_cache_kernel::kRowsPerGroup;
  constexpr int subgroup_size =
      vllm::dequantize_and_gather_k_cache_kernel::kSubgroupSize;
  const int64_t row_tiles =
      (max_token_hint + rows_per_group - 1) / rows_per_group;

  const int32_t block_size_i32 = static_cast<int32_t>(block_size);
  const int32_t offset_i32 = static_cast<int32_t>(offset);
  const int32_t* gather_lens_ptr = gather_lens.has_value()
                                       ? gather_lens.value().data_ptr<int32_t>()
                                       : nullptr;
  const int64_t out_stride0 = out.stride(0);
  const int64_t out_stride1 = out.stride(1);
  const int64_t cache_block_stride = k_cache.stride(0);
  const int64_t block_table_stride = block_table.stride(0);

  sycl::range<2> grid(row_tiles, num_reqs);
  sycl::range<2> block(rows_per_group, subgroup_size);
  const at::DeviceGuard device_guard(out.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  auto submit = [&]<typename Kernel>() {
    vllm::xpu::sycl_kernel_submit(
        queue,
        sycl::nd_range<2>(grid * block, block),
        Kernel(
            out.data_ptr<at::BFloat16>(),
            k_cache.data_ptr<uint8_t>(),
            seq_lens.data_ptr<int32_t>(),
            gather_lens_ptr,
            block_table.data_ptr<int32_t>(),
            out_stride0,
            out_stride1,
            cache_block_stride,
            block_table_stride,
            block_size_i32,
            offset_i32,
            static_cast<int32_t>(max_token_hint)));
  };
  if (is_v41) {
    submit.template operator()<V41Kernel>();
  } else {
    submit.template operator()<V4Kernel>();
  }
}

  // Macro to dispatch the kernel based on the data type.
  #define CALL_GATHER_CACHE(CPY_DTYPE)                          \
    vllm::xpu::sycl_kernel_submit(                              \
        queue,                                                  \
        sycl::nd_range<2>(grid * block, block),                 \
        vllm::gather_cache_kernel<CPY_DTYPE>(                   \
            reinterpret_cast<CPY_DTYPE*>(src_cache.data_ptr()), \
            reinterpret_cast<CPY_DTYPE*>(dst.data_ptr()),       \
            block_table.data_ptr<int32_t>(),                    \
            cu_seq_lens.data_ptr<int32_t>(),                    \
            block_size,                                         \
            entry_size,                                         \
            block_table_stride,                                 \
            cache_block_stride,                                 \
            cache_entry_stride,                                 \
            dst_entry_stride,                                   \
            seq_starts_ptr));

// Gather sequences from the cache into the destination tensor.
//  - cu_seq_lens contains the cumulative sequence lengths for each batch
//  - block_table contains the cache block indices for each sequence
//  - Optionally, seq_starts (if provided) offsets the starting block index by
//  (seq_starts[bid] / page_size)
void gather_cache(
    torch::Tensor const& src_cache,    // [NUM_BLOCKS, BLOCK_SIZE, ENTRIES...]
    torch::Tensor const& dst,          // [TOT_TOKENS, ENTRIES...]
    torch::Tensor const& block_table,  // [BATCH, BLOCK_INDICES]
    torch::Tensor const& cu_seq_lens,  // [BATCH+1]
    int64_t batch_size,
    std::optional<torch::Tensor> seq_starts = std::nullopt) {
  const at::DeviceGuard device_guard(src_cache.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  int32_t block_size = src_cache.size(1);
  int32_t entry_size = src_cache.flatten(2, -1).size(2);

  TORCH_CHECK(block_table.dtype() == at::kInt, "block_table must be int32");
  TORCH_CHECK(cu_seq_lens.dtype() == at::kInt, "cu_seq_lens must be int32");
  if (seq_starts.has_value()) {
    TORCH_CHECK(
        seq_starts.value().dtype() == at::kInt, "seq_starts must be int32");
  }

  TORCH_CHECK(
      src_cache.device() == dst.device(),
      "src_cache and dst must be on the same device");
  TORCH_CHECK(
      src_cache.device() == block_table.device(),
      "src_cache and block_table must be on the same device");
  TORCH_CHECK(
      src_cache.device() == cu_seq_lens.device(),
      "src_cache and cu_seq_lens must be on the same device");
  if (seq_starts.has_value()) {
    TORCH_CHECK(
        src_cache.device() == seq_starts.value().device(),
        "src_cache and seq_starts must be on the same device");
  }

  int64_t block_table_stride = block_table.stride(0);
  int64_t cache_block_stride = src_cache.stride(0);
  int64_t cache_entry_stride = src_cache.stride(1);
  int64_t dst_entry_stride = dst.stride(0);

  // Decide on the number of splits based on the batch size.
  int num_splits = batch_size > 128 ? 2 : batch_size > 64 ? 4 : 16;
  sycl::range<2> grid(num_splits, batch_size);
  sycl::range<2> block(1, 1024);

  TORCH_CHECK(
      src_cache.dtype() == dst.dtype(),
      "src_cache and dst must have the same dtype");

  const int dtype_bits = src_cache.element_size() * 8;
  const int32_t* seq_starts_ptr =
      seq_starts.has_value() ? seq_starts.value().data_ptr<int32_t>() : nullptr;

  if (dtype_bits == 32) {
    CALL_GATHER_CACHE(uint32_t);
  } else if (dtype_bits == 16) {
    CALL_GATHER_CACHE(uint16_t);
  } else if (dtype_bits == 8) {
    CALL_GATHER_CACHE(uint8_t);
  } else {
    TORCH_CHECK(false, "Unsupported data type width: ", dtype_bits);
  }
}

namespace vllm {

struct CpGatherPageTask {
  int32_t req_id;
  int32_t logical_block;
  int32_t page_token_begin;
  int32_t page_token_end;
  int32_t output_token_begin;
  int32_t physical_block;
  bool has_task;
};

inline bool map_cp_gather_page_task(
    int32_t task,
    const int32_t* output_starts,
    int32_t num_reqs,
    int32_t total_tokens,
    int32_t block_size,
    const int32_t* seq_starts,
    CpGatherPageTask& page) {
  int32_t relative_page = task;
  for (int32_t req_id = 0; req_id < num_reqs; ++req_id) {
    const int32_t output_begin = sycl::min(output_starts[req_id], total_tokens);
    const int32_t output_end =
        sycl::min(output_starts[req_id + 1], total_tokens);
    const int32_t seq_len = sycl::max(output_end - output_begin, 0);
    if (seq_len == 0) continue;
    const int32_t source_begin = seq_starts ? seq_starts[req_id] : 0;
    const int32_t first_block = source_begin / block_size;
    const int32_t num_pages =
        (source_begin + seq_len + block_size - 1) / block_size - first_block;
    if (relative_page < num_pages) {
      page.req_id = req_id;
      page.logical_block = first_block + relative_page;
      const int32_t page_begin = page.logical_block * block_size;
      const int32_t copy_begin = sycl::max(source_begin, page_begin);
      const int32_t copy_end =
          sycl::min(source_begin + seq_len, page_begin + block_size);
      page.page_token_begin = copy_begin - page_begin;
      page.page_token_end = copy_end - page_begin;
      page.output_token_begin = output_begin + copy_begin - source_begin;
      return true;
    }
    relative_page -= num_pages;
  }
  return false;
}

struct CpGatherCacheParams {
  const uint8_t* src;
  uint8_t* dst;
  const int32_t* block_table;
  const int32_t* cu_seq_lens;
  const int32_t* seq_starts;
  int32_t num_reqs;
  int32_t total_tokens;
  int32_t block_size;
  int64_t entry_size_bytes;
  int64_t block_table_stride;
  int64_t block_table_col_stride;
  int64_t cache_block_stride;
  int64_t cache_entry_stride;
  int64_t dst_entry_stride;
};

template <bool contiguous_entries, bool vectorized>
class CpGatherCachePage : public xpu::SyclKernelConfigConvention {
 public:
  explicit CpGatherCachePage(CpGatherCacheParams params) : params_(params) {}

  void sycl_ker_config_convention(sycl::handler& cgh) {
    page_ = sycl::local_accessor<CpGatherPageTask, 1>(1, cgh);
  }

  void operator()(sycl::nd_item<1> item) const {
    constexpr int32_t threads = 256;
    constexpr int32_t threads_per_token = 32;
    constexpr int32_t tokens_per_group = threads / threads_per_token;
    const int32_t tid = item.get_local_id(0);
    const auto& p = params_;
    if (tid == 0) {
      CpGatherPageTask task{};
      task.has_task = map_cp_gather_page_task(
          item.get_group(0),
          p.cu_seq_lens,
          p.num_reqs,
          p.total_tokens,
          p.block_size,
          p.seq_starts,
          task);
      if (task.has_task) {
        task.physical_block =
            p.block_table
                [task.req_id * p.block_table_stride +
                 task.logical_block * p.block_table_col_stride];
      }
      page_[0] = task;
    }
    item.barrier(sycl::access::fence_space::local_space);
    const CpGatherPageTask page = page_[0];
    if (!page.has_task) return;

    if constexpr (contiguous_entries) {
      const int64_t src_offset = page.physical_block * p.cache_block_stride +
                                 page.page_token_begin * p.entry_size_bytes;
      const int64_t dst_offset = page.output_token_begin * p.entry_size_bytes;
      const int64_t copy_bytes =
          (page.page_token_end - page.page_token_begin) * p.entry_size_bytes;
      if constexpr (vectorized) {
        const auto* src =
            reinterpret_cast<const sycl::int4*>(p.src + src_offset);
        auto* dst = reinterpret_cast<sycl::int4*>(p.dst + dst_offset);
        const int64_t num_vectors = copy_bytes / sizeof(sycl::int4);
        int64_t idx = tid;
        for (; idx + threads < num_vectors; idx += 2 * threads) {
          const sycl::int4 first = src[idx];
          const sycl::int4 second = src[idx + threads];
          dst[idx] = first;
          dst[idx + threads] = second;
        }
        for (; idx < num_vectors; idx += threads) {
          dst[idx] = src[idx];
        }
      } else {
        for (int64_t idx = tid; idx < copy_bytes; idx += threads) {
          p.dst[dst_offset + idx] = p.src[src_offset + idx];
        }
      }
    } else {
      const int32_t token_group = tid / threads_per_token;
      const int32_t lane = tid % threads_per_token;
      for (int32_t token = page.page_token_begin + token_group;
           token < page.page_token_end;
           token += tokens_per_group) {
        const int64_t output_token =
            page.output_token_begin + token - page.page_token_begin;
        const auto* src = p.src + page.physical_block * p.cache_block_stride +
                          token * p.cache_entry_stride;
        auto* dst = p.dst + output_token * p.dst_entry_stride;
        if constexpr (vectorized) {
          const auto* src_vec = reinterpret_cast<const sycl::int4*>(src);
          auto* dst_vec = reinterpret_cast<sycl::int4*>(dst);
          const int64_t num_vectors = p.entry_size_bytes / sizeof(sycl::int4);
          for (int64_t idx = lane; idx < num_vectors;
               idx += threads_per_token) {
            dst_vec[idx] = src_vec[idx];
          }
        } else {
          for (int64_t idx = lane; idx < p.entry_size_bytes;
               idx += threads_per_token) {
            dst[idx] = src[idx];
          }
        }
      }
    }
  }

 private:
  CpGatherCacheParams params_;
  sycl::local_accessor<CpGatherPageTask, 1> page_;
};

}  // namespace vllm

template <bool contiguous_entries, bool vectorized>
void launch_cp_gather_cache(const vllm::CpGatherCacheParams& params) {
  constexpr int threads = 256;
  const int64_t groups =
      (int64_t(params.total_tokens) + params.block_size - 1) /
          params.block_size +
      2 * int64_t(params.num_reqs);
  auto& queue = vllm::xpu::vllmGetQueue();
  vllm::xpu::sycl_kernel_submit(
      queue,
      sycl::nd_range<1>(groups * threads, threads),
      vllm::CpGatherCachePage<contiguous_entries, vectorized>(params));
}

void cp_gather_cache(
    torch::Tensor const& src_cache,
    torch::Tensor const& dst,
    torch::Tensor const& block_table,
    torch::Tensor const& cu_seq_lens,
    int64_t batch_size,
    std::optional<torch::Tensor> seq_starts) {
  const at::DeviceGuard device_guard(src_cache.device());
  TORCH_CHECK(
      src_cache.dim() >= 3 && dst.dim() >= 2,
      "Cache and destination require token and entry dimensions");
  TORCH_CHECK(
      block_table.dim() == 2 && cu_seq_lens.dim() == 1,
      "block_table must be 2D and cu_seq_lens must be 1D");
  TORCH_CHECK(
      batch_size >= 0 && batch_size == cu_seq_lens.numel() - 1 &&
          block_table.size(0) >= batch_size,
      "batch_size must match cache gather metadata");
  TORCH_CHECK(
      src_cache.device() == dst.device() &&
          src_cache.device() == block_table.device() &&
          src_cache.device() == cu_seq_lens.device(),
      "Cache gather tensors must be on the same device");
  TORCH_CHECK(
      block_table.scalar_type() == at::kInt &&
          cu_seq_lens.scalar_type() == at::kInt && cu_seq_lens.is_contiguous(),
      "Metadata must be int32; cu_seq_lens must be contiguous");
  if (seq_starts) {
    TORCH_CHECK(
        seq_starts->device() == src_cache.device() &&
            seq_starts->scalar_type() == at::kInt && seq_starts->dim() == 1 &&
            seq_starts->numel() >= batch_size && seq_starts->is_contiguous(),
        "seq_starts must be contiguous int32 on the cache device");
  }
  TORCH_CHECK(
      src_cache.scalar_type() == dst.scalar_type(),
      "Cache and destination must have matching dtypes");
  int64_t entry_size = 1;
  for (int64_t dim = src_cache.dim() - 1; dim >= 2; --dim) {
    TORCH_CHECK(
        src_cache.stride(dim) == entry_size,
        "Cache entry dimensions must be contiguous");
    entry_size *= src_cache.size(dim);
  }
  int64_t dst_entry_size = 1;
  for (int64_t dim = dst.dim() - 1; dim >= 1; --dim) {
    TORCH_CHECK(
        dst.stride(dim) == dst_entry_size,
        "Destination entry dimensions must be contiguous");
    dst_entry_size *= dst.size(dim);
  }
  TORCH_CHECK(entry_size == dst_entry_size, "Cache entry sizes must match");
  TORCH_CHECK(
      src_cache.size(0) > 0 && src_cache.size(1) > 0,
      "Cache block dimensions must be positive");
  TORCH_CHECK(
      src_cache.element_size() == 1 || src_cache.element_size() == 2 ||
          src_cache.element_size() == 4,
      "Cache gather supports 8/16/32-bit entries");
  if (dst.size(0) == 0) return;
  const int64_t element_size = src_cache.element_size();
  const vllm::CpGatherCacheParams params{
      reinterpret_cast<const uint8_t*>(src_cache.data_ptr()),
      reinterpret_cast<uint8_t*>(dst.data_ptr()),
      block_table.data_ptr<int32_t>(),
      cu_seq_lens.data_ptr<int32_t>(),
      seq_starts ? seq_starts->data_ptr<int32_t>() : nullptr,
      static_cast<int32_t>(batch_size),
      static_cast<int32_t>(dst.size(0)),
      static_cast<int32_t>(src_cache.size(1)),
      entry_size * element_size,
      block_table.stride(0),
      block_table.stride(1),
      src_cache.stride(0) * element_size,
      src_cache.stride(1) * element_size,
      dst.stride(0) * element_size};
  constexpr auto alignment = alignof(sycl::int4);
  const bool vectorized =
      reinterpret_cast<std::uintptr_t>(params.src) % alignment == 0 &&
      reinterpret_cast<std::uintptr_t>(params.dst) % alignment == 0 &&
      params.entry_size_bytes % alignment == 0 &&
      params.cache_block_stride % alignment == 0 &&
      params.cache_entry_stride % alignment == 0 &&
      params.dst_entry_stride % alignment == 0;
  const bool contiguous_entries =
      params.cache_entry_stride == params.entry_size_bytes &&
      params.dst_entry_stride == params.entry_size_bytes;
  if (contiguous_entries && vectorized)
    launch_cp_gather_cache<true, true>(params);
  else if (contiguous_entries)
    launch_cp_gather_cache<true, false>(params);
  else if (vectorized)
    launch_cp_gather_cache<false, true>(params);
  else
    launch_cp_gather_cache<false, false>(params);
}

  // Macro to dispatch the gather_and_maybe_dequant_cache kernel.
  // SCALAR_T is the data type of the destination tensor.
  // CACHE_T is the stored data type of kv-cache.
  // KV_DTYPE is the real data type of kv-cache.
  #define CALL_GATHER_AND_MAYBE_DEQUANT_CACHE(SCALAR_T, CACHE_T, KV_DTYPE) \
    vllm::xpu::sycl_kernel_submit(                                         \
        queue,                                                             \
        sycl::nd_range<1>(grid * block, block),                            \
        vllm::gather_and_maybe_dequant_cache_kernel<                       \
            SCALAR_T,                                                      \
            CACHE_T,                                                       \
            KV_DTYPE>(                                                     \
            reinterpret_cast<CACHE_T*>(src_cache.data_ptr()),              \
            reinterpret_cast<SCALAR_T*>(dst.data_ptr()),                   \
            block_table.data_ptr<int32_t>(),                               \
            cu_seq_lens.data_ptr<int32_t>(),                               \
            token_to_seq.data_ptr<int32_t>(),                              \
            num_tokens_i32,                                                \
            block_size,                                                    \
            entry_size,                                                    \
            block_table_stride,                                            \
            cache_block_stride,                                            \
            cache_entry_stride,                                            \
            dst_entry_stride,                                              \
            reinterpret_cast<const float*>(scale.data_ptr()),              \
            seq_starts_ptr));

// Gather sequences from the cache into the destination tensor, with
// optional FP8 dequantization.
//  - cu_seq_lens contains the cumulative sequence lengths for each batch
//  - block_table contains the cache block indices for each sequence
//  - token_to_seq contains the back mapping from token_id to batch_id
//  - Optionally, seq_starts (if provided) offsets the starting block index by
//  seq_starts[bid]
void gather_and_maybe_dequant_cache(
    torch::Tensor const& src_cache,     // [NUM_BLOCKS, BLOCK_SIZE, ENTRIES...]
    torch::Tensor const& dst,           // [TOT_TOKENS, ENTRIES...]
    torch::Tensor const& block_table,   // [BATCH, BLOCK_INDICES]
    torch::Tensor const& cu_seq_lens,   // [BATCH+1]
    torch::Tensor const& token_to_seq,  // [MAX_TOKEN_ACROSS_CHUNKS]
    int64_t num_tokens,
    const std::string& kv_cache_dtype,
    torch::Tensor const& scale,
    std::optional<torch::Tensor> seq_starts) {
  const at::DeviceGuard device_guard(src_cache.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  int32_t block_size = src_cache.size(1);
  int32_t entry_size = dst.size(-1);

  TORCH_CHECK(block_table.dtype() == at::kInt, "block_table must be int32");
  TORCH_CHECK(cu_seq_lens.dtype() == at::kInt, "cu_seq_lens must be int32");
  TORCH_CHECK(token_to_seq.dtype() == at::kInt, "token_to_seq must be int32");
  if (seq_starts.has_value()) {
    TORCH_CHECK(
        seq_starts.value().dtype() == at::kInt, "seq_starts must be int32");
  }

  TORCH_CHECK(
      src_cache.device() == dst.device(),
      "src_cache and dst must be on the same device");
  TORCH_CHECK(
      src_cache.device() == block_table.device(),
      "src_cache and block_table must be on the same device");
  TORCH_CHECK(
      src_cache.device() == cu_seq_lens.device(),
      "src_cache and cu_seq_lens must be on the same device");
  TORCH_CHECK(
      src_cache.device() == token_to_seq.device(),
      "src_cache and token_to_seq must be on the same device");
  if (seq_starts.has_value()) {
    TORCH_CHECK(
        src_cache.device() == seq_starts.value().device(),
        "src_cache and seq_starts must be on the same device");
  }

  int64_t block_table_stride = block_table.stride(0);
  int64_t cache_block_stride = src_cache.stride(0);
  int64_t cache_entry_stride = src_cache.stride(1);
  int64_t dst_entry_stride = dst.stride(0);

  constexpr int32_t thread_block_size = 64;
  int32_t num_tokens_i32 = static_cast<int32_t>(num_tokens);
  sycl::range<1> grid(num_tokens_i32);
  sycl::range<1> block(thread_block_size);

  const int32_t* seq_starts_ptr =
      seq_starts.has_value() ? seq_starts.value().data_ptr<int32_t>() : nullptr;

  DISPATCH_BY_KV_CACHE_DTYPE(
      dst.scalar_type(), kv_cache_dtype, CALL_GATHER_AND_MAYBE_DEQUANT_CACHE);
}

/**
 * @brief Swaps data blocks between source and destination tensors for KV cache
 * offloading.
 *
 * Typically used to move blocks between GPU HBM and host memory (CPU DRAM) or
 * between different memory tiers without full tensor copies. Supports
 * XPU-to-XPU, XPU-to-CPU, and CPU-to-XPU transfers using asynchronous memory
 * operations.
 *
 * @param src                  Source tensor containing KV cache blocks to be
 * moved
 * @param dst                  Destination tensor to receive the swapped blocks
 * @param block_size_in_bytes  Size of each KV cache block in bytes
 * @param block_map            Mapping tensor of shape [num_pairs, 2] where each
 * row contains [src_block_idx, dst_block_idx] pairs defining which blocks to
 * swap and their destination locations. Must be a contiguous CPU tensor with
 * int64 dtype.
 *
 * @throws std::runtime_error  If device combination is invalid, tensors are not
 * on expected devices, or block_map has wrong shape/dtype
 *
 * @note The block_map tensor must reside on CPU and be contiguous. For pinned
 * (page-locked) host memory, the host context (hctx) is extracted to enable
 * faster DMA transfers. This function initiates async copies; synchronization
 * must be handled externally.
 */
void swap_blocks(
    at::Tensor& src,
    at::Tensor& dst,
    int64_t block_size_in_bytes,
    const torch::Tensor& block_map  // [num_pairs, 2]
) {
  at::Device src_device = src.device();
  at::Device dst_device = dst.device();

  const at::OptionalDeviceGuard device_guard(
      src_device.is_xpu()
          ? src_device
          : (dst_device.is_xpu() ? dst_device : at::Device(at::kCPU)));

  vllm::xpu::xpuMemcpyKind cpy_kind;
  if (src_device.is_xpu() && dst_device.is_xpu()) {
    TORCH_CHECK(
        src_device.index() == dst_device.index(),
        "src and dst must be on the same XPU");
    cpy_kind = vllm::xpu::xpuMemcpyKind::DeviceToDevice;
  } else if (src_device.is_xpu() && dst_device.is_cpu()) {
    cpy_kind = vllm::xpu::xpuMemcpyKind::DeviceToHost;
  } else if (src_device.is_cpu() && dst_device.is_xpu()) {
    cpy_kind = vllm::xpu::xpuMemcpyKind::HostToDevice;
  } else {
    TORCH_CHECK(false, "Invalid device combination");
  }

  TORCH_CHECK(block_map.device().is_cpu(), "block_map must be on CPU");
  TORCH_CHECK(
      block_map.scalar_type() == at::kLong,
      "block_map must have dtype int64 (Long)");
  TORCH_CHECK(
      block_map.dim() == 2,
      "block_map must be a 2D tensor of shape (N, 2); got dim() = ",
      block_map.dim());
  TORCH_CHECK(
      block_map.size(1) == 2,
      "block_map must have shape (N, 2); got size(1) = ",
      block_map.size(1));
  TORCH_CHECK(
      block_map.is_contiguous(),
      "block_map must be contiguous to be indexed as a flat (N, 2) array");
  TORCH_CHECK(
      block_size_in_bytes > 0,
      "block_size_in_bytes must be positive; got ",
      block_size_in_bytes);

  char* src_ptr = static_cast<char*>(src.data_ptr());
  char* dst_ptr = static_cast<char*>(dst.data_ptr());

  const int64_t* block_map_data = block_map.data_ptr<int64_t>();
  const int64_t num_blocks = block_map.size(0);

  // Identify the host tensor based on copy direction and extract hctx
  const at::Tensor* host_tensor = nullptr;
  if (cpy_kind == vllm::xpu::xpuMemcpyKind::HostToDevice) {
    host_tensor = &src;  // Host is source
  } else if (cpy_kind == vllm::xpu::xpuMemcpyKind::DeviceToHost) {
    host_tensor = &dst;  // Host is destination
  }

  bool is_pinned = false;
  const void* hctx = nullptr;
  if (host_tensor != nullptr) {
    is_pinned = host_tensor->is_pinned();
    if (is_pinned) {
      // Extract hctx from the tensor's storage DataPtr context
      hctx = host_tensor->storage().data_ptr().get_context();
    }
  }

  for (int64_t i = 0; i < num_blocks; i++) {
    int64_t src_block_number = block_map_data[i * 2];
    int64_t dst_block_number = block_map_data[i * 2 + 1];

    int64_t src_offset = src_block_number * block_size_in_bytes;
    int64_t dst_offset = dst_block_number * block_size_in_bytes;

    vllm::xpu::xpuAsyncMemcpy(
        dst_ptr + dst_offset,
        src_ptr + src_offset,
        block_size_in_bytes,
        cpy_kind,
        hctx,
        is_pinned);
  }

  return;
}

/**
 * @brief Batch version of swap_blocks: copies N independent (src, dst, size)
 *        triples in a single call, amortising per-copy overhead.
 *
 * Thin wrapper that validates the CPU tensor inputs and delegates to
 * vllm::xpu::xpuAsyncMemcpyBatch for the actual copy logic.
 */
void swap_blocks_batch(
    const torch::Tensor& src_ptrs,
    const torch::Tensor& dst_ptrs,
    const torch::Tensor& sizes,
    bool snapshot_src) {
  TORCH_CHECK(src_ptrs.device().is_cpu(), "src_ptrs must be on CPU");
  TORCH_CHECK(dst_ptrs.device().is_cpu(), "dst_ptrs must be on CPU");
  TORCH_CHECK(sizes.device().is_cpu(), "sizes must be on CPU");
  TORCH_CHECK(src_ptrs.dtype() == torch::kUInt64, "src_ptrs must be uint64");
  TORCH_CHECK(dst_ptrs.dtype() == torch::kUInt64, "dst_ptrs must be uint64");
  TORCH_CHECK(sizes.dtype() == torch::kUInt64, "sizes must be uint64");

  const int64_t n = src_ptrs.size(0);
  TORCH_CHECK(dst_ptrs.size(0) == n, "dst_ptrs length must match src_ptrs");
  TORCH_CHECK(sizes.size(0) == n, "sizes length must match src_ptrs");

  if (n == 0) return;

  vllm::xpu::xpuAsyncMemcpyBatch(
      src_ptrs.data_ptr<uint64_t>(),
      dst_ptrs.data_ptr<uint64_t>(),
      sizes.data_ptr<uint64_t>(),
      n,
      snapshot_src);
}

namespace vllm {

// Kernel for FP8 conversion (matches CUDA convert_fp8_kernel pattern).
// Converts between FP8 and FP16/BF16/FP32 formats with scaling.
// Grid: (num_blocks), each work-group iterates over block_stride elements.
template <typename Tout, typename Tin, Fp8KVCacheDataType kv_dt>
class convert_fp8_kernel {
 public:
  convert_fp8_kernel(
      const Tin* __restrict__ src_cache,
      Tout* __restrict__ dst_cache,
      const float scale,
      const int64_t block_stride)
      : src_cache_(src_cache),
        dst_cache_(dst_cache),
        scale_(scale),
        block_stride_(block_stride) {}

  void operator()(const sycl::nd_item<1>& item) const {
    const int64_t block_idx = item.get_group(0);
    for (int i = item.get_local_id(0); i < block_stride_;
         i += item.get_local_range(0)) {
      const int64_t idx = block_idx * block_stride_ + i;
      if constexpr (kv_dt == Fp8KVCacheDataType::kAuto) {
        dst_cache_[idx] =
            static_cast<Tout>(static_cast<float>(src_cache_[idx]) * scale_);
      } else {
        using fp8_dtype = std::conditional_t<
            kv_dt == Fp8KVCacheDataType::kFp8E5M2,
            at::Float8_e5m2,
            at::Float8_e4m3fn>;
        if constexpr (sizeof(Tin) == 1 && sizeof(Tout) > 1) {
          // Dequantize: FP8 (stored as uint8_t) -> FP16/BF16/FP32
          fp8_dtype fp8_val = sycl::bit_cast<fp8_dtype>(src_cache_[idx]);
          dst_cache_[idx] =
              static_cast<Tout>(static_cast<float>(fp8_val) * scale_);
        } else {
          // Quantize: FP16/BF16/FP32 -> FP8 (stored as uint8_t)
          float fp8_max = vllm::fp8::quant_type_max_v<fp8_dtype>;
          float x = static_cast<float>(src_cache_[idx]) / scale_;
          x = sycl::fmax(-fp8_max, sycl::fmin(x, fp8_max));
          auto fp8_val = static_cast<fp8_dtype>(x);
          dst_cache_[idx] = sycl::bit_cast<Tout>(fp8_val);
        }
      }
    }
  }

 private:
  const Tin* __restrict__ src_cache_;
  Tout* __restrict__ dst_cache_;
  const float scale_;
  const int64_t block_stride_;
};

}  // namespace vllm

  #define CALL_CONVERT_FP8(Tout, Tin, KV_DTYPE)        \
    vllm::xpu::sycl_kernel_submit(                     \
        queue,                                         \
        sycl::nd_range<1>(grid * block, block),        \
        vllm::convert_fp8_kernel<Tout, Tin, KV_DTYPE>( \
            reinterpret_cast<Tin*>(src.data_ptr()),    \
            reinterpret_cast<Tout*>(dst.data_ptr()),   \
            scale,                                     \
            block_stride));

// Only for testing.
/**
 * @brief Converts between FP8 and FP16/BF16/FP32 formats with scaling.
 *
 * Supports both quantization (FP16/BF16/FP32 -> FP8) and dequantization
 * (FP8 -> FP16/BF16/FP32) operations. The conversion direction is determined
 * by the kv_cache_dtype parameter: "auto" indicates dequantization, while
 * "fp8_e4m3" or "fp8_e5m2" indicates quantization.
 *
 * @param dst              Destination tensor on XPU device
 * @param src              Source tensor on XPU device (same device as dst)
 * @param scale            Scaling factor for quantization/dequantization.
 *                         For quantize: dst = src / scale
 *                         For dequantize: dst = src * scale
 * @param kv_cache_dtype   Target FP8 format: "fp8_e4m3", "fp8_e5m2", or
 *                         "auto". "auto" indicates dequantization (src is FP8,
 *                         dst is FP16/BF16/FP32). Other values indicate
 *                         quantization (src is FP16/BF16/FP32, dst is FP8).
 */
void convert_fp8(
    torch::Tensor& dst,
    const torch::Tensor& src,
    const double scale,
    const std::string& kv_cache_dtype) {
  torch::Device src_device = src.device();
  torch::Device dst_device = dst.device();
  TORCH_CHECK(src_device.is_xpu(), "src must be on a XPU");
  TORCH_CHECK(dst_device.is_xpu(), "dst must be on a XPU");
  TORCH_CHECK(
      src_device.index() == dst_device.index(),
      "src and dst must be on the same XPU");

  const at::DeviceGuard device_guard(src.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  int64_t num_blocks = src.size(0);
  int64_t block_stride = src.stride(0);

  sycl::range<1> grid(num_blocks);
  sycl::range<1> block(std::min(block_stride, int64_t(512)));

  if (kv_cache_dtype == "auto") {
    // "auto" mode: determine direction from dtype.
    // If src is float/half/bf16 → quantize to uint8 (FP8 raw bytes).
    // If dst is float/half/bf16 → dequantize from uint8 (FP8 raw bytes).
    if (src.scalar_type() == at::ScalarType::Float) {
      CALL_CONVERT_FP8(uint8_t, float, vllm::Fp8KVCacheDataType::kAuto);
    } else if (src.scalar_type() == at::ScalarType::Half) {
      CALL_CONVERT_FP8(uint8_t, at::Half, vllm::Fp8KVCacheDataType::kAuto);
    } else if (src.scalar_type() == at::ScalarType::BFloat16) {
      CALL_CONVERT_FP8(uint8_t, at::BFloat16, vllm::Fp8KVCacheDataType::kAuto);
    } else if (dst.scalar_type() == at::ScalarType::Float) {
      CALL_CONVERT_FP8(float, uint8_t, vllm::Fp8KVCacheDataType::kAuto);
    } else if (dst.scalar_type() == at::ScalarType::Half) {
      CALL_CONVERT_FP8(at::Half, uint8_t, vllm::Fp8KVCacheDataType::kAuto);
    } else if (dst.scalar_type() == at::ScalarType::BFloat16) {
      CALL_CONVERT_FP8(at::BFloat16, uint8_t, vllm::Fp8KVCacheDataType::kAuto);
    } else {
      TORCH_CHECK(
          false, "Unsupported data type combination for auto convert_fp8");
    }
  } else if (kv_cache_dtype == "fp8" || kv_cache_dtype == "fp8_e4m3") {
    if (src.scalar_type() == at::ScalarType::Float) {
      CALL_CONVERT_FP8(uint8_t, float, vllm::Fp8KVCacheDataType::kFp8E4M3);
    } else if (src.scalar_type() == at::ScalarType::Half) {
      CALL_CONVERT_FP8(uint8_t, at::Half, vllm::Fp8KVCacheDataType::kFp8E4M3);
    } else if (src.scalar_type() == at::ScalarType::BFloat16) {
      CALL_CONVERT_FP8(
          uint8_t, at::BFloat16, vllm::Fp8KVCacheDataType::kFp8E4M3);
    } else if (dst.scalar_type() == at::ScalarType::Float) {
      CALL_CONVERT_FP8(float, uint8_t, vllm::Fp8KVCacheDataType::kFp8E4M3);
    } else if (dst.scalar_type() == at::ScalarType::Half) {
      CALL_CONVERT_FP8(at::Half, uint8_t, vllm::Fp8KVCacheDataType::kFp8E4M3);
    } else if (dst.scalar_type() == at::ScalarType::BFloat16) {
      CALL_CONVERT_FP8(
          at::BFloat16, uint8_t, vllm::Fp8KVCacheDataType::kFp8E4M3);
    } else {
      TORCH_CHECK(
          false, "Unsupported data type combination for fp8_e4m3 convert_fp8");
    }
  } else {
    TORCH_CHECK(false, "Unsupported data type: ", kv_cache_dtype);
  }
}
  #define CALL_INDEXER_K_QUANT_AND_CACHE(KV_T, CACHE_T, KV_DTYPE)        \
    vllm::xpu::sycl_kernel_submit(                                       \
        queue,                                                           \
        sycl::nd_range<2>(grid * block, block),                          \
        vllm::indexer_k_quant_and_cache_kernel<KV_T, CACHE_T, KV_DTYPE>( \
            reinterpret_cast<KV_T*>(k.data_ptr()),                       \
            reinterpret_cast<CACHE_T*>(kv_cache.data_ptr()),             \
            slot_mapping.data_ptr<int64_t>(),                            \
            head_dim,                                                    \
            quant_block_size,                                            \
            cache_block_size,                                            \
            cache_block_stride,                                          \
            use_ue8m0));

void indexer_k_quant_and_cache(
    torch::Tensor& k,             // [num_tokens, head_dim]
    torch::Tensor& kv_cache,      // [num_blocks, block_size, cache_stride]
    torch::Tensor& slot_mapping,  // [num_tokens]
    int64_t quant_block_size,     // quantization block size
    const std::string& scale_fmt) {
  int num_tokens = k.size(0);
  int head_dim = k.size(1);
  int cache_block_size = kv_cache.size(1);
  int cache_stride = kv_cache.size(2);
  // Blocks may be strided, e.g. in a KV pool shared by several layers.
  int64_t cache_block_stride = kv_cache.stride(0);
  bool use_ue8m0 = scale_fmt == "ue8m0";

  TORCH_CHECK(
      k.device() == kv_cache.device(),
      "k and kv_cache must be on the same device");
  TORCH_CHECK(
      k.device() == slot_mapping.device(),
      "k and slot_mapping must be on the same device");
  TORCH_CHECK(
      head_dim % quant_block_size == 0,
      "head_dim must be divisible by quant_block_size");
  TORCH_CHECK(
      kv_cache.stride(2) == 1 && kv_cache.stride(1) == cache_stride,
      "kv_cache blocks must be contiguous");
  TORCH_CHECK(
      cache_block_stride >=
          static_cast<int64_t>(cache_block_size) * cache_stride,
      "kv_cache block stride must cover one block");

  constexpr int vec_size = 4;
  sycl::range<2> grid(
      (head_dim + quant_block_size * vec_size - 1) /
          (quant_block_size * vec_size),
      num_tokens);
  sycl::range<2> block(vec_size, 32);
  const at::DeviceGuard device_guard(k.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  static const std::string kv_cache_dtype = "fp8_e4m3";
  DISPATCH_BY_KV_CACHE_DTYPE(
      k.scalar_type(), kv_cache_dtype, CALL_INDEXER_K_QUANT_AND_CACHE);
}

  // Dispatch macro: submit a single SYCL kernel with the given BLOCK_Y_SIZE.
  // The local work-group is (BLOCK_Y_SIZE, 8)
  #define CALL_CP_GATHER_INDEXER_K_QUANT_CACHE(BLOCK_Y_SIZE)              \
    do {                                                                  \
      sycl::range<2> global(                                              \
          ((num_tokens + (BLOCK_Y_SIZE) - 1) / (BLOCK_Y_SIZE)),           \
          ((head_dim + 8 * vec_size - 1) / (8 * vec_size)));              \
      sycl::range<2> local((BLOCK_Y_SIZE), 8);                            \
      queue.submit([&](sycl::handler& cgh) {                              \
        sycl::local_accessor<int, 1> batch_idx(                           \
            sycl::range<1>((BLOCK_Y_SIZE)), cgh);                         \
        cgh.parallel_for(                                                 \
            sycl::nd_range<2>(global * local, local),                     \
            vllm::cp_gather_indexer_k_quant_cache_kernel<(BLOCK_Y_SIZE)>( \
                reinterpret_cast<const char*>(kv_cache.data_ptr()),       \
                reinterpret_cast<char*>(dst_k.data_ptr()),                \
                reinterpret_cast<char*>(dst_scale.data_ptr()),            \
                block_table.data_ptr<int32_t>(),                          \
                cu_seq_lens.data_ptr<int32_t>(),                          \
                batch_idx,                                                \
                batch_size,                                               \
                dst_k.stride(0),                                          \
                head_dim,                                                 \
                kv_cache.stride(0),                                       \
                kv_cache.size(1),                                         \
                static_cast<int>(block_table.size(1)),                    \
                num_tokens,                                               \
                quant_block_size));                                       \
      });                                                                 \
    } while (0)

void cp_gather_indexer_k_quant_cache(
    const torch::Tensor& kv_cache,  // [num_blocks, block_size, cache_stride]
    torch::Tensor& dst_k,           // [num_tokens, head_dim]
    torch::Tensor& dst_scale,  // [num_tokens, head_dim / quant_block_size * 4]
    const torch::Tensor& block_table,  // [batch_size, num_blocks]
    const torch::Tensor& cu_seq_lens   // [batch_size + 1]
) {
  int batch_size = static_cast<int>(block_table.size(0));
  int num_tokens = static_cast<int>(dst_k.size(0));
  int64_t head_dim = dst_k.size(1);
  int quant_block_size = static_cast<int>(head_dim * 4 / dst_scale.size(1));

  TORCH_CHECK(
      kv_cache.device() == dst_k.device(),
      "kv_cache and dst_k must be on the same device");
  TORCH_CHECK(
      kv_cache.device() == dst_scale.device(),
      "kv_cache and dst_scale must be on the same device");
  TORCH_CHECK(
      kv_cache.device() == block_table.device(),
      "kv_cache and block_table must be on the same device");
  TORCH_CHECK(
      kv_cache.device() == cu_seq_lens.device(),
      "kv_cache and cu_seq_lens must be on the same device");
  TORCH_CHECK(
      head_dim % quant_block_size == 0,
      "head_dim must be divisible by quant_block_size");

  constexpr int vec_size = 16;
  const at::DeviceGuard device_guard(kv_cache.device());
  auto& queue = vllm::xpu::vllmGetQueue();

  // Select BLOCK_Y_SIZE (token parallelism per work-group) based on batch
  // size, mirroring the CUDA heuristic.
  if (num_tokens < 32) {
    CALL_CP_GATHER_INDEXER_K_QUANT_CACHE(1);
  } else if (num_tokens < 64) {
    CALL_CP_GATHER_INDEXER_K_QUANT_CACHE(2);
  } else if (num_tokens < 128) {
    CALL_CP_GATHER_INDEXER_K_QUANT_CACHE(4);
  } else if (num_tokens < 256) {
    CALL_CP_GATHER_INDEXER_K_QUANT_CACHE(8);
  } else if (num_tokens < 512) {
    CALL_CP_GATHER_INDEXER_K_QUANT_CACHE(16);
  } else {
    CALL_CP_GATHER_INDEXER_K_QUANT_CACHE(32);
  }
}

#endif  // VLLM_QUANT_ASM_BUILD (all non-flash cache ops: _C-only)
