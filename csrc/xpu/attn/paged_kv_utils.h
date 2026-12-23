#pragma once

#include <limits>
#include <torch/all.h>

// KV tokens per XE3 decode tile (TileShapeQK's KV extent) for a paged-KV block
// size, or 0 if unsupported. Shared by the XE3 decode dispatcher and the XE3
// speculative-decode heuristics; multiples of 128 also use the 64-token tile
// (see dispatch_by_page_size). The XE2 dispatcher additionally runs any other
// multiple of 16 on the 16-token tile.
constexpr int get_paged_decode_kv_tile(int64_t block_size) {
  if (block_size == 16 || block_size == 32) return static_cast<int>(block_size);
  return (block_size > 0 && block_size % 64 == 0) ? 64 : 0;
}

// Normalize the physical page stride to sequence-position units. For a regular
// contiguous layout [num_blocks, block_size, num_heads, head_size], this equals
// block_size. For interleaved or cross-layer layouts, it includes the physical
// gaps between logical KV blocks.
inline int64_t
get_paged_kv_cache_page_stride_elements(const at::Tensor& key_cache) {
  return key_cache.stride(0) / key_cache.stride(1);
}

// Return the sequence length needed by the 2D load surface to cover the full
// physical KV extent, not just the logical num_blocks * block_size range.
//
// The surface must reach the last row of the last page, i.e.
//   (num_blocks - 1) * page_stride_elements + block_size
// and must NOT be rounded up to num_blocks * page_stride_elements: for
// non-contiguous layouts (page_stride_elements > block_size) the trailing
// page_stride_elements - block_size rows lie in the physical gap after the
// last page. Including them makes the 2D block surface descriptor extend past
// the end of the allocation, which faults for V (whose base pointer is already
// offset into the same allocation).
inline int64_t
get_paged_kv_cache_effective_total_seqlen(const at::Tensor& key_cache) {
  int64_t num_blocks = key_cache.size(0);
  int64_t block_size = key_cache.size(1);
  if (num_blocks <= 0) {
    return 0;
  }
  return (num_blocks - 1) * get_paged_kv_cache_page_stride_elements(key_cache) +
         block_size;
}

// Validate that the physical page stride can be converted to sequence-position
// units and safely passed through int32 kernel parameters.
inline void check_paged_kv_cache_strides(
    const at::Tensor& key_cache, const at::Tensor& value_cache) {
  int64_t k_stride_seq = key_cache.stride(1);
  int64_t k_physical_page_stride = key_cache.stride(0);
  int64_t v_stride_seq = value_cache.stride(1);
  int64_t v_physical_page_stride = value_cache.stride(0);
  TORCH_CHECK(
      k_stride_seq > 0,
      "Paged K sequence stride must be positive: k_stride_seq=",
      k_stride_seq);
  TORCH_CHECK(
      k_physical_page_stride > 0,
      "Paged K page stride must be positive: k_physical_page_stride=",
      k_physical_page_stride);
  TORCH_CHECK(
      k_physical_page_stride % k_stride_seq == 0,
      "Paged K page stride must be divisible by K sequence stride: ",
      "k_physical_page_stride=",
      k_physical_page_stride,
      " k_stride_seq=",
      k_stride_seq);
  int64_t page_stride_elements = k_physical_page_stride / k_stride_seq;
  TORCH_CHECK(
      v_stride_seq > 0,
      "Paged V sequence stride must be positive: v_stride_seq=",
      v_stride_seq);
  TORCH_CHECK(
      v_physical_page_stride % v_stride_seq == 0,
      "Paged V page stride must be divisible by V sequence stride: ",
      "v_physical_page_stride=",
      v_physical_page_stride,
      " v_stride_seq=",
      v_stride_seq);
  TORCH_CHECK(
      v_physical_page_stride / v_stride_seq == page_stride_elements,
      "Paged K/V page strides must match in sequence-position units: ",
      "k_page_stride_elements=",
      page_stride_elements,
      " v_page_stride_elements=",
      v_physical_page_stride / v_stride_seq);
  TORCH_CHECK(
      page_stride_elements <= std::numeric_limits<int>::max(),
      "Paged K page stride in sequence elements exceeds int32 range: ",
      page_stride_elements);
  TORCH_CHECK(
      get_paged_kv_cache_effective_total_seqlen(key_cache) <=
          std::numeric_limits<int>::max(),
      "effective_total exceeds int32 range");
}
