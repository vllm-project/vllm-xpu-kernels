// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sycl/sycl.hpp>
#include <torch/all.h>
#include <cstdint>

namespace vllm {

// Describes the per-expert, MN-major, M-padded-to-4 scale-A surface that the
// mxfp grouped-GEMM mainloop indexes (see
// grouped_gemm/xe_3/kernel/xe_moe_gemm_greedy.hpp: expert e's block is
// based at sum_{i<e} round_up_4(rows[i]) * scale_k and has leading dim
// round_up_4(rows[e])).
//
// The MoE activation for the second grouped GEMM is already laid out with its
// rows grouped per expert, so the quantization kernel knows which expert each
// row belongs to and can place its scale directly. That removes the separate
// reorder pass (and its prefix-scan kernel) from the runtime path.
//
// The whole descriptor is the int32 [2, num_experts + 1] tensor that
// remap_hidden_states publishes for free: row 0 is the exclusive prefix sum of
// the per-expert row counts and row 1 the exclusive prefix sum of
// round_up_4(rows), each with the total appended. Per-expert row counts and
// leading dimensions are the successive differences, so nothing else is needed.
//
// Scales are written as raw e8m0 bytes. Every scale this describes is an exact
// power of two, so the encoding is just the float32 biased exponent field,
// which is the same bit pattern torch produces for float8_e8m0fnu.
struct MoEScaleLayout {
  const int* desc;      // [2, num_experts + 1]
  uint8_t* scale_e8m0;  // destination surface
  int num_experts;
  int scale_k;

  bool enabled() const { return scale_e8m0 != nullptr; }

  // Expert owning `row`, or -1 when `row` is past the last routed row.
  // Expert parallelism can leave a tail of the activation buffer unrouted,
  // and those rows must not be written.
  int expert_of(int row) const {
    const int* src = desc;
    // Last entry that starts at or before `row`. Experts with zero rows share
    // a prefix with their successor, and taking the last such entry skips
    // them. A row past the total lands on the appended total and is rejected.
    int lo = 0;
    int hi = num_experts + 1;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (src[mid] <= row) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    const int e = lo - 1;
    return e < 0 || e >= num_experts ? -1 : e;
  }

  // Element offset of scale (row, k) in the padded surface, or -1 when `row`
  // is past the last routed row.
  int64_t offset(int row, int k) const {
    const int e = expert_of(row);
    if (e < 0) return -1;
    const int* src = desc;
    const int* dst = desc + num_experts + 1;
    const int ld = dst[e + 1] - dst[e];
    return static_cast<int64_t>(dst[e]) * scale_k +
           static_cast<int64_t>(k) * ld + (row - src[e]);
  }

  // e8m0 encoding of a power-of-two scale: the raw float32 exponent field.
  static uint8_t encode(float pow2_scale) {
    return static_cast<uint8_t>(
        (sycl::bit_cast<uint32_t>(pow2_scale) >> 23) & 0xFFu);
  }

  // Also zero the M padding of the expert's column when `row` is its last
  // row, so the surface needs no zero fill before the kernel runs.
  void store_byte(int row, int k, uint8_t e8m0) const {
    const int e = expert_of(row);
    if (e < 0) return;
    const int* src = desc;
    const int* dst = desc + num_experts + 1;
    const int local = row - src[e];
    const int ld = dst[e + 1] - dst[e];
    const int64_t idx = static_cast<int64_t>(dst[e]) * scale_k +
                        static_cast<int64_t>(k) * ld + local;
    scale_e8m0[idx] = e8m0;
    const int rows_e = src[e + 1] - src[e];
    if (local == rows_e - 1) {
      for (int m = rows_e; m < ld; ++m) {
        scale_e8m0[idx + (m - local)] = 0;
      }
    }
  }

  void store(int row, int k, float pow2_scale) const {
    store_byte(row, k, encode(pow2_scale));
  }
};

// Validates the optional MoE descriptor and builds the device-side layout.
// Returns a disabled layout when the descriptor is absent, which is the case
// for every non-MoE caller.
inline MoEScaleLayout make_moe_scale_layout(
    const torch::Tensor& output_s,
    const c10::optional<torch::Tensor>& expert_scale_desc,
    int scale_k,
    int64_t num_rows) {
  MoEScaleLayout layout{};
  if (!expert_scale_desc.has_value()) {
    return layout;
  }

  const auto& desc = expert_scale_desc.value();
  TORCH_CHECK(
      desc.scalar_type() == at::ScalarType::Int && desc.is_contiguous() &&
          desc.dim() == 2 && desc.size(0) == 2 && desc.size(1) >= 2,
      "expert_scale_desc must be a contiguous int32 [2, num_experts + 1] "
      "tensor");
  TORCH_CHECK(
      output_s.scalar_type() == at::ScalarType::Float8_e8m0fnu ||
          output_s.scalar_type() == at::ScalarType::Byte,
      "expert_scale_desc writes raw e8m0 bytes, so output_s must be "
      "float8_e8m0fnu or uint8");
  TORCH_CHECK(
      output_s.is_contiguous(),
      "expert_scale_desc requires a contiguous output_s surface");

  const int64_t num_experts = desc.size(1) - 1;
  const int64_t required = (num_rows + 3 * num_experts) * scale_k;
  TORCH_CHECK(
      output_s.numel() >= required,
      "output_s is too small for the padded MoE scale surface: need at least ",
      required,
      " elements ((num_rows ",
      num_rows,
      " + 3 * num_experts ",
      num_experts,
      ") * scale_k ",
      scale_k,
      "), got ",
      output_s.numel(),
      ". Size it with mxfp_scale_padded_rows(num_rows, num_experts).");

  layout.desc = desc.data_ptr<int32_t>();
  layout.scale_e8m0 = reinterpret_cast<uint8_t*>(output_s.data_ptr());
  layout.num_experts = static_cast<int>(num_experts);
  layout.scale_k = scale_k;
  return layout;
}

}  // namespace vllm
