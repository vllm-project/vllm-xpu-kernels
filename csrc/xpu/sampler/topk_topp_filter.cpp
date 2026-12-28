// SPDX-License-Identifier: Apache-2.0
#include <torch/all.h>

#include "utils.h"
#include "topk_topp_filter_kernels.hpp"

void topk_topp_filter(
    torch::Tensor& logits,
    const std::optional<torch::Tensor>& k,
    const std::optional<torch::Tensor>& p) {
  TORCH_CHECK(
      logits.dim() == 2 && logits.is_contiguous() &&
          logits.scalar_type() == torch::kFloat32,
      "logits must be a contiguous float32 matrix");
  TORCH_CHECK(logits.size(1) <= (1 << 24), "vocabulary is too large");
  const auto check_vector =
      [&](const auto& tensor, auto dtype, const char* name) {
        TORCH_CHECK(
            tensor.dim() == 1 && tensor.size(0) == logits.size(0) &&
                tensor.device() == logits.device() && tensor.is_contiguous() &&
                tensor.scalar_type() == dtype,
            name,
            " must be a contiguous per-row tensor on the logits device");
      };
  if (k) check_vector(*k, torch::kInt32, "k (int32)");
  if (p) check_vector(*p, torch::kFloat32, "p (float32)");

  if ((!k && !p) || logits.size(0) == 0 || logits.size(1) <= 1) return;

  auto& queue = vllm::xpu::vllmGetQueue(logits.get_device());
  vllm::xpu::topk_topp_filter_impl::topk_topp_filter_kernel_launcher(
      queue,
      logits.data_ptr<float>(),
      static_cast<size_t>(logits.size(0)),
      static_cast<int>(logits.size(1)),
      k ? k->data_ptr<int>() : nullptr,
      p ? p->data_ptr<float>() : nullptr);
}
