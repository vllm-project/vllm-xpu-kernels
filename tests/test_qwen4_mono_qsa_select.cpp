// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "xpu/qwen4_mono/qsa.h"

using namespace vllm::xpu::qwen4_mono;

enum class Scores { Distinct, Equal, EqualWithHigher };

void check_selection(sycl::queue& queue, int length, Scores pattern) {
  const int count = length / Compress;
  const int stride = (length + Compress - 1) / Compress;
  auto* scores = sycl::malloc_shared<float>(stride, queue);
  auto* logical = sycl::malloc_shared<int64_t>(1, queue);
  auto* selected = sycl::malloc_shared<int32_t>(SelectionWidth + 16, queue);
  if (!scores || !logical || !selected)
    throw std::runtime_error("QSA selection test allocation failed");
  for (int i = 0; i < count; ++i) {
    if (pattern == Scores::Distinct) {
      scores[i] = float((uint32_t(i) * 2654435761u) >> 8) / 1000.0f;
    } else {
      scores[i] =
          pattern == Scores::EqualWithHigher && i > count - 200 ? 2.0f : 1.0f;
    }
  }
  constexpr int Unwritten = -2;
  std::fill_n(selected, SelectionWidth + 16, Unwritten);
  *logical = length - 1;
  Step step{};
  step.rows = step.qsa.active_rows = 1;
  step.qsa.logical = logical;
  step.qsa.long_scores = scores;
  step.qsa.score_stride = stride;
  step.qsa.selection = selected;
  step.qsa.selection_stride = SelectionWidth;
  queue
      .submit([&](sycl::handler& handler) {
        sycl::local_accessor<float> slm(SlmFloats, handler);
        handler.parallel_for(
            sycl::nd_range<1>(Threads, Threads),
            [=](Item item) [[sycl::reqd_sub_group_size(Subgroup)]] {
              select_keys<true>(
                  item,
                  slm.get_multi_ptr<sycl::access::decorated::no>().get(),
                  step);
            });
      })
      .wait_and_throw();

  std::vector<int32_t> blocks(count);
  std::iota(blocks.begin(), blocks.end(), 0);
  const int keep = std::min(count, BlocksSelected);
  std::partial_sort(
      blocks.begin(),
      blocks.begin() + keep,
      blocks.end(),
      [=](int lhs, int rhs) {
        return scores[lhs] == scores[rhs] ? lhs < rhs
                                          : scores[lhs] > scores[rhs];
      });
  blocks.resize(keep);
  std::sort(blocks.begin(), blocks.end());

  std::vector<int32_t> expected;
  for (int block : blocks)
    for (int i = 0; i < Compress; ++i)
      expected.push_back(block * Compress + i);
  for (int i = count * Compress; i < length; ++i)
    expected.push_back(i);
  const int size = expected.size();
  expected.resize(SelectionWidth - 1, -1);
  expected.push_back(size);
  expected.resize(SelectionWidth + 16, Unwritten);
  const auto mismatch =
      std::mismatch(expected.begin(), expected.end(), selected);
  const auto offset = mismatch.first - expected.begin();
  sycl::free(selected, queue);
  sycl::free(logical, queue);
  sycl::free(scores, queue);
  if (offset != SelectionWidth + 16)
    throw std::runtime_error(
        "QSA selection mismatch at context " + std::to_string(length) +
        " index " + std::to_string(offset));
  std::cout << "PASS length=" << length
            << " pattern=" << static_cast<int>(pattern) << " topk=" << keep
            << " tail=" << length % Compress << std::endl;
}

int main() {
  sycl::queue queue(sycl::gpu_selector_v);
  for (int length :
       {2047,
        2051,
        32768,
        ShortContext,
        ShortContext + 4,
        65539,
        262147,
        MaxContext - 1,
        MaxContext}) {
    check_selection(queue, length, Scores::Distinct);
    check_selection(queue, length, Scores::EqualWithHigher);
  }
  check_selection(queue, MaxContext, Scores::Equal);
}
