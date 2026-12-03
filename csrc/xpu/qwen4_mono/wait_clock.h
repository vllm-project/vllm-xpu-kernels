// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace vllm::xpu::qwen4_mono {

constexpr uint64_t WaitCycles = 1ull << 31;

struct WaitClock {
  uint64_t last;
  uint64_t elapsed = 0;

  constexpr bool expired(uint64_t now) {
    // The subgroup clock can move backwards between samples.
    if (now >= last) elapsed += now - last;
    last = now;
    return elapsed > WaitCycles;
  }
};

}  // namespace vllm::xpu::qwen4_mono
