// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <cstdio>

#include "xpu/qwen4_mono/wait_clock.h"

int main() {
  using vllm::xpu::qwen4_mono::WaitClock;
  using vllm::xpu::qwen4_mono::WaitCycles;

  constexpr uint64_t Start = 652426;
  constexpr uint64_t Previous = 25384163;
  constexpr uint64_t Rollback = 649454;

  WaitClock direct{Start};
  assert(!direct.expired(Rollback));
  assert(direct.last == Rollback && direct.elapsed == 0);

  WaitClock clock{Start};
  assert(!clock.expired(Previous));
  assert(!clock.expired(Rollback));
  assert(clock.last == Rollback && clock.elapsed == Previous - Start);

  const uint64_t limit = Rollback + WaitCycles - clock.elapsed;
  assert(!clock.expired(limit));
  assert(clock.elapsed == WaitCycles);
  assert(clock.expired(limit + 1));
  assert(clock.elapsed == WaitCycles + 1);

  std::puts(
      "Qwen4 wait clock: direct rollback, accrued rollback and timeout passed");
}
