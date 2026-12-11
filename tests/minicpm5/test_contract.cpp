// SPDX-License-Identifier: Apache-2.0
#include "minicpm5/mono.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

float e4m3_reference(uint8_t code) {
  const int mantissa = code & 7;
  const int exponent = (code >> 3) & 15;
  const float magnitude = exponent == 0
                              ? std::ldexp(float(mantissa), -9)
                              : std::ldexp(1.f + mantissa / 8.f, exponent - 7);
  return code & 128 ? -magnitude : magnitude;
}

void check_scaled_operands() {
  using namespace vllm::minicpm5::mono;
  for (uint32_t bytes = 0; bytes < 65536; ++bytes) {
    const uint8_t lo = bytes, hi = bytes >> 8;
    if ((lo & 127) == 127 || (hi & 127) == 127) continue;
    const uint32_t fused = scaled_fp8_pair(bytes);
    for (int lane = 0; lane < 2; ++lane) {
      const float actual =
          256.f *
          float(sycl::bit_cast<sycl::half>(uint16_t(fused >> (16 * lane))));
      const float expected = e4m3_reference(lane ? hi : lo);
      assert(actual == expected);
      assert(std::signbit(actual) == std::signbit(expected));
    }
  }
  for (float input :
       {0.f, -0.15625f, 1.e-12f, 8192.f, -131072.f, 0x1.fep127f}) {
    const scalar_t value(input);
    const float scale =
        row_half_scale(sycl::bit_cast<uint16_t>(value) & 0x7fff);
    const uint32_t pair = pack_scaled_half(value, value, scale);
    const float narrowed = float(sycl::bit_cast<sycl::half>(uint16_t(pair)));
    assert(std::isfinite(narrowed));
    assert(narrowed / scale == float(value));
  }
}

template <int TP, int Rows>
void check_reference_context_ownership() {
  using namespace vllm::minicpm5::mono;
  const int boundaries[] = {
      0, 1, 15, 16, 17, 63, 64, 65, 129, 1024, 16385, 32768};
  for (int offset = 0; offset < 12; ++offset) {
    int lengths[Rows];
    int64_t slots[Rows];
    for (int r = 0; r < Rows; ++r) {
      lengths[r] = boundaries[(offset + 3 * r) % 12];
      slots[r] = lengths[r] ? r : -1;
    }
    Step step{};
    step.lengths = lengths;
    step.slots = slots;
    AttentionChunks<TP, Rows> chunks(step);
    assert(chunks.first[Rows] <= chunks.Slots);
    assert(chunks.width > 0 && chunks.width % 16 == 0);
    if (chunks.dynamic) {
      assert(chunks.first[Rows] == chunks.Slots);
      for (int r = 0; r < Rows; ++r)
        assert(
            lengths[r] > 0 ? chunks.first[r + 1] > chunks.first[r]
                           : chunks.first[r + 1] == chunks.first[r]);
      continue;
    }
    for (int r = 0; r < Rows; ++r) {
      std::vector<int> visits(lengths[r]);
      for (int slot = chunks.first[r]; slot < chunks.first[r + 1]; ++slot) {
        const int begin = (slot - chunks.first[r]) * chunks.width;
        const int end = std::min(begin + chunks.width, lengths[r]);
        for (int token = begin; token < end; ++token)
          ++visits[token];
      }
      for (int count : visits)
        assert(count == 1);
    }
  }
}

void check_packed_operand_layout() {
  using namespace vllm::minicpm5::mono;
  constexpr int rows = 8, words = 8;
  uint32_t packed[2 * rows * words];
  for (int i = 0; i < 2 * rows * words; ++i)
    packed[i] = uint32_t(i + 1);
  for (int lane = 0; lane < 16; ++lane) {
    const auto tile = projection_a<rows>(packed, 1, lane);
    for (int word = 0; word < 4; ++word) {
      const int row = 2 * word + lane / 8;
      const int expected = (rows + row) * words + lane % 8 + 1;
      assert(tile[word] == uint32_t(expected));
    }
  }
}

void check_wait_clock() {
  using namespace vllm::minicpm5::mono;
  const uint64_t start = 652426, rollback = 649454, last = 25384163;
  uint64_t previous = start, waited = 0;
  assert(!advance_wait_clock(rollback, previous, waited));
  assert(previous == rollback && waited == 0);

  previous = last;
  waited = last - start;
  assert(!advance_wait_clock(rollback, previous, waited));
  assert(previous == rollback && waited == last - start);

  const uint64_t at_limit = previous + WaitCycles - waited;
  assert(!advance_wait_clock(at_limit, previous, waited));
  assert(waited == WaitCycles);
  assert(advance_wait_clock(at_limit + 1, previous, waited));
  assert(waited == WaitCycles + 1);
}

int main() {
  using namespace vllm::minicpm5::mono;
  check_scaled_operands();
  check_packed_operand_layout();
  check_wait_clock();
  uint32_t control[ControlWords]{};
  uint32_t health[8]{};
  fail(control, 3, 12, 7, 11, health);
  assert(control[Failed] == 1 && health[0] == 1);
  assert(control[FailureKind] == 3 && control[FailurePhase] == 12);
  assert(control[FailureCall] == 7 && control[FailureObserved] == 11);
  health[0] = 0;
  fail(control, 2, 8, 9, 13, health);
  assert(health[0] == 1 && control[FailureKind] == 3);
  assert(control[FailureCall] == 7 && control[FailureObserved] == 11);

  for (uint32_t tag : {1u, 2u, 65535u}) {
    for (uint32_t bits : {0u, 0x80000000u, 0x3f800000u, 0x7fc07fc0u}) {
      const uint64_t packet = encode_mail(bits, tag);
      assert(mail_matches(packet, tag));
      const uint64_t previous = encode_mail(bits, next_pair_tag(tag));
      assert(!mail_matches(
          (packet & 0xffffffffu) | (previous & ~0xffffffffull), tag));
      assert(!mail_matches(
          (previous & 0xffffffffu) | (packet & ~0xffffffffull), tag));
      assert(mail_payload(packet) == bits);
    }
  }
  assert(next_pair_tag(0u) == 1u);
  assert(next_pair_tag(65535u) == 1u);
  assert(!mail_matches(0, 1u));
  check_reference_context_ownership<1, 1>();
  check_reference_context_ownership<1, 2>();
  check_reference_context_ownership<1, 4>();
  check_reference_context_ownership<1, 8>();
  check_reference_context_ownership<2, 1>();
  check_reference_context_ownership<2, 2>();
  check_reference_context_ownership<2, 4>();
  check_reference_context_ownership<2, 8>();
  assert(row_metadata_valid(32768, 32767, 32767, 64, 512, 512, 0));
  assert(row_metadata_valid(0, 0, -1, 64, 512, 512, 0));
  assert(!row_metadata_valid(1, 0, -2, 64, 512, 512, 0));
}
