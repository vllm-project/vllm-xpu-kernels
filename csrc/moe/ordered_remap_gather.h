#pragma once

#include <cstdint>

namespace vllm {
namespace moe {

// Large launches without an expert map remap and gather in permuted-row order
// (RemapHiddenStates<Ordered>, MoeGatherOrdered): in token order the
// concurrently running work-groups sit a whole expert block apart, which
// serialises on the memory channels for wide rows. Smaller launches are as
// fast or faster in token order.
//
// remap_hidden_states fills the caller's permuted -> source row map for every
// launch of at least kOrderedMinTokens rows, so moe_gather can rely on it
// whenever its own gate passes.
constexpr int64_t kOrderedMinTokens = 2048;
// Exclusive, in logical elements of the model hidden size.
constexpr int64_t kOrderedMinHidden = 4096;

constexpr bool ordered_remap_gather(int64_t num_tokens, int64_t hidden_size) {
  return num_tokens >= kOrderedMinTokens && hidden_size > kOrderedMinHidden;
}

}  // namespace moe
}  // namespace vllm
