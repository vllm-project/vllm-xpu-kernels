#pragma once

#include "chunk_prefill.hpp"

namespace vllm::xpu::xe3 {
// =============================================================================
// Configuration: Add new policies here
// =============================================================================
// To add a new head size policy, simply add it to this X-Macro list:
// X(policy_name)
#define CHUNK_POLICY_LIST(X)  \
  X(chunk_policy_head64)      \
  X(chunk_policy_head96)      \
  X(chunk_policy_head128)     \
  X(chunk_policy_head192)     \
  X(chunk_policy_head256)     \
  X(chunk_policy_head512)     \
  X(chunk_policy_head64_b16)  \
  X(chunk_policy_head96_b16)  \
  X(chunk_policy_head128_b16) \
  X(chunk_policy_head192_b16) \
  X(chunk_policy_head256_b16) \
  X(chunk_policy_head512_b16)

#define CHUNK_FP8_POLICY_LIST(X) \
  X(chunk_policy_head128)        \
  X(chunk_policy_head256)

// =============================================================================
// Automatic extern template declarations for all policy combinations
// =============================================================================
// Prevent implicit instantiation of policy_dispatch_impl /
// fp8_policy_dispatch_impl in translation units that include chunk_prefill.hpp.
// Each specialization is explicitly instantiated in its own .cpp file generated
// by CMake.

#define DECLARE_POLICY_DISPATCH_EXTERN(                             \
    FN, POLICY, PAGED, CAUSAL, LOCAL, SINK, LSE)                    \
  extern template void FN<POLICY, PAGED, CAUSAL, LOCAL, SINK, LSE>( \
      sycl::queue & queue,                                          \
      CutlassQKType & cuQKType,                                     \
      const chunk_prefill_args_t& args);

// LSE axis: both true and false.
#define DECLARE_FOR_LSE_BOTH(FN, POLICY, PAGED, CAUSAL, LOCAL, SINK) \
  DECLARE_POLICY_DISPATCH_EXTERN(                                    \
      FN, POLICY, PAGED, CAUSAL, LOCAL, SINK, false)                 \
  DECLARE_POLICY_DISPATCH_EXTERN(FN, POLICY, PAGED, CAUSAL, LOCAL, SINK, true)

// LSE axis: only false (all other P/L/S combos)
#define DECLARE_FOR_LSE_FALSE(FN, POLICY, PAGED, CAUSAL, LOCAL, SINK) \
  DECLARE_POLICY_DISPATCH_EXTERN(FN, POLICY, PAGED, CAUSAL, LOCAL, SINK, false)

// Local=F,Sink=F branch (LSE=T/F allowed): Causal axis only.
#define DECLARE_LSE_ALLOWED_BRANCH(FN, POLICY, PAGED)          \
  DECLARE_FOR_LSE_BOTH(FN, POLICY, PAGED, false, false, false) \
  DECLARE_FOR_LSE_BOTH(FN, POLICY, PAGED, true, false, false)

// Local=true or Sink=true: LSE=false only. Causal x Local x Sink (minus
// the all-false case already covered above).
#define DECLARE_LSE_DISABLED_BRANCH(FN, POLICY, PAGED)         \
  DECLARE_FOR_LSE_FALSE(FN, POLICY, PAGED, false, false, true) \
  DECLARE_FOR_LSE_FALSE(FN, POLICY, PAGED, false, true, false) \
  DECLARE_FOR_LSE_FALSE(FN, POLICY, PAGED, false, true, true)  \
  DECLARE_FOR_LSE_FALSE(FN, POLICY, PAGED, true, false, true)  \
  DECLARE_FOR_LSE_FALSE(FN, POLICY, PAGED, true, true, false)  \
  DECLARE_FOR_LSE_FALSE(FN, POLICY, PAGED, true, true, true)

#define DECLARE_ALL_BOOL_COMBINATIONS(FN, POLICY) \
  DECLARE_LSE_ALLOWED_BRANCH(FN, POLICY, false)   \
  DECLARE_LSE_DISABLED_BRANCH(FN, POLICY, false)  \
  DECLARE_LSE_ALLOWED_BRANCH(FN, POLICY, true)    \
  DECLARE_LSE_DISABLED_BRANCH(FN, POLICY, true)

#define DECLARE_STD_POLICY(POLICY) \
  DECLARE_ALL_BOOL_COMBINATIONS(policy_dispatch_impl, POLICY)
#define DECLARE_FP8_POLICY(POLICY) \
  DECLARE_ALL_BOOL_COMBINATIONS(fp8_policy_dispatch_impl, POLICY)

CHUNK_POLICY_LIST(DECLARE_STD_POLICY)
CHUNK_FP8_POLICY_LIST(DECLARE_FP8_POLICY)

// Cleanup macros
#undef DECLARE_FP8_POLICY
#undef DECLARE_STD_POLICY
#undef DECLARE_ALL_BOOL_COMBINATIONS
#undef DECLARE_LSE_ALLOWED_BRANCH
#undef DECLARE_LSE_DISABLED_BRANCH
#undef DECLARE_FOR_LSE_FALSE
#undef DECLARE_FOR_LSE_BOTH
#undef DECLARE_POLICY_DISPATCH_EXTERN

}  // namespace vllm::xpu::xe3
