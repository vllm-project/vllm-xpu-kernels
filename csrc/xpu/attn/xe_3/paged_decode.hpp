#pragma once

#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "csrc/xpu/attn/fmha_fusion.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/GPU_Clock.hpp"
#include <cute/tensor.hpp>
#include <random>

#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/reference/device/gemm_complex.h"
#include "cutlass/util/reference/device/tensor_compare.h"

#include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>

#ifndef VLLM_GRF_SIZE
  #define VLLM_GRF_SIZE 512
#endif

#include "collective/chunk_prefill_scheduler.hpp"
#include "collective/chunk_prefill_epilogue.hpp"
#include "kernel/paged_decode_kernel.hpp"

#include "csrc/xpu/attn/fmha_utils.hpp"
#include "csrc/xpu/attn/paged_decode_tuning.h"

// Everything below belongs to this architecture alone.
//
// XE2 and XE3 are built into separate shared libraries but instantiate kernel
// templates with the same names from divergent sources (for example
// paged_decode_args_t differs between the two). At global namespace those
// instantiations mangle identically and are emitted as weak, default-visibility
// symbols, so the dynamic loader binds every reference to whichever library it
// resolves first -- an XE3 caller then runs XE2 code and reads the argument
// struct with the wrong layout, silently corrupting the KV cache strides.
//
// Keeping each architecture in its own namespace makes the mangled names
// disjoint, so the two libraries can never cross-bind. Do not move any of these
// declarations back to global namespace.
namespace vllm::xpu::xe3 {
using namespace cute;

using _576 = cute::Int<576>;

using decode_policy_q8_h64_p64 = decode_policy_qpacked_head<_8, _64, _64>;
using decode_policy_q8_h96_p64 = decode_policy_qpacked_head<_8, _96, _64>;
using decode_policy_q8_h128_p64 = decode_policy_qpacked_head<_8, _128, _64>;
using decode_policy_q8_h192_p64 = decode_policy_qpacked_head<_8, _192, _64>;
using decode_policy_q8_h256_p64 = decode_policy_qpacked_head<_8, _256, _64>;
using decode_policy_q8_h512_p64 = decode_policy_qpacked_head<_8, _512, _64>;
using decode_policy_q16_h64_p64 = decode_policy_qpacked_head<_16, _64, _64>;
using decode_policy_q16_h96_p64 = decode_policy_qpacked_head<_16, _96, _64>;
using decode_policy_q16_h128_p64 = decode_policy_qpacked_head<_16, _128, _64>;
// head_dim 128, 17..32 rows per KV head (packed speculative decode, e.g.
// q_len 3..4 x GQA 8): one 32-row work-group reads each K/V tile once for all
// rows instead of two 16-row work-groups each streaming it. Subgroups are 4 (Q
// rows) x 2 (KV slices), so each keeps an 8 x 128 accumulator and cross-SG
// reduction SLM stays at 8 SGs x 8 x 128 x 4 B = 32 KB (both 16-bit Q and full
// fp8).
struct decode_policy_q32_h128_p64 : decode_policy_qpacked_head<_32, _128, _64> {
  using SubgroupLayoutQK = Layout<Shape<_4, _2, _1>>;
};
// head_dim 128, 33..64 rows per KV head (e.g. GQA 10 x q_len 4 or GQA 8 x
// q_len 5..8): 8 subgroups each own 8 Q rows and the full 64-wide KV tile
// (ReduceK = 1, no cross-SG SLM reduction). Full fp8 uses it too, switching to
// 4 subgroups of 16 Q rows on throughput-bound grids (split_q_rows); both
// layouts keep ReduceK = 1 and 0 KB SLM.
struct decode_policy_q64_h128_p64 : decode_policy_qpacked_head<_64, _128, _64> {
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
};
using decode_policy_q16_h192_p64 = decode_policy_qpacked_head<_16, _192, _64>;
// head_dim 256, more than 8 rows per KV head (GQA ratio, times spec_q_len for
// packed speculative decode; see paged_decode_xe3.cpp for the exceptions): one
// 16-row work-group reads each K/V tile once for 16 rows, where two 8-row
// work-groups would each stream it. Subgroups are 2 (Q rows) x 4 (KV
// slices), so each keeps the 8 x 256 accumulator of the 8-row policy (full
// fp8: 2 x 2, see fp8_decode_subgroup_layout).
struct decode_policy_q16_h256_p64 : decode_policy_qpacked_head<_16, _256, _64> {
  using SubgroupLayoutQK = Layout<Shape<_2, _4, _1>>;
};
// head_dim 256, 17..32 rows per KV head (packed speculative decode, e.g.
// Qwen3.8 24/4 q_len=3..4 or Qwen3.5/3.6 16/2 q_len=3..4): one 32-row
// work-group reads each K/V tile once instead of two 16-row work-groups
// re-reading K/V from DRAM. Subgroups are 4 (Q rows) x 4 (KV slices) = 16 SGs
// for 16-bit/FP8-KV (or 4 x 2 = 8 SGs for full fp8 via
// fp8_decode_subgroup_layout_t), with per-a_tile multi-pass SLM reduction
// keeping SLM <= 34 KiB (16-bit/FP8-KV) or <= 17 KiB (full fp8, 2 WGs/core).
struct decode_policy_q32_h256_p64 : decode_policy_qpacked_head<_32, _256, _64> {
  using SubgroupLayoutQK = Layout<Shape<_4, _4, _1>>;
};
// head_dim 256, 33..64 rows per KV head (q_len 5..8 x GQA 8): 8 subgroups each
// own 8 Q rows and the whole 64-wide KV tile (ReduceK = 1, no cross-SG SLM
// reduction), keeping the 8 x 256 accumulator of the 8-row policy.
struct decode_policy_q64_h256_p64 : decode_policy_qpacked_head<_64, _256, _64> {
  using SubgroupLayoutQK = Layout<Shape<_8, _1, _1>>;
};
using decode_policy_q16_h512_p64 = decode_policy_qpacked_head<_16, _512, _64>;
using decode_policy_q8_h576_p64 = decode_policy_qpacked_head<_8, _576, _64>;
using decode_policy_q16_h576_p64 = decode_policy_qpacked_head<_16, _576, _64>;

using decode_policy_q8_h64_p128 = decode_policy_qpacked_head<_8, _64, _128>;
using decode_policy_q8_h96_p128 = decode_policy_qpacked_head<_8, _96, _128>;
using decode_policy_q8_h128_p128 = decode_policy_qpacked_head<_8, _128, _128>;
using decode_policy_q8_h192_p128 = decode_policy_qpacked_head<_8, _192, _128>;
using decode_policy_q8_h256_p128 = decode_policy_qpacked_head<_8, _256, _128>;
using decode_policy_q8_h512_p128 = decode_policy_qpacked_head<_8, _512, _128>;
using decode_policy_q16_h64_p128 = decode_policy_qpacked_head<_16, _64, _128>;
using decode_policy_q16_h96_p128 = decode_policy_qpacked_head<_16, _96, _128>;
using decode_policy_q16_h128_p128 = decode_policy_qpacked_head<_16, _128, _128>;
using decode_policy_q16_h192_p128 = decode_policy_qpacked_head<_16, _192, _128>;
using decode_policy_q16_h256_p128 = decode_policy_qpacked_head<_16, _256, _128>;
using decode_policy_q16_h512_p128 = decode_policy_qpacked_head<_16, _512, _128>;
using decode_policy_q8_h576_p128 = decode_policy_qpacked_head<_8, _576, _128>;
using decode_policy_q16_h576_p128 = decode_policy_qpacked_head<_16, _576, _128>;

// page_size = 16
using decode_policy_q8_h64_p16 = decode_policy_qpacked_head<_8, _64, _16>;
using decode_policy_q8_h96_p16 = decode_policy_qpacked_head<_8, _96, _16>;
using decode_policy_q8_h128_p16 = decode_policy_qpacked_head<_8, _128, _16>;
using decode_policy_q8_h192_p16 = decode_policy_qpacked_head<_8, _192, _16>;
using decode_policy_q8_h256_p16 = decode_policy_qpacked_head<_8, _256, _16>;
using decode_policy_q8_h512_p16 = decode_policy_qpacked_head<_8, _512, _16>;
using decode_policy_q16_h64_p16 = decode_policy_qpacked_head<_16, _64, _16>;
using decode_policy_q16_h96_p16 = decode_policy_qpacked_head<_16, _96, _16>;
using decode_policy_q16_h128_p16 = decode_policy_qpacked_head<_16, _128, _16>;
using decode_policy_q16_h192_p16 = decode_policy_qpacked_head<_16, _192, _16>;
using decode_policy_q16_h256_p16 = decode_policy_qpacked_head<_16, _256, _16>;
using decode_policy_q16_h512_p16 = decode_policy_qpacked_head<_16, _512, _16>;

// page_size = 32
using decode_policy_q8_h64_p32 = decode_policy_qpacked_head<_8, _64, _32>;
using decode_policy_q8_h96_p32 = decode_policy_qpacked_head<_8, _96, _32>;
using decode_policy_q8_h128_p32 = decode_policy_qpacked_head<_8, _128, _32>;
using decode_policy_q8_h192_p32 = decode_policy_qpacked_head<_8, _192, _32>;
using decode_policy_q8_h256_p32 = decode_policy_qpacked_head<_8, _256, _32>;
using decode_policy_q8_h512_p32 = decode_policy_qpacked_head<_8, _512, _32>;
using decode_policy_q16_h64_p32 = decode_policy_qpacked_head<_16, _64, _32>;
using decode_policy_q16_h96_p32 = decode_policy_qpacked_head<_16, _96, _32>;
using decode_policy_q16_h128_p32 = decode_policy_qpacked_head<_16, _128, _32>;
using decode_policy_q16_h192_p32 = decode_policy_qpacked_head<_16, _192, _32>;
using decode_policy_q16_h256_p32 = decode_policy_qpacked_head<_16, _256, _32>;
using decode_policy_q16_h512_p32 = decode_policy_qpacked_head<_16, _512, _32>;

struct paged_decode_args_t {
  void* query;
  void* key;
  void* value;
  void* out;
  void* tem_out;
  void* softmax_lse_accum;
  void* block_table;
  void* cu_seqlens_q;
  void* cu_seqlens_k;
  int max_queries;
  int max_keys;
  int total_seqlen_q;
  int total_seqlen_k;
  void* q_scale = nullptr;
  void* k_scale = nullptr;
  void* v_scale = nullptr;
  float sm_scale;
  void* sm_sink;
  int batch_size;
  int num_heads_q;
  int num_heads_k;
  int head_size;
  int v_head_size;
  int max_blocks_per_seq;
  int block_size;
  int window_size_left = -1;
  int window_size_right = -1;
  bool is_varlen = false;
  bool is_paged = false;
  bool is_causal = false;
  bool is_local = false;
  bool is_sink = false;
  int num_kv_splits = 1;
  const int* splits_per_seq =
      nullptr;  // per-seq split counts; null => use global num_kv_splits
  const void* work_list =
      nullptr;        // DecodeWorkItem[total_wgs]; null => old grid
  int total_wgs = 0;  // sum(splits_per_seq); 0 => old grid
  // KV cache strides [num_blocks, block_size, num_heads_kv, head_size]
  int64_t k_stride_page = 0;
  int64_t k_stride_seq = 0;
  int64_t k_stride_heads = 0;
  int64_t v_stride_page = 0;
  int64_t v_stride_seq = 0;
  int64_t v_stride_heads = 0;
  // per-batch mask: true = prefill, false = decode; nullptr = process all
  void* is_prefill = nullptr;
  // Q strides. Varlen Q is [total_seq, num_heads_q, head_size]; non-varlen Q
  // is [batch, num_heads_q, seq, head_size]. The kernel always assumes the
  // head_size dim has stride 1 (checked at the API boundary). The other
  // strides are passed explicitly so non-contiguous Q (slice/permute/sliced
  // buffer) is supported. q_stride_batch is unused for varlen (batch=1) and
  // populated as 0 in that case.
  int64_t q_stride_seq = 0;
  int64_t q_stride_heads = 0;
  int64_t q_stride_batch = 0;
  int page_stride_elements = 0;
  // softmax_lse output [num_heads_q, total_seqlen_q] (nullptr if disabled).
  // Written by the FMHA kernel epilogue when num_kv_splits <= 1 (no reduce
  // pass), otherwise by the ReduceSplitK kernel.
  float* softmax_lse = nullptr;
  int lse_stride = 0;  // stride along the head dim (= total_seqlen_q)
  // Packed speculative decode (see DecodeFwdMainloop::Arguments). 1 = off.
  int spec_q_len = 1;
  // StreamingLLM attention-sink tokens: with a sliding window, the first
  // num_sink_tokens KV positions stay visible as well. 0 = off.
  int num_sink_tokens = 0;
  // Sequence-major split grid order (see DecodeTileScheduler::Params).
  bool split_seq_major = false;
  // Native unpacked varlen speculative decode: query and out are
  // [total_q, Hq_real, D] with per-request q_len from device cu_seqlens_q.
  bool unpacked_spec_q = false;
  int64_t o_stride_seq = 0;
  int64_t o_stride_heads = 0;
  // With unpacked_spec_q: query is the packed [batch, Hq * spec_q_len, D]
  // gather of the native query (left-aligned positions, zero padding).
  bool q_prepacked = false;
};

template <class FMHAKernel, class ReductionSplitKernel, bool isVarLen>
struct DecodeKernelLauncher {
  using StrideQ = typename FMHAKernel::StrideQ;
  using StrideK = typename FMHAKernel::StrideK;
  using StrideV = typename FMHAKernel::StrideV;
  using StrideO = typename FMHAKernel::StrideO;

  using ElementQ = typename FMHAKernel::ElementQ;
  using ElementK = typename FMHAKernel::ElementK;
  using ElementV = typename FMHAKernel::ElementV;
  using ElementO = typename FMHAKernel::ElementO;
  using ElementLSE = typename FMHAKernel::ElementLSE;

  using CollectiveMainloop = typename FMHAKernel::CollectiveMainloop;
  using ElementS = typename CollectiveMainloop::ElementS;

  using ProblemShapeType = cutlass::fmha::kernel::DecodeProblemShape<isVarLen>;
  using ProblemShapeTypeInit = cutlass::fmha::kernel::DecodeProblemShape<false>;

  /// Initialization
  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideO stride_O;
  StrideO stride_Oaccum;
  StrideO stride_softmax_lse_accum;

  int num_kv_splits;

  ProblemShapeType initialize(const paged_decode_args_t& args) {
    ProblemShapeType shape;
    ProblemShapeTypeInit shape_init;
    auto batch = shape.batch = shape_init.batch = args.batch_size;
    auto num_heads_q = shape.num_heads_q = shape_init.num_heads_q =
        args.num_heads_q;
    auto num_heads_kv = shape.num_heads_kv = shape_init.num_heads_kv =
        args.num_heads_k;
    auto head_size_qk = shape.head_size_qk = shape_init.head_size_qk =
        args.head_size;
    auto head_size_vo = shape.head_size_vo = shape_init.head_size_vo =
        args.v_head_size;

    if constexpr (isVarLen) {
      batch = shape_init.batch = 1;
      shape_init.seq_len_qo = args.total_seqlen_q;
      shape_init.seq_len_kv = args.total_seqlen_k;

      shape.seq_len_qo =
          cutlass::fmha::collective::VariableLength{args.max_queries};
      shape.seq_len_qo.cumulative_length =
          reinterpret_cast<int*>(args.cu_seqlens_q);
      shape.seq_len_kv =
          cutlass::fmha::collective::VariableLength{args.max_keys};
      shape.seq_len_kv.cumulative_length =
          reinterpret_cast<int*>(args.cu_seqlens_k);
    } else {
      shape.seq_len_qo = shape_init.seq_len_qo = args.max_queries;
      shape.seq_len_kv = shape_init.seq_len_kv = args.max_keys;
    }

    auto seq_len_qo = shape_init.seq_len_qo;
    auto seq_len_kv = shape_init.seq_len_kv;

    num_kv_splits = args.num_kv_splits;

    if (args.q_stride_seq > 0 || args.q_stride_heads > 0 ||
        args.q_stride_batch > 0) {
      // Use actual strides from the Q tensor (supports non-contiguous Q
      // such as strided row slices, permuted/transposed views, or slices
      // of a wider buffer). The head_dim stride is _1 and is enforced at
      // the API boundary.
      constexpr int64_t kIntMax =
          static_cast<int64_t>(std::numeric_limits<int>::max());
      TORCH_CHECK(
          args.q_stride_seq <= kIntMax && args.q_stride_heads <= kIntMax &&
              args.q_stride_batch <= kIntMax,
          "Q stride exceeds int32 max (",
          kIntMax,
          "): q_stride_seq=",
          args.q_stride_seq,
          " q_stride_heads=",
          args.q_stride_heads,
          " q_stride_batch=",
          args.q_stride_batch);
      stride_Q = StrideQ{
          static_cast<int>(args.q_stride_seq),
          _1{},
          static_cast<int>(args.q_stride_heads),
          static_cast<int>(args.q_stride_batch)};
    } else {
      stride_Q = cutlass::make_cute_packed_stride(
          StrideQ{},
          cute::make_shape(seq_len_qo, head_size_qk, num_heads_q, batch));
    }
    if (args.k_stride_seq > 0) {
      // Use actual strides from KV cache tensors (supports non-contiguous
      // layouts such as MLA combined KV cache)
      constexpr int64_t kIntMax =
          static_cast<int64_t>(std::numeric_limits<int>::max());
      TORCH_CHECK(
          args.k_stride_seq <= kIntMax && args.k_stride_heads <= kIntMax &&
              args.k_stride_page <= kIntMax && args.v_stride_seq <= kIntMax &&
              args.v_stride_heads <= kIntMax && args.v_stride_page <= kIntMax,
          "KV cache stride exceeds int32 max (",
          kIntMax,
          "): k_stride_seq=",
          args.k_stride_seq,
          " k_stride_heads=",
          args.k_stride_heads,
          " k_stride_page=",
          args.k_stride_page,
          " v_stride_seq=",
          args.v_stride_seq,
          " v_stride_heads=",
          args.v_stride_heads,
          " v_stride_page=",
          args.v_stride_page);
      stride_K = StrideK{
          static_cast<int>(args.k_stride_seq),
          _1{},
          static_cast<int>(args.k_stride_heads),
          static_cast<int>(args.k_stride_page)};
      stride_V = StrideV{
          _1{},
          static_cast<int>(args.v_stride_seq),
          static_cast<int>(args.v_stride_heads),
          static_cast<int>(args.v_stride_page)};
    } else {
      stride_K = cutlass::make_cute_packed_stride(
          StrideK{},
          cute::make_shape(seq_len_kv, head_size_qk, num_heads_kv, batch));
      stride_V = cutlass::make_cute_packed_stride(
          StrideV{},
          cute::make_shape(head_size_vo, seq_len_kv, num_heads_kv, batch));
    }
    stride_O = cutlass::make_cute_packed_stride(
        StrideO{},
        cute::make_shape(seq_len_qo, head_size_vo, num_heads_q, batch));
    stride_Oaccum = cutlass::make_cute_packed_stride(
        StrideO{},
        cute::make_shape(
            seq_len_qo, head_size_vo, num_heads_q * num_kv_splits, batch));

    stride_softmax_lse_accum = cutlass::make_cute_packed_stride(
        StrideO{},
        cute::make_shape(seq_len_qo, num_kv_splits, num_heads_q, batch));

    return shape;
  }

  cutlass::Status
  run(sycl::queue& queue,
      const paged_decode_args_t& args,
      const cutlass::KernelHardwareInfo& hw_info) {
    ProblemShapeType shape = initialize(args);

    typename FMHAKernel::Arguments arguments{
        {
            shape,
            reinterpret_cast<ElementQ*>(args.query),
            stride_Q,
            reinterpret_cast<ElementK*>(args.key),
            stride_K,
            reinterpret_cast<ElementV*>(args.value),
            stride_V,
            reinterpret_cast<ElementO*>(args.tem_out),
            stride_Oaccum,
            reinterpret_cast<ElementLSE*>(args.softmax_lse_accum),
            stride_softmax_lse_accum,
            reinterpret_cast<ElementQ*>(args.sm_sink),
            static_cast<const bool*>(args.is_prefill),
            args.splits_per_seq,
            args.softmax_lse,
            args.lse_stride,
            args.unpacked_spec_q,
            args.spec_q_len,
            args.o_stride_seq,
            args.o_stride_heads,
            args.q_prepacked,
        },
        {args.sm_scale,
         args.q_scale,
         args.k_scale,
         args.v_scale,
         static_cast<int*>(args.block_table),
         args.block_size,
         args.max_blocks_per_seq,
         args.total_seqlen_k,
         args.window_size_left,
         args.window_size_right,
         // page_stride_elements: physical stride between paged blocks in
         // seq-position units. It includes interleaved and cross-layer gaps.
         args.page_stride_elements,
         args.spec_q_len,
         args.num_heads_q / args.num_heads_k / args.spec_q_len,
         args.num_sink_tokens,
         args.unpacked_spec_q,
         args.q_stride_seq,
         args.q_stride_heads,
         args.q_prepacked},
        {},
        hw_info,
        args.num_kv_splits};

    typename ReductionSplitKernel::Arguments reduce_arg{
        {shape,
         reinterpret_cast<ElementO*>(args.out),
         stride_O,
         reinterpret_cast<ElementO*>(args.tem_out),
         stride_Oaccum,
         reinterpret_cast<ElementLSE*>(args.softmax_lse_accum),
         stride_softmax_lse_accum,
         args.window_size_left,
         static_cast<const bool*>(args.is_prefill),
         args.splits_per_seq,
         args.work_list != nullptr && args.total_wgs > 0,
         args.softmax_lse,
         args.lse_stride,
         args.num_sink_tokens,
         args.unpacked_spec_q,
         args.spec_q_len,
         args.o_stride_seq,
         args.o_stride_heads},
        hw_info,
        args.num_kv_splits};

    // Define device-global scratch memory
    size_t workspace_size = FMHAKernel::get_workspace_size(arguments);
    size_t reduce_workspace_size =
        ReductionSplitKernel::get_workspace_size(reduce_arg);
    cutlass::device_memory::allocation<uint8_t> workspace(
        workspace_size + reduce_workspace_size);

    if (!FMHAKernel::can_implement(arguments)) {
      std::cout << "Invalid Problem Size: " << args.batch_size << 'x'
                << args.num_heads_q << 'x' << args.max_queries << 'x'
                << args.max_keys << 'x' << args.head_size << 'x'
                << args.head_size << std::endl;
      return cutlass::Status::kErrorInvalidProblem;
    }

    // Initialize the workspace
    FMHAKernel::initialize_workspace(arguments, workspace.get());

    // Convert host-side arguments to device-side arguments to be passed to the
    // kernel
    auto params =
        FMHAKernel::to_underlying_arguments(arguments, workspace.get());
    auto reduce_params = ReductionSplitKernel::to_underlying_arguments(
        reduce_arg, workspace.get() + workspace_size);

    // Compact grid: patch scheduler params with work_list if available
    if (args.work_list != nullptr && args.total_wgs > 0) {
      params.scheduler.work_list =
          reinterpret_cast<const cutlass::fmha::kernel::DecodeWorkItem*>(
              args.work_list);
      params.scheduler.total_wgs = args.total_wgs;
      // Override grid.z to compact size
      params.scheduler.grid.z = args.total_wgs * args.num_heads_k;
    }

    if (args.split_seq_major && args.work_list == nullptr) {
      cutlass::fmha::kernel::DecodeTileScheduler::set_split_seq_major(
          params.scheduler, args.num_heads_k);
    }

    ReductionSplitKernel::initialize_workspace(
        reduce_arg, workspace.get() + workspace_size);
    const int64_t kv_token_stride_bytes = std::max<int64_t>(
        args.k_stride_seq * int64_t{sizeof(ElementK)},
        args.v_stride_seq * int64_t{sizeof(ElementV)});
    run(queue,
        params,
        reduce_params,
        args.num_kv_splits > 1,
        kv_token_stride_bytes);

    return cutlass::Status::kSuccess;
  }

  static void
  run(sycl::queue& queue,
      typename FMHAKernel::Params params,
      typename ReductionSplitKernel::Params reduce_params,
      bool need_reduce,
      int64_t kv_token_stride_bytes = 0) {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

    dim3 const block = FMHAKernel::get_block_shape();
    dim3 grid = FMHAKernel::get_grid_shape(params);

    // cute::print("Launching FMHAKernel with grid: "); cute::print("%d x %d x
    // %d ", grid.x, grid.y, grid.z); cute::print("and block: ");
    // cute::print("%d x %d x %d\n", block.x, block.y, block.z);

    // configure smem size and carveout
    int smem_size = FMHAKernel::SharedStorageSize;
    bool use_persistent = false;
    if constexpr (FMHAKernel::kTunedDecode) {
      // Cap work-groups per Xe core (paged_decode_tuning.h). For eligible q8
      // non-FP8 kernels, enforce multi-wave caps via a specialized persistent
      // kernel (capped grid.z, zero dummy SLM) so the L1 cache is not given
      // up to dummy SLM.
      const auto device = queue.get_device();
      const int local_mem_size = static_cast<int>(
          device.get_info<sycl::info::device::local_mem_size>());
      const int num_xe_cores =
          device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
          device.get_info<
              sycl::ext::intel::info::device::gpu_subslices_per_slice>();
      constexpr int kv_tile = get<1>(typename FMHAKernel::TileShapeQK{});
      int max_seqlen_kv = params.kernel.shape.seq_len_kv;
      if constexpr (CollectiveMainloop::LocalMask) {
        // A sliding window bounds the KV a work-group streams; match the
        // host split heuristic (flash_api.cpp), which sees the same length.
        max_seqlen_kv = static_cast<int>(std::min<int64_t>(
            max_seqlen_kv,
            int64_t{params.mainloop.window_size_left} + 1 +
                params.mainloop.num_sink_tokens));
      }
      const int kv_tiles =
          static_cast<int>((int64_t{max_seqlen_kv} + kv_tile - 1) / kv_tile);
      const int64_t total_grid_wgs =
          int64_t{grid.x} * int64_t{grid.y} * int64_t{grid.z};
      const int wgs_per_core = vllm::xpu::paged_decode_tuning::occupancy_cap(
          FMHAKernel::kHeadDimBucket,
          FMHAKernel::kPrecision,
          cute::ceil_div(
              kv_tiles, std::max(params.scheduler.num_kv_splits_, 1)),
          total_grid_wgs,
          num_xe_cores,
          grid.y,
          FMHAKernel::SGPerWG::value,
          kv_token_stride_bytes);
      const int max_wgs_per_core =
          std::max(1, 32 / std::max(1, int{FMHAKernel::SGPerWG::value}));
      // Compact WorkList grids have variable per-WG tile counts, so a
      // multi-wave SLM cap amplifies ragged tail waves; skip dummy SLM
      // whenever a WorkList grid fits inside one hardware wave.
      const bool skip_worklist_slm =
          params.scheduler.work_list != nullptr &&
          total_grid_wgs <= int64_t{num_xe_cores} * max_wgs_per_core;
      if (wgs_per_core > 0 && !skip_worklist_slm) {
        // Token-major packed FP8-KV with Hkv <= 2 (packed_kv_prefetch) suffers
        // strided bank conflicts if the HW dispatcher packs >4 WGs onto one
        // Xe core without SLM; head-major (lb2hnc, lbhn2c) and 16-bit/SWA
        // caches do not.
        const bool is_packed_fp8kv_small_hkv =
            FMHAKernel::kPrecision ==
                vllm::xpu::paged_decode_tuning::Precision::kFp8KV &&
            params.kernel.shape.num_heads_kv <= 2 &&
            get<0>(params.kernel.dK) >=
                2 * FMHAKernel::CollectiveMainloop::kHeadDim &&
            get<2>(params.kernel.dK) <= get<0>(params.kernel.dK);
        const int xy = std::max<int>(
            1, static_cast<int>(grid.x) * static_cast<int>(grid.y));
        const int cap_z = std::max<int>(1, (num_xe_cores * wgs_per_core) / xy);
        if constexpr (
            FMHAKernel::kCanSpecializePersistent && !FMHAKernel::Persistent) {
          if (!is_packed_fp8kv_small_hkv) {
            if (static_cast<int>(grid.z) > cap_z) {
              params.scheduler.total_grid_z = static_cast<int>(grid.z);
              grid.z = static_cast<uint32_t>(cap_z);
              use_persistent = true;
            }
          } else {
            smem_size =
                std::max(smem_size, (local_mem_size / wgs_per_core) & ~1023);
          }
        } else {
          smem_size =
              std::max(smem_size, (local_mem_size / wgs_per_core) & ~1023);
        }
      }
    }

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    // Launch parameters depend on whether SYCL compiler supports work-group
    // scratch memory extension
    compat::experimental::launch_properties launch_props{
        syclex::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
        syclex::sub_group_size<cute::intel::sg_size>,
        intelex::maximum_registers<VLLM_GRF_SIZE>};
    compat::experimental::launch_policy policy{
        sycl_grid, sycl_block, launch_props, kernel_props};
    if constexpr (
        FMHAKernel::kCanSpecializePersistent && !FMHAKernel::Persistent) {
      if (use_persistent) {
        using PersistentKernel = cutlass::fmha::kernel::XeFMHAFwdSplitKVKernel<
            typename FMHAKernel::ProblemShape,
            typename FMHAKernel::CollectiveMainloop,
            typename FMHAKernel::CollectiveEpilogue,
            typename FMHAKernel::TileScheduler,
            FMHAKernel::LargeSurface,
            true>;
        auto p_params = PersistentKernel::from_params(params);
        compat::experimental::launch<cutlass::device_kernel<PersistentKernel>>(
            policy, queue, p_params);
      } else {
        compat::experimental::launch<cutlass::device_kernel<FMHAKernel>>(
            policy, queue, params);
      }
    } else {
      compat::experimental::launch<cutlass::device_kernel<FMHAKernel>>(
          policy, queue, params);
    }

    // event.wait();

    if (need_reduce) {
      dim3 const reduce_grid =
          ReductionSplitKernel::get_grid_shape(reduce_params);
      int reduce_smem_size = ReductionSplitKernel::SharedStorageSize;
      const auto reduce_block = ReductionSplitKernel::get_block_shape();
      const auto reduce_sycl_block =
          compat::dim3(reduce_block.x, reduce_block.y, reduce_block.z);
      const auto reduce_sycl_grid =
          compat::dim3(reduce_grid.x, reduce_grid.y, reduce_grid.z);
      compat::experimental::launch_properties launch_props_reduce{
          syclex::work_group_scratch_size(reduce_smem_size),
      };
      if constexpr (ReductionSplitKernel::kSubgroupCombine) {
        // A handful of registers per work-item: the default GRF mode keeps
        // more threads resident than the FMHA kernel's 512-GRF mode.
        compat::experimental::kernel_properties reduce_kernel_props{
            syclex::sub_group_size<cute::intel::sg_size>};
        compat::experimental::launch_policy reduce_policy{
            reduce_sycl_grid,
            reduce_sycl_block,
            launch_props_reduce,
            reduce_kernel_props};
        compat::experimental::launch<
            cutlass::device_kernel<ReductionSplitKernel>>(
            reduce_policy, queue, reduce_params);
        return;
      }
      compat::experimental::launch_policy reduce_policy{
          reduce_sycl_grid,
          reduce_sycl_block,
          launch_props_reduce,
          kernel_props};

      compat::experimental::launch<
          cutlass::device_kernel<ReductionSplitKernel>>(
          reduce_policy, queue, reduce_params);
      // reduce_event.wait();
    }
  }
};

template <
    typename TileShapeQK,
    typename TileShapePV,
    typename TileShapeOutput,
    typename SubgroupLayoutQK,
    typename SubgroupLayoutPV_, /* void -> default */
    int PipelineStages,
    bool Causal = false,
    bool Local = false,
    bool Sink = false,
    typename ElementQ = bfloat16_t,
    typename ElementK = bfloat16_t,
    typename ElementV = bfloat16_t,
    typename ElementO = float,
    typename MMAOperation_ = void, /* void -> default */
    typename StrideQ = Stride<int, _1, int, int>,
    typename StrideK = Stride<int, _1, int, int>,
    typename StrideV = Stride<_1, int, int, int>,
    typename StrideO = Stride<int, _1, int, int>,
    typename StrideOaccum = Stride<int, _1, int, int>,
    typename GmemTiledCopyQ = void, /* void -> default block 2D */
    typename GmemTiledCopyK = void,
    typename GmemTiledCopyV = void,
    typename GmemTiledCopyO = void>
struct PagedDecodeConfig {
  static constexpr int SGTileQ =
      get<0>(shape_div(TileShapeQK{}, shape(SubgroupLayoutQK{})))();
  using MMAOperation = cute::conditional_t<
      is_void_v<MMAOperation_>,
      XE_DPAS_TT<cute::gcd(SGTileQ, 8), float, ElementQ>,
      MMAOperation_>;
  using SubgroupLayoutPV = cute::conditional_t<
      is_void_v<SubgroupLayoutPV_>,
      decltype(cutlass::fmha::collective::get_sg_layout_pv(SubgroupLayoutQK{})),
      SubgroupLayoutPV_>;

  template <class Scheduler>
  static void run(sycl::queue& queue, const paged_decode_args_t& args) {
    constexpr bool VarLen = true;
    constexpr bool Paged = true;
    cutlass::KernelHardwareInfo hw_info{};

    using ProblemShapeType = cutlass::fmha::kernel::DecodeProblemShape<VarLen>;

    using TiledMMAQK = typename TiledMMAHelper<
        MMA_Atom<MMAOperation>,
        Layout<TileShapeQK>,
        SubgroupLayoutQK>::TiledMMA;
    using TiledMMAPV = typename TiledMMAHelper<
        MMA_Atom<MMAOperation>,
        Layout<TileShapePV>,
        SubgroupLayoutPV>::TiledMMA;

    static_assert(
        get<0>(TileShapeOutput{}) == get<0>(TileShapePV{}),
        "Output tile and P*V tile have different sizes in Q dimension");
    constexpr int VTiles = get<1>(TileShapeOutput{}) / get<1>(TileShapePV{});

    auto make_dummy_tensor = [&](auto val, auto stride) {
      return make_tensor(
          make_gmem_ptr(&val),
          make_layout(repeat<rank_v<decltype(stride)>>(1), stride));
    };

    using TensorQ = decltype(make_dummy_tensor(ElementQ{}, StrideQ{}));
    using TensorK = decltype(make_dummy_tensor(ElementK{}, StrideK{}));
    using TensorV = decltype(make_dummy_tensor(ElementV{}, StrideV{}));
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideOaccum{}));
    using TensorLSE = decltype(make_dummy_tensor(float{}, StrideO{}));

    // Mainloop
    using MainloopDispatchPolicy = cutlass::fmha::XeDefault<PipelineStages>;
    using CollectiveMainloop = cutlass::fmha::collective::DecodeFwdMainloop<
        MainloopDispatchPolicy,
        Paged,
        Causal,
        TiledMMAQK,
        TiledMMAPV,
        VTiles,
        TensorQ,
        TensorK,
        TensorV,
        GmemTiledCopyQ,
        GmemTiledCopyK,
        GmemTiledCopyV,
        Local>;

    // Epilogue
    using CollectiveEpilogue = cutlass::fmha::collective::DecodeFwdEpilogue<
        CollectiveMainloop,
        TileShapeOutput,
        TensorO,
        TensorLSE,
        void,
        Sink>;

    using FMHAKernel = cutlass::fmha::kernel::XeFMHAFwdSplitKVKernel<
        ProblemShapeType,
        CollectiveMainloop,
        CollectiveEpilogue,
        Scheduler>;

    using ReduceSplitKernel = cutlass::fmha::kernel::ReduceSplitK<
        ProblemShapeType,
        cutlass::fmha::kernel::XeReduceSplitKTileScheduler,
        cutlass::fmha::kernel::decode_reduce_traits_t<FMHAKernel>>;

    // A K/V pool taller than one Xe 2D block-load surface needs the kernel
    // variant that splits it into sub-surfaces. The split-K reduction does not
    // read K/V, so both variants share it.
    if (args.total_seqlen_k > cutlass::fmha::collective::kXeMaxSurfaceRows ||
        args.page_stride_elements % get<1>(TileShapeQK{}) != 0) {
      using LargeSurfaceKernel = cutlass::fmha::kernel::XeFMHAFwdSplitKVKernel<
          ProblemShapeType,
          CollectiveMainloop,
          CollectiveEpilogue,
          Scheduler,
          true>;
      DecodeKernelLauncher<LargeSurfaceKernel, ReduceSplitKernel, VarLen>
          launcher;
      launcher.run(queue, args, hw_info);
      return;
    }

    DecodeKernelLauncher<FMHAKernel, ReduceSplitKernel, VarLen> launcher;

    launcher.run(queue, args, hw_info);
  }

  static void
  kernel_dispatch(sycl::queue& queue, const paged_decode_args_t& args) {
    return run<cutlass::fmha::kernel::DecodeTileScheduler>(queue, args);
  }
};

// fp8 P*V GEMM needs the contraction depth per subgroup to be a multiple of the
// fp8 DPAS atom K (= 32). The decode policies split the kv tile across
// subgroups (SubgroupLayoutQK = <_1, kvSplit, _1>), so for fp8 we re-derive the
// kv split such that (kv_tile / kvSplit) == 32, i.e. each subgroup owns exactly
// one fp8 K block. This makes the fp8 P operand fully populated (no broadcast),
// which is required for a correct fp8 P*V GEMM.
//
//   kv_tile == 32  -> kvSplit = 1
//   kv_tile == 64  -> kvSplit = 2
//   kv_tile == 128 -> kvSplit = 4
//
// The policy's split of the Q rows across subgroups (SubgroupLayoutQK[0]) is
// kept, e.g. 2 x 2 subgroups for decode_policy_q16_h256_p64.
//
// kv_tile == 16 cannot reach K = 32 within a single tile; those policies are
// rejected for fp8 by the kPVContract % 32 guard in the dispatch below, so the
// (clamped) layout produced here is never instantiated for them.
template <typename ShapeQK, typename SubgroupLayoutQK, int QSplitOverride = 0>
struct fp8_decode_subgroup_layout {
  static constexpr int kQPacked = cute::size<0>(ShapeQK{});
  static constexpr int kKvTile = cute::size<1>(ShapeQK{});
  // Keep kKvSplit = 1 on 64-row tiles (64 KV tokens/SG = two 32-deep fp8 DPAS
  // blocks) so ReduceK == 1 avoids a >= 64 KB cross-SG SLM allocation.
  static constexpr int kKvSplit =
      (kQPacked >= 64) ? 1 : ((kKvTile >= 32) ? (kKvTile / 32) : 1);
  static constexpr int kQSplit =
      (QSplitOverride > 0) ? QSplitOverride : cute::size<0>(SubgroupLayoutQK{});
  using type =
      cute::Layout<cute::Shape<cute::C<kQSplit>, cute::C<kKvSplit>, cute::_1>>;
};

template <typename ShapeQK, typename SubgroupLayoutQK, int QSplitOverride = 0>
using fp8_decode_subgroup_layout_t = typename fp8_decode_subgroup_layout<
    ShapeQK,
    SubgroupLayoutQK,
    QSplitOverride>::type;

// bf16 Q with an fp8 KV cache on 8-row-per-subgroup tuned tiles
// (decode_policy_q16_h256_p64 and decode_policy_q8_h128_p64): fp8 -> bf16
// takes over three times the ALU instructions of fp8 -> fp16 on XE3, so run
// both GEMMs in fp16 with a range-guarded hoisted Q (see NarrowQToHalf in
// DecodeFwdMainloop). Never enable on 16-row-per-subgroup tiles, where fp16
// MMA with fp8 KV hangs on XE3 (see paged_decode_xe3.cpp).
template <typename decode_policy>
inline constexpr bool kUseHalfMmaForFp8Kv =
    (cute::size<0>(typename decode_policy::SubgroupLayoutQK{}) > 1) ||
    (cute::size<0>(typename decode_policy::ShapeQK{}) == 8 &&
     cute::size<1>(typename decode_policy::ShapeOut{}) == 128 &&
     cute::size<1>(typename decode_policy::ShapeQK{}) == 64);

template <typename decode_policy>
struct fp8_kv_mma_selector {
  static constexpr int kSGTileQ =
      cute::size<0>(typename decode_policy::ShapeQK{}) /
      cute::size<0>(typename decode_policy::SubgroupLayoutQK{});
  static_assert(
      !kUseHalfMmaForFp8Kv<decode_policy> || kSGTileQ <= 8,
      "fp16 MMA with fp8 KV must not be enabled on 16-row-per-subgroup tiles");
  using type = cute::conditional_t<
      kUseHalfMmaForFp8Kv<decode_policy>,
      XE_DPAS_TT<cute::gcd(kSGTileQ, 8), float, half_t>,
      void>;
};

template <typename decode_policy>
using fp8_kv_mma_t = typename fp8_kv_mma_selector<decode_policy>::type;

// Template function for explicit instantiation
template <
    typename decode_policy,
    bool Causal,
    bool Local,
    bool Sink,
    bool FullFp8>
void decode_policy_dispatch_impl(
    sycl::queue& queue,
    CutlassQKType& cuQKType,
    const paged_decode_args_t& args) {
  const int PipelineStages = 1;
  if constexpr (!FullFp8) {
    // Existing Q dtypes, including FP8 KV-cache combinations.
    if (cuQKType.q_type == CutlassDType::half) {
      if (cuQKType.k_type == CutlassDType::half) {
        return PagedDecodeConfig<
            typename decode_policy::ShapeQK,
            typename decode_policy::ShapePV,
            typename decode_policy::ShapeOut,
            typename decode_policy::SubgroupLayoutQK,
            void,
            PipelineStages,
            Causal,
            Local,
            Sink,
            half_t,
            half_t,
            half_t,
            half_t>::kernel_dispatch(queue, args);
      } else if (cuQKType.k_type == CutlassDType::float8_e4m3) {
        return PagedDecodeConfig<
            typename decode_policy::ShapeQK,
            typename decode_policy::ShapePV,
            typename decode_policy::ShapeOut,
            typename decode_policy::SubgroupLayoutQK,
            void,
            PipelineStages,
            Causal,
            Local,
            Sink,
            half_t,
            float_e4m3_t,
            float_e4m3_t,
            half_t>::kernel_dispatch(queue, args);
      } else if (cuQKType.k_type == CutlassDType::float8_e5m2) {
        return PagedDecodeConfig<
            typename decode_policy::ShapeQK,
            typename decode_policy::ShapePV,
            typename decode_policy::ShapeOut,
            typename decode_policy::SubgroupLayoutQK,
            void,
            PipelineStages,
            Causal,
            Local,
            Sink,
            half_t,
            float_e5m2_t,
            float_e5m2_t,
            half_t>::kernel_dispatch(queue, args);
      }
    } else if (cuQKType.q_type == CutlassDType::bfloat16) {
      if (cuQKType.k_type == CutlassDType::bfloat16) {
        return PagedDecodeConfig<
            typename decode_policy::ShapeQK,
            typename decode_policy::ShapePV,
            typename decode_policy::ShapeOut,
            typename decode_policy::SubgroupLayoutQK,
            void,
            PipelineStages,
            Causal,
            Local,
            Sink,
            bfloat16_t,
            bfloat16_t,
            bfloat16_t,
            bfloat16_t>::kernel_dispatch(queue, args);
      } else if (
          cuQKType.k_type == CutlassDType::float8_e4m3 ||
          cuQKType.k_type == CutlassDType::float8_e5m2) {
        // On decode_policy_q8_h256_p64 (GQA <= 8, head_dim 256, page >= 64),
        // token-major KV caches (k_stride_heads <= k_stride_seq, including
        // vLLM's default [num_blocks, block_size, kv_heads, 2 * head_dim]
        // layout) and compact WorkList variable-length split-K launches decode
        // faster with fp16 MMA + hoisted fp16 Q, whereas uniform head-major
        // caches (k_stride_heads > k_stride_seq, e.g. lb2hnc and lbhn2c
        // without work_list) run faster with bf16 MMA.
        constexpr bool kStrideAwareHalfMma =
            cute::size<0>(typename decode_policy::ShapeQK{}) == 8 &&
            cute::size<1>(typename decode_policy::ShapeOut{}) == 256 &&
            cute::size<1>(typename decode_policy::ShapeQK{}) == 64 &&
            cute::size<0>(typename decode_policy::SubgroupLayoutQK{}) == 1;
        // On decode_policy_q16_h128_p64, SubgroupLayoutQK defaults to <_1, _4,
        // _1> (16 Q rows per subgroup), which cannot use fp16 MMA on XE3 and
        // falls back to slow fp8->bf16 conversion without hoisted Q. Splitting
        // into <_2, _2, _1> (4 subgroups, 8 Q rows x 32 KV tokens per subgroup,
        // 16 KB SLM) keeps 4 subgroups/WG while enabling fp16 MMA + hoisted Q.
        constexpr bool kSplitQ16H128Fp8Kv =
            cute::size<0>(typename decode_policy::ShapeQK{}) == 16 &&
            cute::size<1>(typename decode_policy::ShapeOut{}) == 128 &&
            cute::size<1>(typename decode_policy::ShapeQK{}) == 64 &&
            cute::size<0>(typename decode_policy::SubgroupLayoutQK{}) == 1;
        using Fp8KvSubgroupLayout = cute::conditional_t<
            kSplitQ16H128Fp8Kv,
            Layout<Shape<_2, _2, _1>>,
            typename decode_policy::SubgroupLayoutQK>;
        using Fp8KvMma = cute::conditional_t<
            kSplitQ16H128Fp8Kv,
            XE_DPAS_TT<8, float, half_t>,
            fp8_kv_mma_t<decode_policy>>;
        auto dispatch_bf16_fp8kv = [&]<typename ElemKV>() {
          if constexpr (kStrideAwareHalfMma) {
            const bool is_token_major =
                args.k_stride_heads <= args.k_stride_seq;
            if (args.is_paged &&
                (args.work_list != nullptr ||
                 (is_token_major && (args.k_stride_seq >= 2 * args.head_size ||
                                     args.k_stride_heads <= args.head_size)))) {
              return PagedDecodeConfig<
                  typename decode_policy::ShapeQK,
                  typename decode_policy::ShapePV,
                  typename decode_policy::ShapeOut,
                  typename decode_policy::SubgroupLayoutQK,
                  void,
                  PipelineStages,
                  Causal,
                  Local,
                  Sink,
                  bfloat16_t,
                  ElemKV,
                  ElemKV,
                  bfloat16_t,
                  XE_DPAS_TT<8, float, half_t>>::kernel_dispatch(queue, args);
            }
          }
          return PagedDecodeConfig<
              typename decode_policy::ShapeQK,
              typename decode_policy::ShapePV,
              typename decode_policy::ShapeOut,
              Fp8KvSubgroupLayout,
              void,
              PipelineStages,
              Causal,
              Local,
              Sink,
              bfloat16_t,
              ElemKV,
              ElemKV,
              bfloat16_t,
              Fp8KvMma>::kernel_dispatch(queue, args);
        };
        if (cuQKType.k_type == CutlassDType::float8_e4m3) {
          return dispatch_bf16_fp8kv.template operator()<float_e4m3_t>();
        }
        return dispatch_bf16_fp8kv.template operator()<float_e5m2_t>();
      }
    }
  } else {
#if defined(SYCL_INTEL_TARGET) && (SYCL_INTEL_TARGET == 35)
    // ---------------------------------------------------------------------------
    // Full FP8 attention (XE3 only): fp8 Q/K/V -> fp8 Q*K and P*V GEMMs.
    //
    // When the query is fp8, the entire attention runs in fp8: Q/K/V are loaded
    // as fp8 and fed directly into the fp8 DPAS MMAs, and the softmax output P
    // is packed back to fp8 for the P*V GEMM (see reorder_to_P in
    // chunk_prefill_mainloop.hpp). The per-tensor q_scale is fused into the
    // softmax scale inside the kernel (alongside k_scale); v_scale is applied
    // as a post-loop output rescale. The output (temp_out) precision is carried
    // by o_type.
    //
    // The fp8 DPAS atom has a contraction depth of 32 (vs 16 for bf16/fp16), so
    // the P*V contraction tile (ShapePV[2] == kv_tile) must be a multiple
    // of 32. This excludes page_size 16; use page_size >= 32 for fp8.
    // Instantiated only in the generated *_fp8_ translation units.
    if (cuQKType.q_type == CutlassDType::float8_e4m3 ||
        cuQKType.q_type == CutlassDType::float8_e5m2) {
      constexpr int kQPacked = cute::size<0>(typename decode_policy::ShapeQK{});
      constexpr int kHeadDim =
          cute::size<1>(typename decode_policy::ShapeOut{});
      if constexpr (kHeadDim != 128 && kHeadDim != 256) {
        TORCH_CHECK(
            false,
            "Full fp8 paged_decode only supports head dimension 128 or 256.");
      } else if constexpr (
          kQPacked > 16 && kHeadDim != 128 &&
          !(kHeadDim == 256 && (kQPacked == 32 || kQPacked == 64))) {
        TORCH_CHECK(
            false,
            "Full fp8 > 16-row paged_decode only supports head dimension 128 "
            "or 32/64x256.");
      } else {
        constexpr int kPVContract =
            cute::size<2>(typename decode_policy::ShapePV{});
        if constexpr (kPVContract % 32 == 0) {
          TORCH_CHECK(
              cuQKType.q_type == cuQKType.k_type,
              "Full fp8 paged_decode requires Q and K/V to share the same fp8 "
              "type (both e4m3 or both e5m2).");
          // Full fp8 16/32/64x128 p64 without sink: adaptive 16-row-per-SG
          // (throughput-bound grids) vs 8-row-per-SG (latency-bound grids,
          // <= 4 work-groups per Xe core). On 64x128, kKvSplit = 1 (64 KV
          // tokens = two 32-deep fp8 DPAS blocks per SG) keeps SLM at 0 KB.
          // Instantiate the 16-row-per-SG kernel BEFORE the 8-row-per-SG
          // kernel so IGC preserves identical register allocation on 16x128.
          constexpr bool kCanSplitFp8QRows =
              (kQPacked == 16 || kQPacked == 32 || kQPacked == 64) &&
              kHeadDim == 128 && kPVContract == 64 &&
              (kQPacked > 16 ||
               cute::size<0>(typename decode_policy::SubgroupLayoutQK{}) ==
                   1) &&
              !Sink;
          auto dispatch_fp8 = [&]<typename ElemFP8, typename ElemO>() {
            if constexpr (kCanSplitFp8QRows) {
              const auto dev = queue.get_device();
              const int num_xe_cores =
                  dev.get_info<sycl::ext::intel::info::device::gpu_slices>() *
                  dev.get_info<sycl::ext::intel::info::device::
                                   gpu_subslices_per_slice>();
              const int64_t q_wgs =
                  (args.num_heads_q / args.num_heads_k + kQPacked - 1) /
                  kQPacked;
              const int64_t z_wgs =
                  (args.work_list != nullptr && args.total_wgs > 0)
                      ? int64_t{args.total_wgs} * args.num_heads_k
                      : int64_t{args.batch_size} * args.num_heads_k *
                            std::max(args.num_kv_splits, 1);
              if (!vllm::xpu::paged_decode_tuning::split_q_rows(
                      q_wgs * z_wgs, num_xe_cores)) {
                return PagedDecodeConfig<
                    typename decode_policy::ShapeQK,
                    typename decode_policy::ShapePV,
                    typename decode_policy::ShapeOut,
                    fp8_decode_subgroup_layout_t<
                        typename decode_policy::ShapeQK,
                        typename decode_policy::SubgroupLayoutQK,
                        kQPacked / 16>,
                    void,
                    PipelineStages,
                    Causal,
                    Local,
                    Sink,
                    ElemFP8,
                    ElemFP8,
                    ElemFP8,
                    ElemO>::kernel_dispatch(queue, args);
              }
              return PagedDecodeConfig<
                  typename decode_policy::ShapeQK,
                  typename decode_policy::ShapePV,
                  typename decode_policy::ShapeOut,
                  fp8_decode_subgroup_layout_t<
                      typename decode_policy::ShapeQK,
                      typename decode_policy::SubgroupLayoutQK,
                      kQPacked / 8>,
                  void,
                  PipelineStages,
                  Causal,
                  Local,
                  Sink,
                  ElemFP8,
                  ElemFP8,
                  ElemFP8,
                  ElemO>::kernel_dispatch(queue, args);
            } else {
              return PagedDecodeConfig<
                  typename decode_policy::ShapeQK,
                  typename decode_policy::ShapePV,
                  typename decode_policy::ShapeOut,
                  fp8_decode_subgroup_layout_t<
                      typename decode_policy::ShapeQK,
                      typename decode_policy::SubgroupLayoutQK>,
                  void,
                  PipelineStages,
                  Causal,
                  Local,
                  Sink,
                  ElemFP8,
                  ElemFP8,
                  ElemFP8,
                  ElemO>::kernel_dispatch(queue, args);
            }
          };
          if (cuQKType.q_type == CutlassDType::float8_e4m3) {
            if (cuQKType.o_type == CutlassDType::half) {
              return dispatch_fp8.template operator()<float_e4m3_t, half_t>();
            }
            return dispatch_fp8.template operator()<float_e4m3_t, bfloat16_t>();
          }
          if (cuQKType.o_type == CutlassDType::half) {
            return dispatch_fp8.template operator()<float_e5m2_t, half_t>();
          }
          return dispatch_fp8.template operator()<float_e5m2_t, bfloat16_t>();
        } else {
          TORCH_CHECK(
              false,
              "Full fp8 paged_decode requires the P*V contraction tile "
              "(page sub-tile) to be a multiple of 32; use page_size >= 32.");
        }
      }
    }
#endif
  }
  TORCH_CHECK(
      false,
      "Unsupported Q/KV dtype combination for paged_decode kernel: q_type=",
      static_cast<int>(cuQKType.q_type),
      " k_type=",
      static_cast<int>(cuQKType.k_type));
}

}  // namespace vllm::xpu::xe3
