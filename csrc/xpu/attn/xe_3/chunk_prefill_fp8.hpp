#pragma once

// Full-fp8 (fp8 Q/K/V) chunk prefill. Isolated copy of the launcher/config in
// chunk_prefill.hpp built on the *_fp8 mainloop/epilogue/kernel/scheduler
// headers; only included by the generated *_fp8_* translation units, so
// changes here cannot affect the bf16/fp16 chunk-prefill kernels.

#include "cutlass/epilogue/collective/default_epilogue.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "csrc/xpu/attn/fmha_fusion.hpp"
#include "cutlass/util/packed_stride.hpp"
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

#include "collective/chunk_prefill_fp8_scheduler.hpp"
#include "collective/chunk_prefill_fp8_epilogue.hpp"
#include "kernel/chunk_prefill_fp8_kernel.hpp"

#include "csrc/xpu/attn/fmha_utils.hpp"
#include "chunk_prefill_common.hpp"

namespace vllm::xpu::xe3 {
namespace fp8 {
using namespace cute;

inline int64_t num_xe_cores(sycl::queue& queue) {
  const sycl::device dev = queue.get_device();
  return int64_t(dev.get_info<sycl::ext::intel::info::device::gpu_slices>()) *
         dev.get_info<
             sycl::ext::intel::info::device::gpu_subslices_per_slice>();
}

template <class FMHAKernel, bool isVarLen>
struct KernelLauncher {
  using StrideQ = typename FMHAKernel::StrideQ;
  using StrideK = typename FMHAKernel::StrideK;
  using StrideV = typename FMHAKernel::StrideV;
  using StrideO = typename FMHAKernel::StrideO;

  using ElementQ = typename FMHAKernel::ElementQ;
  using ElementK = typename FMHAKernel::ElementK;
  using ElementV = typename FMHAKernel::ElementV;
  using ElementO = typename FMHAKernel::ElementO;

  using CollectiveMainloop = typename FMHAKernel::CollectiveMainloop;
  using ElementS = typename CollectiveMainloop::ElementS;

  using ProblemShapeType = cutlass::fmha::kernel::FMHAProblemShape<isVarLen>;
  using ProblemShapeTypeInit = cutlass::fmha::kernel::FMHAProblemShape<false>;

  /// Initialization
  StrideQ stride_Q;
  StrideK stride_K;
  StrideV stride_V;
  StrideO stride_O;

  ProblemShapeType initialize(const chunk_prefill_args_t& args) {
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
        args.head_size;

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

    // Use actual tensor strides instead of packed strides
    stride_Q = StrideQ{};
    get<0>(stride_Q) = args.q_stride_seq;
    get<2>(stride_Q) = args.q_stride_heads;
    get<3>(stride_Q) = args.q_stride_batch;

    stride_K = StrideK{};
    get<0>(stride_K) = args.k_stride_seq;
    get<2>(stride_K) = args.k_stride_heads;
    get<3>(stride_K) = args.k_stride_batch;

    stride_V = StrideV{};
    get<1>(stride_V) = args.v_stride_seq;
    get<2>(stride_V) = args.v_stride_heads;
    get<3>(stride_V) = args.v_stride_batch;

    stride_O = StrideO{};
    get<0>(stride_O) = args.o_stride_seq;
    get<2>(stride_O) = args.o_stride_heads;
    get<3>(stride_O) = args.o_stride_batch;

    return shape;
  }

  cutlass::Status
  run(sycl::queue& queue,
      const chunk_prefill_args_t& args,
      const cutlass::KernelHardwareInfo& hw_info) {
    ProblemShapeType shape = initialize(args);

    typename FMHAKernel::Arguments arguments{
        {shape,
         reinterpret_cast<ElementQ*>(args.query),
         stride_Q,
         reinterpret_cast<ElementK*>(args.key),
         stride_K,
         reinterpret_cast<ElementV*>(args.value),
         stride_V,
         reinterpret_cast<ElementO*>(args.out),
         stride_O,
         reinterpret_cast<ElementQ*>(args.sm_sink),
         args.softmax_lse,
         args.lse_stride,
         static_cast<const bool*>(args.is_prefill)},
        {args.sm_scale,
         args.k_scale,
         args.v_scale,
         args.q_scale,
         static_cast<int*>(args.block_table),
         args.block_size,
         args.max_blocks_per_seq,
         args.total_seqlen_k,
         args.window_size_left,
         args.window_size_right,
         args.page_stride_elements},
        {},
        hw_info};

    // Define device-global scratch memory
    size_t workspace_size = FMHAKernel::get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

    // Initialize the workspace
    FMHAKernel::initialize_workspace(arguments, workspace.get());

    // Convert host-side arguments to device-side arguments to be passed to the
    // kernel
    auto params =
        FMHAKernel::to_underlying_arguments(arguments, workspace.get());

    run(queue, params);

    return cutlass::Status::kSuccess;
  }

  static void run(sycl::queue& queue, typename FMHAKernel::Params params) {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;

    dim3 const block = FMHAKernel::get_block_shape();
    dim3 const grid = FMHAKernel::get_grid_shape(params);

    // configure smem size and carveout
    int smem_size = FMHAKernel::SharedStorageSize;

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
    compat::experimental::
        launch<cutlass::device_kernel<FMHAKernel>, FMHAKernel>(
            policy, queue, params);
  }
};

template <
    typename TileShapeQK,
    typename TileShapePV,
    typename TileShapeOutput,
    typename SubgroupLayoutQK,
    typename SubgroupLayoutPV_, /* void -> default */
    int PipelineStages,
    bool Paged = false,
    bool Causal = false,
    bool Local = false,
    bool Sink = false,
    bool SoftmaxLSE = false,
    typename ElementQ = bfloat16_t,
    typename ElementK = bfloat16_t,
    typename ElementV = bfloat16_t,
    typename ElementO = bfloat16_t,
    typename MMAOperation_ = void, /* void -> default */
    typename StrideQ = Stride<int, _1, int, int>,
    typename StrideK = Stride<int, _1, int, int>,
    typename StrideV = Stride<_1, int, int, int>,
    typename StrideO = Stride<int, _1, int, int>,
    typename GmemTiledCopyQ = void, /* void -> default block 2D */
    typename GmemTiledCopyK = void,
    typename GmemTiledCopyV = void,
    typename GmemTiledCopyO = void>
struct FMHAConfig {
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
  static void run(sycl::queue& queue, const chunk_prefill_args_t& args) {
    constexpr bool VarLen = true;
    // constexpr bool Paged = true;
    cutlass::KernelHardwareInfo hw_info;
    hw_info.sm_count = static_cast<int>(num_xe_cores(queue));

    using ProblemShapeType = cutlass::fmha::kernel::FMHAProblemShape<VarLen>;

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
    using TensorO = decltype(make_dummy_tensor(ElementO{}, StrideO{}));

    // Mainloop
    using MainloopDispatchPolicy = cutlass::fmha::XeDefault<PipelineStages>;
    using CollectiveMainloop = cutlass::fmha::collective::FMHAFwdMainloop<
        MainloopDispatchPolicy,
        Causal,
        Local,
        Paged,
        TiledMMAQK,
        TiledMMAPV,
        VTiles,
        TensorQ,
        TensorK,
        TensorV,
        GmemTiledCopyQ,
        GmemTiledCopyK,
        GmemTiledCopyV>;

    // Epilogue
    using CollectiveEpilogue = cutlass::fmha::collective::FMHAFwdEpilogue<
        Sink,
        CollectiveMainloop,
        TileShapeOutput,
        TensorO,
        GmemTiledCopyO>;

    using FMHAKernel = cutlass::fmha::kernel::XeFMHAFwdKernel<
        ProblemShapeType,
        CollectiveMainloop,
        CollectiveEpilogue,
        Scheduler,
        SoftmaxLSE>;

    // K/V taller than one 2D block-load surface needs the sub-surface variant.
    if constexpr (Paged) {
      if (args.total_seqlen_k > cutlass::fmha::collective::kXeMaxSurfaceRows) {
        using LargeSurfaceKernel = cutlass::fmha::kernel::XeFMHAFwdKernel<
            ProblemShapeType,
            CollectiveMainloop,
            CollectiveEpilogue,
            Scheduler,
            SoftmaxLSE,
            true>;
        KernelLauncher<LargeSurfaceKernel, VarLen> launcher;
        launcher.run(queue, args, hw_info);
        return;
      }
    }

    KernelLauncher<FMHAKernel, VarLen> launcher;

    launcher.run(queue, args, hw_info);
  }

  static void
  kernel_dispatch(sycl::queue& queue, const chunk_prefill_args_t& args) {
    return run<cutlass::fmha::kernel::XeFHMAIndividualTileScheduler<Causal>>(
        queue, args);
  }
};

}  // namespace fp8

// Full-fp8 kernels of one tile shape: e4m3/e5m2 inputs, half/bf16 output.
template <
    typename ShapeQK,
    typename ShapePV,
    typename ShapeOut,
    typename SubgroupLayoutQK,
    bool Paged,
    bool Causal,
    bool Local,
    bool Sink,
    bool SoftmaxLSE>
__attribute__((visibility("hidden"))) void fp8_dtype_dispatch_impl(
    sycl::queue& queue,
    CutlassQKType& cuQKType,
    const chunk_prefill_args_t& args) {
  const int PipelineStages = 2;
  if (cuQKType.q_type == CutlassDType::float8_e4m3) {
    if (cuQKType.o_type == CutlassDType::half) {
      return fp8::FMHAConfig<
          ShapeQK,
          ShapePV,
          ShapeOut,
          SubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          float_e4m3_t,
          float_e4m3_t,
          float_e4m3_t,
          half_t>::kernel_dispatch(queue, args);
    } else {
      return fp8::FMHAConfig<
          ShapeQK,
          ShapePV,
          ShapeOut,
          SubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          float_e4m3_t,
          float_e4m3_t,
          float_e4m3_t,
          bfloat16_t>::kernel_dispatch(queue, args);
    }
  } else {
    if (cuQKType.o_type == CutlassDType::half) {
      return fp8::FMHAConfig<
          ShapeQK,
          ShapePV,
          ShapeOut,
          SubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          float_e5m2_t,
          float_e5m2_t,
          float_e5m2_t,
          half_t>::kernel_dispatch(queue, args);
    } else {
      return fp8::FMHAConfig<
          ShapeQK,
          ShapePV,
          ShapeOut,
          SubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          float_e5m2_t,
          float_e5m2_t,
          float_e5m2_t,
          bfloat16_t>::kernel_dispatch(queue, args);
    }
  }
}

#if VLLM_GRF_SIZE >= 512
// 512-GRF paged head-128 policy: adds an 8-subgroup <128, 64, 128> tile for
// causal (non-local) attention and for partial-Q and low-wave grids; non-paged
// keeps fp8_chunk_policy_head128 unchanged.
struct fp8_paged_chunk_policy_head128 : fp8_chunk_policy_head128 {
  using ShapeQK_LowWave = Shape<_128, _64, _128>;
  using ShapePV_LowWave = Shape<_128, _64, _64>;
  using ShapeOut_LowWave = Shape<_128, _128>;
  using SubgroupLayoutQK_LowWave = Layout<Shape<_8, _1, _1>>;
};

// 512-GRF paged head-256 policy: 128-wide PV V-subtile (VTiles=2) plus a
// 32-subgroup <256, 64, 64> tile for low-wave grids.
struct fp8_paged_chunk_policy_head256 : fp8_chunk_policy_head256 {
  using ShapePV = Shape<_256, _128, _32>;
  using ShapePV_CausalSmallQ = Shape<_64, _128, _32>;

  using ShapeQK_LowWave = Shape<_256, _64, _64>;
  using ShapePV_LowWave = Shape<_256, _64, _64>;
  using ShapeOut_LowWave = Shape<_256, _256>;
  using SubgroupLayoutQK_LowWave = Layout<Shape<_32, _1, _1>>;
};
#else
// 256-GRF paged head-128 policy: 8 rows/SG keeps peak register usage well
// below 256 GRFs with zero spills; adds an 8-subgroup <64, 32, 64> tile for
// partial-Q and low-wave grids.
struct fp8_paged_chunk_policy_head128 : fp8_chunk_policy_head128 {
  using ShapeQK_LowWave = Shape<_64, _32, _64>;
  using ShapePV_LowWave = Shape<_64, _64, _32>;
  using ShapeOut_LowWave = Shape<_64, _128>;
  using SubgroupLayoutQK_LowWave = Layout<Shape<_8, _1, _1>>;
};

// 256-GRF paged head-256 policy: 8 rows/SG with 32-wide D/V sub-tiles keeps
// peak register usage within 256 GRFs with zero spills.
struct fp8_paged_chunk_policy_head256 : fp8_chunk_policy_head256 {
  using ShapeQK_LowWave = Shape<_128, _32, _32>;
  using ShapePV_LowWave = Shape<_128, _32, _32>;
  using ShapeOut_LowWave = Shape<_128, _256>;
  using SubgroupLayoutQK_LowWave = Layout<Shape<_16, _1, _1>>;
};
#endif

// Whether the policy has a LowWave tile with fewer Q rows than ShapeQK.
template <typename Policy, typename ShapeQK>
constexpr bool fp8_low_wave_tile_is_finer() {
  if constexpr (requires { typename Policy::ShapeQK_LowWave; }) {
    return cute::size<0>(typename Policy::ShapeQK_LowWave{}) <
           cute::size<0>(ShapeQK{});
  } else {
    return false;
  }
}

// Hidden visibility: see policy_dispatch_impl in chunk_prefill.hpp.
template <
    typename chunk_policy,
    bool Paged,
    bool Causal,
    bool Local,
    bool Sink,
    bool SoftmaxLSE>
__attribute__((visibility("hidden"))) void fp8_policy_dispatch_impl(
    sycl::queue& queue,
    CutlassQKType& cuQKType,
    const chunk_prefill_args_t& args) {
  if (cuQKType.q_type == CutlassDType::float8_e4m3 ||
      cuQKType.q_type == CutlassDType::float8_e5m2) {
    constexpr int kHeadDim = cute::size<1>(typename chunk_policy::ShapeOut{});
    if constexpr (kHeadDim != 128 && kHeadDim != 256) {
      TORCH_CHECK(
          false,
          "Full fp8 chunk_prefill only supports head dimension 128 or 256.");
    } else {
      // Full-fp8: the query is fp8, so Q/K/V all flow through fp8 DPAS GEMMs
      // (Q and K/V share the same fp8 type). The output element type is
      // carried independently in o_type (half or bfloat16).
      //
      // The full-fp8 path uses ISOLATED, independently-tunable tile shapes
      // (fp8_policy_of_t<chunk_policy>, defined in fmha_utils.hpp) rather
      // than the half/bf16 chunk_policy shapes, so the fp8 tiles can be tuned
      // directly without affecting the half/bf16 path.
      using fp8_policy = std::conditional_t<
          !Paged,
          fp8_policy_of_t<chunk_policy>,
          std::conditional_t<
              std::is_same_v<chunk_policy, chunk_policy_head128>,
              fp8_paged_chunk_policy_head128,
              std::conditional_t<
                  std::is_same_v<chunk_policy, chunk_policy_head256>,
                  fp8_paged_chunk_policy_head256,
                  fp8_policy_of_t<chunk_policy>>>>;
      // Causal uses ShapeQK_Causal when the fp8 policy defines it (same
      // helper as the bf16 path).
      using fp8_shapes = chunk_policy_dispatch_shapes<fp8_policy, Causal>;
      using Fp8ShapeQK = typename fp8_shapes::ShapeQK;
      using Fp8ShapePV = typename fp8_shapes::ShapePV;
      using Fp8ShapeOut = typename fp8_shapes::ShapeOut;
      using Fp8SubgroupLayoutQK = typename fp8_shapes::SubgroupLayoutQK;
      constexpr int kPVContract = cute::size<2>(Fp8ShapePV{});
      if constexpr (kPVContract % 32 != 0) {
        TORCH_CHECK(
            false,
            "Full fp8 chunk_prefill requires the P*V contraction tile "
            "to be a multiple of 32; use block_size >= 32.");
      } else {
        // The paged mainloop walks the cache in whole KV tiles
        // (tiles_per_page = block_size / kv_tile), so a page that is not a
        // multiple of the KV tile (e.g. block_size 32 against the head-128
        // KV tile of 64) cannot be addressed. Reject it before launch.
        if constexpr (Paged) {
          constexpr int kKVTile = cute::size<1>(Fp8ShapeQK{});
          TORCH_CHECK(
              args.block_size % kKVTile == 0,
              "Full fp8 chunk_prefill with head dimension ",
              kHeadDim,
              " requires a paged block_size that is a multiple of ",
              kKVTile,
              ", got ",
              args.block_size,
              ".");
        }
        constexpr bool kHasSmallQTile =
            requires { typename fp8_policy::ShapeQK_CausalSmallQ; };
        if constexpr (Causal && !Local && kHasSmallQTile) {
          // Queries that fit one tile, or short contexts, leave most rows of
          // the causal tile empty or masked. Longer queries keep it: its
          // subgroups share each K/V block, which wins behind a long prefix.
          constexpr int kTileQ = cute::size<0>(Fp8ShapeQK{});
          if (args.max_queries <= kTileQ ||
              (args.max_keys <= 1024 &&
               args.max_keys <= 2 * args.max_queries)) {
            return fp8_dtype_dispatch_impl<
                typename fp8_policy::ShapeQK_CausalSmallQ,
                typename fp8_policy::ShapePV_CausalSmallQ,
                typename fp8_policy::ShapeOut_CausalSmallQ,
                typename fp8_policy::SubgroupLayoutQK_CausalSmallQ,
                Paged,
                Causal,
                Local,
                Sink,
                SoftmaxLSE>(queue, cuQKType, args);
          }
        }
        constexpr bool kHasLowWaveTile =
            requires { typename fp8_policy::ShapeQK_LowWave; };
        // Paged causal head 128 always takes the 8-subgroup 128-row tile. On
        // CRI it wins or ties against the 256-row tile almost everywhere:
        // Qwen3-30B-A3B prefill steps 3-4% faster, 128 synthetic shapes
        // (1-16 sequences, 0-64K cached keys, 256-32K queries, 8-64 heads)
        // 2.3% geomean, up to 15%, worst +1.6%. Cutting the masked diagonal
        // work and the partial tiles outweighs the doubled K/V reads.
        // The 256-row causal tile is then never launched for paged non-local
        // attention, so it is not instantiated.
        constexpr bool kPagedCausalLowWave =
            Paged && Causal && !Local &&
            fp8_low_wave_tile_is_finer<fp8_policy, Fp8ShapeQK>();
        if constexpr (kPagedCausalLowWave) {
          // Same K/V tile, so the block_size check above covers it.
          static_assert(
              cute::size<1>(typename fp8_policy::ShapeQK_LowWave{}) ==
              cute::size<1>(Fp8ShapeQK{}));
          return fp8_dtype_dispatch_impl<
              typename fp8_policy::ShapeQK_LowWave,
              typename fp8_policy::ShapePV_LowWave,
              typename fp8_policy::ShapeOut_LowWave,
              typename fp8_policy::SubgroupLayoutQK_LowWave,
              Paged,
              Causal,
              Local,
              Sink,
              SoftmaxLSE>(queue, cuQKType, args);
        } else {
          if constexpr (Paged && !Local && kHasLowWaveTile) {
            // Switch partial-Q or low-wave paged grids to the finer tile so
            // idle subgroups and idle Xe cores are avoided.
            constexpr int kDefaultTileQ = cute::size<0>(Fp8ShapeQK{});
            constexpr int kLowWaveTileQ =
                cute::size<0>(typename fp8_policy::ShapeQK_LowWave{});
            constexpr int kLowWaveKVTile =
                cute::size<1>(typename fp8_policy::ShapeQK_LowWave{});
            if (args.block_size % kLowWaveKVTile == 0) {
              bool use_low_wave = (kLowWaveTileQ < kDefaultTileQ) &&
                                  (args.max_queries < kDefaultTileQ);
              if (!use_low_wave) {
                int64_t const xe_cores = fp8::num_xe_cores(queue);
                int64_t const wgs =
                    cute::ceil_div(
                        int64_t(args.max_queries), int64_t(kDefaultTileQ)) *
                    args.num_heads_q * args.batch_size;
                int64_t const low_wave_limit =
                    (Causal && args.max_keys <= 2 * args.max_queries)
                        ? 2 * xe_cores
                        : xe_cores;
                use_low_wave = (wgs <= low_wave_limit);
              }
              if (use_low_wave) {
                return fp8_dtype_dispatch_impl<
                    typename fp8_policy::ShapeQK_LowWave,
                    typename fp8_policy::ShapePV_LowWave,
                    typename fp8_policy::ShapeOut_LowWave,
                    typename fp8_policy::SubgroupLayoutQK_LowWave,
                    Paged,
                    Causal,
                    Local,
                    Sink,
                    SoftmaxLSE>(queue, cuQKType, args);
              }
            }
          }
          return fp8_dtype_dispatch_impl<
              Fp8ShapeQK,
              Fp8ShapePV,
              Fp8ShapeOut,
              Fp8SubgroupLayoutQK,
              Paged,
              Causal,
              Local,
              Sink,
              SoftmaxLSE>(queue, cuQKType, args);
        }
      }
    }
  }
  TORCH_CHECK(
      false,
      "Unsupported Q/KV dtype combination for full-fp8 chunk_prefill kernel: "
      "q_type=",
      static_cast<int>(cuQKType.q_type),
      " k_type=",
      static_cast<int>(cuQKType.k_type));
}

}  // namespace vllm::xpu::xe3
