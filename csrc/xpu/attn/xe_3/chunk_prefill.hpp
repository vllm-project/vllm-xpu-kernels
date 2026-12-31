#pragma once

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

#include "collective/chunk_prefill_scheduler.hpp"
#include "collective/chunk_prefill_epilogue.hpp"
#include "kernel/chunk_prefill_kernel.hpp"

#include "csrc/xpu/attn/fmha_utils.hpp"
#include "chunk_prefill_common.hpp"

// Everything below belongs to this architecture alone.
//
// XE2 and XE3 are built into separate shared libraries but instantiate kernel
// templates with the same names from divergent sources (for example
// chunk_prefill_args_t differs between the two). At global namespace those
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
        hw_info,
        {args.bidir_range, args.bidir_clamp}};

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

  template <class Scheduler, bool GqaFused = false>
  static void run(sycl::queue& queue, const chunk_prefill_args_t& args) {
    constexpr bool VarLen = true;
    // constexpr bool Paged = true;
    cutlass::KernelHardwareInfo hw_info;
    {
      // Resident HW threads for the persistent scheduler: EUs x threads/EU at
      // this GRF size.
      auto dev = queue.get_device();
      int eus = int(dev.get_info<sycl::info::device::max_compute_units>());
      int tpe = 8;
      if (dev.has(sycl::aspect::ext_intel_gpu_hw_threads_per_eu))
        tpe = int(dev.get_info<
                  sycl::ext::intel::info::device::gpu_hw_threads_per_eu>());
      hw_info.sm_count = eus * tpe * 256 / VLLM_GRF_SIZE;
    }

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

    // Block-table look-ahead: unfused tiles of 8+ subgroups x 16+ query rows.
    constexpr int kSGsQK = cute::size(SubgroupLayoutQK{});
    constexpr bool kPageLookaheadTile =
        !GqaFused && kSGsQK >= 8 && get<0>(TileShapeQK{}) / kSGsQK >= 16;

    using FMHAKernel = cutlass::fmha::kernel::XeFMHAFwdKernel<
        ProblemShapeType,
        CollectiveMainloop,
        CollectiveEpilogue,
        Scheduler,
        SoftmaxLSE,
        false,
        GqaFused,
        kPageLookaheadTile>;

    // K/V taller than one 2D block-load surface needs the sub-surface variant.
    if constexpr (Paged) {
      if (args.total_seqlen_k > cutlass::fmha::collective::kXeMaxSurfaceRows ||
          args.page_stride_elements % get<1>(TileShapeQK{}) != 0) {
        using LargeSurfaceKernel = cutlass::fmha::kernel::XeFMHAFwdKernel<
            ProblemShapeType,
            CollectiveMainloop,
            CollectiveEpilogue,
            Scheduler,
            SoftmaxLSE,
            true,
            GqaFused>;
        KernelLauncher<LargeSurfaceKernel, VarLen> launcher;
        launcher.run(queue, args, hw_info);
        return;
      }
    }

    // In-loop read for single-tile K/V and for K/V too long or wide for L3.
    if constexpr (FMHAKernel::PageLookahead) {
      static const int lookahead_max_kv = [] {
        const char* e = std::getenv("VLLM_XPU_FMHA_PAGE_LOOKAHEAD_MAX_KV");
        return e ? std::atoi(e) : 16384;
      }();
      // K and V bytes of the longest sequence; 8K keys x 40 hd128 heads fit.
      int64_t const kv_bytes = int64_t(args.max_keys) * args.num_heads_k *
                               args.head_size * 2 * sizeof(ElementK);
      bool in_loop = args.max_keys <= get<1>(TileShapeQK{}) ||
                     args.max_keys > lookahead_max_kv ||
                     kv_bytes > (int64_t(160) << 20);
      // 16-key tiles on up to 8 subgroups need over one work-group per core.
      if constexpr (get<1>(TileShapeQK{}) <= 16 && kSGsQK <= 8) {
        int64_t const wgs =
            int64_t(args.batch_size) * args.num_heads_q *
            cute::ceil_div(args.max_queries, int(get<0>(TileShapeQK{})));
        in_loop = in_loop || wgs <= cutlass::KernelHardwareInfo::
                                        query_device_multiprocessor_count();
      }
      if (in_loop) {
        using InLoopPageKernel = cutlass::fmha::kernel::XeFMHAFwdKernel<
            ProblemShapeType,
            CollectiveMainloop,
            CollectiveEpilogue,
            Scheduler,
            SoftmaxLSE,
            false,
            GqaFused,
            false>;
        KernelLauncher<InLoopPageKernel, VarLen> launcher;
        launcher.run(queue, args, hw_info);
        return;
      }
    }

    KernelLauncher<FMHAKernel, VarLen> launcher;

    launcher.run(queue, args, hw_info);
  }

  template <bool GqaFused = false>
  static void
  kernel_dispatch(sycl::queue& queue, const chunk_prefill_args_t& args) {
    // A persistent grid only pays off when each tile is short
    // (short KV, e.g. Wan cross-attention kv=512): a fresh grid starts every
    // work-group in lockstep and they all fetch Q at once, which a persistent
    // grid avoids. Long KV (self-attention) keeps hardware dispatch: there the
    // co-resident work-groups walk the same head's K/V in lockstep and share it
    // in L2, while a persistent grid drifts apart and re-streams K/V per
    // work-group (75600^2 x 40 heads: 3.4x slower). Only head size 128 is
    // enabled: head 64/96/256 tiles gained nothing (+0.5..+3.6% on CLIP,
    // Whisper and T5-style shapes). Local (sliding-window) attention keeps
    // hardware dispatch too: its per-tile KV range varies across tiles, so a
    // static round-robin assignment would leave work-groups imbalanced.
    // VLLM_XPU_FMHA_PERSIST_MAX_KV overrides the 2048 cut-off. The 512-row
    // long-K/V tile always keeps hardware dispatch.
    if constexpr (
        !Causal && !Local && get<1>(TileShapeOutput{}) == 128 &&
        get<0>(TileShapeQK{}) <= 256) {
      static const int max_kv = [] {
        const char* e = std::getenv("VLLM_XPU_FMHA_PERSIST_MAX_KV");
        return e ? std::atoi(e) : 2048;
      }();
      if (args.max_keys <= max_kv)
        return run<cutlass::fmha::kernel::XeFHMAPersistentTileScheduler>(
            queue, args);
    }
    // Fused tiles of one KV head run back to back, sharing its K/V in L2.
    return run<
        cutlass::fmha::kernel::XeFHMAIndividualTileScheduler<Causal, GqaFused>,
        GqaFused>(queue, args);
  }
};

// Hidden visibility prevents these per-arch template instantiations from being
// exported and interposed across the XE2/XE3 kernel shared libraries (which
// both define symbols with identical mangled names). Without this, the XE3
// wrapper would bind to the XE2 instantiation at load time (XE2 is linked
// first) and launch a kernel built for the wrong architecture.
template <
    typename DispatchShapeQK,
    typename DispatchShapePV,
    typename DispatchShapeOut,
    typename DispatchSubgroupLayoutQK,
    bool Paged,
    bool Causal,
    bool Local,
    bool Sink,
    bool SoftmaxLSE,
    bool GqaFused = false>
__attribute__((visibility("hidden"))) void dtype_dispatch_impl(
    sycl::queue& queue,
    CutlassQKType& cuQKType,
    const chunk_prefill_args_t& args) {
  const int PipelineStages = 2;
  // Existing Q dtypes, including FP8 KV-cache combinations. Full fp8 (fp8 Q)
  // is dispatched by fp8_policy_dispatch_impl in chunk_prefill_fp8.hpp.
  // bf16 Q with an fp8 KV cache: run both DPAS GEMMs in fp16. e4m3/e5m2 ->
  // fp16 is a single exact conversion on Xe3 (vs. e4m3 -> fp16 -> f32 -> bf16
  // for a bf16 MMA), which otherwise dominates the K loop because every
  // subgroup converts the full K/V tile for only SGTileQ query rows. fp16 has
  // more mantissa than bf16; Q tiles outside the fp16 range are rescaled by a
  // power of two in the mainloop (exact), and softmax probabilities are in
  // [0, 1]. The output is still written as bf16.
  static constexpr int DispatchSGTileQ =
      get<0>(shape_div(DispatchShapeQK{}, shape(DispatchSubgroupLayoutQK{})))();
  using Fp8KVHalfMMA = XE_DPAS_TT<cute::gcd(DispatchSGTileQ, 8), float, half_t>;
  if (cuQKType.q_type == CutlassDType::bfloat16) {
    if (cuQKType.k_type == CutlassDType::bfloat16) {
      return FMHAConfig<
          DispatchShapeQK,
          DispatchShapePV,
          DispatchShapeOut,
          DispatchSubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          bfloat16_t,
          bfloat16_t,
          bfloat16_t,
          bfloat16_t>::template kernel_dispatch<GqaFused>(queue, args);
    } else if (!GqaFused && cuQKType.k_type == CutlassDType::float8_e4m3) {
      return FMHAConfig<
          DispatchShapeQK,
          DispatchShapePV,
          DispatchShapeOut,
          DispatchSubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          bfloat16_t,
          float_e4m3_t,
          float_e4m3_t,
          bfloat16_t,
          Fp8KVHalfMMA>::kernel_dispatch(queue, args);
    } else if (!GqaFused && cuQKType.k_type == CutlassDType::float8_e5m2) {
      return FMHAConfig<
          DispatchShapeQK,
          DispatchShapePV,
          DispatchShapeOut,
          DispatchSubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          bfloat16_t,
          float_e5m2_t,
          float_e5m2_t,
          bfloat16_t,
          Fp8KVHalfMMA>::kernel_dispatch(queue, args);
    }
  } else if (cuQKType.q_type == CutlassDType::half) {
    if (cuQKType.k_type == CutlassDType::half) {
      return FMHAConfig<
          DispatchShapeQK,
          DispatchShapePV,
          DispatchShapeOut,
          DispatchSubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          half_t,
          half_t,
          half_t,
          half_t>::template kernel_dispatch<GqaFused>(queue, args);
    } else if (!GqaFused && cuQKType.k_type == CutlassDType::float8_e4m3) {
      return FMHAConfig<
          DispatchShapeQK,
          DispatchShapePV,
          DispatchShapeOut,
          DispatchSubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          half_t,
          float_e4m3_t,
          float_e4m3_t,
          half_t>::kernel_dispatch(queue, args);
    } else if (!GqaFused && cuQKType.k_type == CutlassDType::float8_e5m2) {
      return FMHAConfig<
          DispatchShapeQK,
          DispatchShapePV,
          DispatchShapeOut,
          DispatchSubgroupLayoutQK,
          void,
          PipelineStages,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          half_t,
          float_e5m2_t,
          float_e5m2_t,
          half_t>::kernel_dispatch(queue, args);
    }
  }
  TORCH_CHECK(
      false,
      "Unsupported Q/KV dtype combination for chunk_prefill kernel: q_type=",
      static_cast<int>(cuQKType.q_type),
      " k_type=",
      static_cast<int>(cuQKType.k_type));
}

// Fusable: 16-bit Q and K/V, and query-head groups of whole 8-row atoms.
inline bool use_gqa_fusion(
    CutlassQKType const& types,
    const chunk_prefill_args_t& args,
    int tile_q,
    int sg_per_tile) {
  bool const half_types =
      types.q_type == types.k_type && (types.q_type == CutlassDType::bfloat16 ||
                                       types.q_type == CutlassDType::half);
  bool const groups = args.num_heads_q % args.num_heads_k == 0 &&
                      (args.num_heads_q / args.num_heads_k) % 8 == 0;
  if (!half_types || !groups) return false;
  int const group = args.num_heads_q / args.num_heads_k;
  int64_t const tiles = int64_t(args.batch_size) * args.num_heads_k *
                        cute::ceil_div(group * args.max_queries, tile_q);
  int64_t const cores =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count();
  // Subgroups per Xe core: 8 vector engines x 8 threads at 256 GRF.
  constexpr int kSGsPerCore = 8 * 8 * 256 / VLLM_GRF_SIZE;
  int64_t const wave = cores * kSGsPerCore;
  // Short queries behind longer KV: fuse when every core gets a fused tile.
  if (args.max_queries <= 64 && args.max_keys >= 2 * args.max_queries)
    return tiles >= cores;
  // Longer queries fill unfused tiles: fuse only 6+ waves of up to 2K rows.
  if (args.max_keys >= 64)
    return args.max_queries <= 2048 && tiles * sg_per_tile >= 6 * wave;
  // Short prompts: fuse when each core gets 2+ tiles and all fit in one wave.
  return tiles >= 2 * cores && tiles * sg_per_tile <= wave;
}

// Q rows of the hd128 causal tile; VLLM_XPU_FMHA_CAUSAL_TILE_Q forces one.
inline int causal_tile_rows(const chunk_prefill_args_t& args, int sg_per_wg) {
  static const int forced = [] {
    const char* e = std::getenv("VLLM_XPU_FMHA_CAUSAL_TILE_Q");
    return e ? std::atoi(e) : 0;
  }();
  if (forced == 64 || forced == 128 || forced == 256) return forced;
  int const q = args.max_queries;
  int64_t const cache = cute::max(args.max_keys - q, 0);
  // 16-bit K and V bytes of the batch.
  int64_t const kv_bytes = int64_t(args.batch_size) * args.max_keys *
                           args.num_heads_k * args.head_size * 4;
  // 256 rows halve K/V reads: long prompts / caches, 64 MB+ of MHA-like K/V.
  if (q > 8192 || (q >= 256 && cache >= 4ll * q) ||
      (q >= 1024 && args.num_heads_q < 4 * args.num_heads_k &&
       kv_bytes >= (int64_t(64) << 20)))
    return 256;
  int64_t const cores =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count();
  constexpr int kSGsPerCore = 8 * 8 * 256 / VLLM_GRF_SIZE;
  int64_t const wave = cores * kSGsPerCore / sg_per_wg;
  int64_t const wgs =
      int64_t(args.batch_size) * args.num_heads_q * cute::ceil_div(q, 128);
  // 64 rows for little-cache prompts that are tiny or under one wave.
  if (args.max_keys <= 2 * q && (q <= 32 || (q <= 384 && wgs < wave)))
    return 64;
  return 128;
}

// 512 rows for non-causal tiles over 128K+ keys: they read each head's K/V
// half as often as 256 rows. VLLM_XPU_FMHA_NC_TILE_Q=256|512 forces one.
inline bool long_kv_tile(const chunk_prefill_args_t& args) {
  static const int forced = [] {
    const char* e = std::getenv("VLLM_XPU_FMHA_NC_TILE_Q");
    return e ? std::atoi(e) : 0;
  }();
  if (forced == 256 || forced == 512) return forced == 512;
  return args.max_keys >= 131072 && args.max_queries >= 4096;
}

template <
    typename chunk_policy,
    bool Paged,
    bool Causal,
    bool Local,
    bool Sink,
    bool SoftmaxLSE>
__attribute__((visibility("hidden"))) void policy_dispatch_impl(
    sycl::queue& queue,
    CutlassQKType& cuQKType,
    const chunk_prefill_args_t& args) {
  // Select standard or causal-specialized tile shapes for this policy.
  using dispatch_shapes = chunk_policy_dispatch_shapes<chunk_policy, Causal>;
  using small_q_shapes = chunk_policy_small_q_shapes<chunk_policy>;
  using mid_q_shapes = chunk_policy_mid_q_shapes<chunk_policy>;
  using long_kv_shapes = chunk_policy_long_kv_shapes<chunk_policy>;
  if constexpr (
      Causal && !Local && !Sink && !SoftmaxLSE &&
      chunk_policy_gqa_fusion<chunk_policy>::value) {
    if (use_gqa_fusion(
            cuQKType,
            args,
            cute::size<0>(typename dispatch_shapes::ShapeQK{}),
            cute::size(typename dispatch_shapes::SubgroupLayoutQK{}))) {
      return dtype_dispatch_impl<
          typename dispatch_shapes::ShapeQK,
          typename dispatch_shapes::ShapePV,
          typename dispatch_shapes::ShapeOut,
          typename dispatch_shapes::SubgroupLayoutQK,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE,
          true>(queue, cuQKType, args);
    }
  }
  if constexpr (Causal && !Local && mid_q_shapes::enabled) {
    int const rows = causal_tile_rows(
        args, cute::size(typename mid_q_shapes::SubgroupLayoutQK{}));
    if (rows == 128) {
      return dtype_dispatch_impl<
          typename mid_q_shapes::ShapeQK,
          typename mid_q_shapes::ShapePV,
          typename mid_q_shapes::ShapeOut,
          typename mid_q_shapes::SubgroupLayoutQK,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE>(queue, cuQKType, args);
    }
    if (rows == 64) {
      return dtype_dispatch_impl<
          typename small_q_shapes::ShapeQK,
          typename small_q_shapes::ShapePV,
          typename small_q_shapes::ShapeOut,
          typename small_q_shapes::SubgroupLayoutQK,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE>(queue, cuQKType, args);
    }
  } else if constexpr (Causal && !Local && small_q_shapes::enabled) {
    // Short queries: the causal tile is mostly padding or diagonal masking.
    constexpr int kSmallTileQ =
        cute::size<0>(typename small_q_shapes::ShapeQK{});
    if (args.max_queries <= kSmallTileQ ||
        (args.max_keys <= 1024 && args.max_keys <= 2 * args.max_queries)) {
      return dtype_dispatch_impl<
          typename small_q_shapes::ShapeQK,
          typename small_q_shapes::ShapePV,
          typename small_q_shapes::ShapeOut,
          typename small_q_shapes::SubgroupLayoutQK,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE>(queue, cuQKType, args);
    }
  }
  if constexpr (!Causal && !Local && long_kv_shapes::enabled) {
    if (long_kv_tile(args)) {
      return dtype_dispatch_impl<
          typename long_kv_shapes::ShapeQK,
          typename long_kv_shapes::ShapePV,
          typename long_kv_shapes::ShapeOut,
          typename long_kv_shapes::SubgroupLayoutQK,
          Paged,
          Causal,
          Local,
          Sink,
          SoftmaxLSE>(queue, cuQKType, args);
    }
  }
  return dtype_dispatch_impl<
      typename dispatch_shapes::ShapeQK,
      typename dispatch_shapes::ShapePV,
      typename dispatch_shapes::ShapeOut,
      typename dispatch_shapes::SubgroupLayoutQK,
      Paged,
      Causal,
      Local,
      Sink,
      SoftmaxLSE>(queue, cuQKType, args);
}

}  // namespace vllm::xpu::xe3
