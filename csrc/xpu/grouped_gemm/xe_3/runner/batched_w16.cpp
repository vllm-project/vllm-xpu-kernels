#include "greedy_traits_w16.hpp"
#include "../kernel/xe_moe_gemm_greedy.hpp"
#include <ATen/ATen.h>
#include <c10/xpu/XPUStream.h>
#include <torch/library.h>
#include <cstdlib>
#include <string_view>

namespace gpu::cutlass_kernel::grouped_gemm {
#ifdef CRI_MEASURE_ACTIVE
static unsigned* active_stats = nullptr;
extern "C" __attribute__((visibility("default"))) void cri_set_active_stats(unsigned* stats) {
  active_stats = stats;
}
#endif
template <GreedyDtype Dtype, int MaxM, bool Split>
class BatchedW16Tile;

template <GreedyDtype Dtype, int MaxM, bool Split = false>
static void launch_batched_w16(sycl::queue& queue, GreedyKernelArguments args,
                               int capacity) {
  constexpr int tile_n = 256;
  using Tile = GreedyTilePolicy<Dtype, 8, tile_n, GreedyTraits<Dtype>::TileK, true>;
  using WideM = GreedyTilePolicy<Dtype, 32, tile_n, GreedyTraits<Dtype>::TileK, true>;
  constexpr size_t threads = Tile::Threads;
  static_assert(WideM::Threads == threads);
  const int n_tiles = (args.n - 1) / tile_n + 1;
  namespace oneapi = sycl::ext::oneapi::experimental;
  namespace intel = sycl::ext::intel::experimental;
  const oneapi::properties props{oneapi::sub_group_size<16>,
                                 intel::maximum_registers<VLLM_GRF_SIZE>};
#ifdef CRI_MEASURE_ACTIVE
  auto* stats = active_stats;
#endif
  queue.submit([&](sycl::handler& handler) {
    handler.parallel_for<BatchedW16Tile<Dtype, MaxM, Split>>(
      sycl::nd_range<3>({size_t(args.groups), size_t(n_tiles), threads * (Split ? 2 : 1)},
                          {1, 1, threads}), props, [=](sycl::nd_item<3> item) {
          const int expert = item.get_group(0);
          int rows = sycl::min(args.counts[expert], capacity);
          int offset = 0;
          if constexpr (Split) {
            if (rows <= 0) return;
            const int64_t boundary = ((int64_t(rows) + 255) / 256) * 128;
            if (item.get_group(2) == 0) rows = int(sycl::min(int64_t(rows), boundary));
            else if (boundary < rows) offset = int(boundary);
            else return;
          }
#ifdef CRI_MEASURE_ACTIVE
          using Counter = sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                           sycl::access::address_space::global_space>;
          const bool sample = stats && rows > 0 && item.get_local_linear_id() == 0;
          if (sample) {
            Counter(stats[0]).fetch_add(1, sycl::memory_order::acq_rel);
            Counter(stats[3]).fetch_add(1);
          }
#endif
          greedy::Work work{expert, rows, int(item.get_group(1)),
                            int64_t(expert) * capacity, 0, {}};
          if constexpr (MaxM == 256) {
            using Large = GreedyTilePolicy<Dtype, 256, tile_n, GreedyTraits<Dtype>::TileK, false>;
            static_assert(Large::Threads == threads);
            for (; rows - offset > 128; offset += Large::TileM) {
              work.tile.offset = offset;
              greedy_tile<Large, GreedyStore::Native>(args, work, false, 0);
            }
          }
          if constexpr (MaxM >= 128) {
            using Large = GreedyTilePolicy<Dtype, 128, tile_n, GreedyTraits<Dtype>::TileK, true>;
            static_assert(Large::Threads == threads);
            for (; rows - offset > 64; offset += Large::TileM) {
              work.tile.offset = offset;
              greedy_tile<Large, GreedyStore::Native>(args, work, false, 0);
            }
          }
          if constexpr (MaxM >= 64) {
            using Large = GreedyTilePolicy<Dtype, 64, tile_n, GreedyTraits<Dtype>::TileK, true>;
            static_assert(Large::Threads == threads);
            for (; rows - offset > 32; offset += Large::TileM) {
              work.tile.offset = offset;
              greedy_tile<Large, GreedyStore::Native>(args, work, false, 0);
            }
          }
          for (; rows - offset > Tile::TileM; offset += WideM::TileM) {
            work.tile.offset = offset;
            greedy_tile<WideM, GreedyStore::Native>(args, work, false, 0);
          }
          if (offset < rows) {
            work.tile.offset = offset;
            greedy_tile<Tile, GreedyStore::Native>(args, work, false, 0);
          }
#ifdef CRI_MEASURE_ACTIVE
          if (sample) Counter(stats[0]).fetch_sub(1, sycl::memory_order::release);
#endif
        });
  });
}

template <GreedyDtype Dtype>
static void select_batched_w16(sycl::queue& queue, GreedyKernelArguments args, int capacity) {
  static const int max_m = [] {
    const char* value = std::getenv("VLLM_CRI_BATCHED_MAX_M");
    if (!value || std::string_view(value) == "32") return 32;
    if (std::string_view(value) == "64") return 64;
    TORCH_CHECK(std::string_view(value) == "128", "VLLM_CRI_BATCHED_MAX_M must be 32, 64 or 128");
    return 128;
  }();
  if constexpr (Dtype == GreedyDtype::BF16) {
    static const std::string_view policy = [] {
      const char* value = std::getenv("VLLM_CRI_BATCHED_LARGE_M");
      std::string_view selected = value ? value : "baseline";
      TORCH_CHECK(selected == "baseline" || selected == "m256" || selected == "split128", "invalid batched large-M policy");
      return selected;
    }();
    if (policy != "baseline") {
      TORCH_CHECK(max_m == 128, "batched large-M experiments require VLLM_CRI_BATCHED_MAX_M=128");
      if (policy == "m256") return launch_batched_w16<Dtype, 256>(queue, args, capacity);
      return launch_batched_w16<Dtype, 128, true>(queue, args, capacity);
    }
  }
  if (max_m == 128) return launch_batched_w16<Dtype, 128>(queue, args, capacity);
  if (max_m == 64) return launch_batched_w16<Dtype, 64>(queue, args, capacity);
  launch_batched_w16<Dtype, 32>(queue, args, capacity);
}

static void batched_w16(const at::Tensor& inputs, const at::Tensor& weights,
                        const at::Tensor& counts, at::Tensor output) {
  TORCH_CHECK(inputs.is_xpu() && weights.device() == inputs.device() &&
              counts.device() == inputs.device() && output.device() == inputs.device());
  TORCH_CHECK(inputs.is_contiguous() && weights.is_contiguous() && counts.is_contiguous() && output.is_contiguous());
  TORCH_CHECK(inputs.dim() == 3 && weights.dim() == 3 && output.dim() == 3 && counts.dim() == 1);
  auto dtype = inputs.scalar_type();
  TORCH_CHECK((dtype == at::kBFloat16 || dtype == at::kHalf) && weights.scalar_type() == dtype && output.scalar_type() == dtype && counts.scalar_type() == at::kInt);
  auto experts = inputs.size(0), cap = inputs.size(1), inner = inputs.size(2), width = weights.size(2);
  constexpr int alignment = std::max(1, 16 * greedy_b_prepack_group(GreedyDtype::BF16));
  TORCH_CHECK(experts <= INT32_MAX && cap <= INT32_MAX && inner > 0 && inner <= INT32_MAX && width > 0 && width <= INT32_MAX && width % 16 == 0);
  TORCH_CHECK(weights.size(0) == experts && counts.numel() == experts && weights.size(1) == (inner + alignment - 1) / alignment * alignment && weights.size(1) <= INT32_MAX);
  TORCH_CHECK(output.size(0) == experts && output.size(1) == cap && output.size(2) == width);
  if (!cap || !experts) return;
  auto stream = c10::xpu::getCurrentXPUStream(inputs.get_device());
  GreedyKernelArguments args{inputs.data_ptr(), nullptr, weights.data_ptr(), nullptr, nullptr,
      output.data_ptr(), counts.data_ptr<int>(), int(width), int(inner), int(experts),
      experts * cap, nullptr, false, false, int(weights.size(1))};
  if (dtype == at::kBFloat16) select_batched_w16<GreedyDtype::BF16>(stream.queue(), args, int(cap));
  else select_batched_w16<GreedyDtype::FP16>(stream.queue(), args, int(cap));
}

TORCH_LIBRARY_FRAGMENT(_xpu_C, ops) {
  ops.def("cri_batched_w16(Tensor inputs, Tensor weights, Tensor counts, Tensor(a!) output) -> ()");
  ops.impl("cri_batched_w16", at::kXPU, &batched_w16);
}
}