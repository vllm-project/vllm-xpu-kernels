// SPDX-License-Identifier: Apache-2.0
#include "greedy_mxfp4_traits.hpp"
#include "../kernel/xe_moe_gemm_greedy.hpp"

namespace gpu::cutlass_kernel::grouped_gemm {

template void launch_greedy_config<
    GreedyDtype::MXFP4,
    GreedyTraits<GreedyDtype::MXFP4>::MidN,
    GreedyTraits<GreedyDtype::MXFP4>::TileK,
    GreedyStore::Aligned>(sycl::queue&, GreedyArguments, int);

bool launch_mxfp4_wide(sycl::queue& stream, GreedyArguments args) {
  if (args.bias || args.plan_offset != 0 || args.n < 1536 || args.k < 1024 ||
      args.groups <= 0 || args.total_rows <= 0)
    return false;
  if ((int64_t(args.n) * 2) % 64 != 0 ||
      (reinterpret_cast<uintptr_t>(args.d) & 63) != 0)
    return false;
  if (greedy::is_decode_shape(args.total_rows) ||
      args.total_rows <= int64_t(args.groups) * 320)
    return false;
  const bool aligned64 = (((int64_t(args.k) + 31) / 32) % 16 == 0) &&
                         args.n % 64 == 0 &&
                         (reinterpret_cast<uintptr_t>(args.sa) & 63) == 0 &&
                         (reinterpret_cast<uintptr_t>(args.sb) & 63) == 0;
  const bool aligned4 = args.n % 64 == 0 &&
                        (reinterpret_cast<uintptr_t>(args.sa) & 3) == 0 &&
                        (reinterpret_cast<uintptr_t>(args.sb) & 63) == 0;
  if (!aligned64 && !aligned4) return false;
  const auto device = stream.get_device();
  const int64_t avg_m = args.total_rows / args.groups;
  if (args.groups >= 128 && args.k >= 2048 && avg_m < 512) return false;
  const int msu = greedy_device_msu(device);
  const int cores = greedy_workers(stream);
  const bool mid384 = args.n == 1536 || args.n == 3072;
  const int64_t large_tiles =
      int64_t(args.groups) * ((avg_m + 255) / 256) * ((args.n + 511) / 512);
  const bool no_barrier = aligned64 && msu == 20 && args.k >= 2048 &&
                          avg_m > 768 && avg_m <= 2048 &&
                          large_tiles <= 12 * int64_t(cores);
  if (aligned64) {
    if (no_barrier) {
      if (mid384)
        launch_greedy_general<
            GreedyDtype::MXFP4,
            384,
            512,
            128,
            GreedyStore::Aligned,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            -1>(stream, args, 0, 0);
      else
        launch_greedy_general<
            GreedyDtype::MXFP4,
            256,
            512,
            128,
            GreedyStore::Aligned,
            false,
            false,
            false,
            false,
            false,
            false,
            false,
            -1>(stream, args, 0, 0);
      return true;
    }
    if (mid384)
      launch_greedy_general<
          GreedyDtype::MXFP4,
          384,
          512,
          128,
          GreedyStore::Aligned,
          false,
          false,
          false,
          false,
          false,
          false,
          false,
          1>(stream, args, 0, 0);
    else
      launch_greedy_general<
          GreedyDtype::MXFP4,
          256,
          512,
          128,
          GreedyStore::Aligned,
          false,
          false,
          false,
          false,
          false,
          false,
          false,
          1>(stream, args, 0, 0);
    return true;
  }
  if (mid384)
    launch_greedy_general<
        GreedyDtype::MXFP4,
        384,
        512,
        128,
        GreedyStore::NativeNoBias,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        1>(stream, args, 0, 0);
  else
    launch_greedy_general<
        GreedyDtype::MXFP4,
        256,
        512,
        128,
        GreedyStore::NativeNoBias,
        false,
        false,
        false,
        false,
        false,
        false,
        false,
        1>(stream, args, 0, 0);
  return true;
}

}  // namespace gpu::cutlass_kernel::grouped_gemm
