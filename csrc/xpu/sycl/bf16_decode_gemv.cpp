// 128-GRF Xe2 small-M BF16/FP16 linear decode GEMM:
//   out[M, N] = A[M, K] @ B[N, K]^T (+ bias[N])
//
// Targets small/medium dense projections (routers, low-rank controllers,
// LoRA, unfused GQA/attention projections, auxiliary heads) at decode and
// batched-decode sizes (M = 1..32) where oneDNN's fixed primitive dispatch
// (~30-32 us floor on BMG) dominates execution time.
//
// Zero prepacking (standard PyTorch F.linear [N, K] row-major weight layout),
// zero allocations, 128-GRF, 0 register spills, XPU-graph safe.

#include <cstdint>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include "utils.h"
#include "xpu/ops.h"

namespace {

constexpr int kSubGroupSize = 16;

// K-major 128-GRF GEMV/small-GEMM.
// Each subgroup (16 lanes) splits K in chunks of KCV elements (KCV=4 for
// short K < 128 so K=64 fills all 16 lanes in 1 coalesced 128B load; KCV=8
// for K >= 128 for 256B coalesced loads) and computes NR output columns x MC
// rows. Grid tiles both N and M so concurrency M=1..32 scales across Xe-cores.
template <typename T, int KCV, int NR, int SGS_PER_WG, int MC>
struct Bf16DecodeGemmKernel {
  const T* A;
  const T* B;
  const T* Bias;
  T* Out;
  int M, N, K, nblocks;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>,
        sycl::ext::intel::experimental::grf_size<128>};
  }

  void operator()(sycl::nd_item<1> it) const {
    auto sg = it.get_sub_group();
    const int wg = static_cast<int>(it.get_group(0));
    const int mt = wg / nblocks;
    const int nb = wg % nblocks;
    const int m0 = mt * MC;
    if (m0 >= M) return;
    const int mc = sycl::min(MC, M - m0);

    const int sgid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int n0 = (nb * SGS_PER_WG + sgid) * NR;
    if (n0 >= N) return;

    const T* a_rows[MC];
#pragma unroll
    for (int m = 0; m < MC; ++m) {
      const int mr = (m < mc) ? m : (mc - 1);
      a_rows[m] = A + static_cast<int64_t>(m0 + mr) * K;
    }

    float acc[NR][MC];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
#pragma unroll
      for (int m = 0; m < MC; ++m) {
        acc[r][m] = 0.0f;
      }
    }

    using VecT = sycl::vec<T, KCV>;

    for (int kb = lane * KCV; kb < K; kb += kSubGroupSize * KCV) {
      float af[MC][KCV];
#pragma unroll
      for (int m = 0; m < MC; ++m) {
        const VecT av = *reinterpret_cast<const VecT*>(a_rows[m] + kb);
#pragma unroll
        for (int j = 0; j < KCV; ++j) {
          af[m][j] = static_cast<float>(av[j]);
        }
      }

#pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = n0 + r;
        if (n >= N) break;
        const VecT wv = *reinterpret_cast<const VecT*>(
            B + static_cast<int64_t>(n) * K + kb);
        float wf[KCV];
#pragma unroll
        for (int j = 0; j < KCV; ++j) {
          wf[j] = static_cast<float>(wv[j]);
        }
#pragma unroll
        for (int m = 0; m < MC; ++m) {
          float d = 0.0f;
#pragma unroll
          for (int j = 0; j < KCV; ++j) {
            d += wf[j] * af[m][j];
          }
          acc[r][m] += d;
        }
      }
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const int n = n0 + r;
      const float bval = (Bias && n < N) ? static_cast<float>(Bias[n]) : 0.0f;
#pragma unroll
      for (int m = 0; m < MC; ++m) {
        const float v =
            sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
        if (lane == 0 && m < mc && n < N) {
          Out[static_cast<int64_t>(m0 + m) * N + n] = static_cast<T>(v + bval);
        }
      }
    }
  }
};

template <typename T, int KCV, int NR, int SGS, int MC>
void launch_gemm(
    sycl::queue& q,
    const T* A,
    const T* B,
    const T* Bias,
    T* Out,
    int64_t M,
    int64_t N,
    int64_t K) {
  const int nblocks = static_cast<int>((N + NR * SGS - 1) / (NR * SGS));
  const int mtiles = static_cast<int>((M + MC - 1) / MC);
  const sycl::range<1> local(SGS * kSubGroupSize);
  const sycl::range<1> global(
      static_cast<size_t>(mtiles) * nblocks * SGS * kSubGroupSize);

  q.submit([&](sycl::handler& cgh) {
    cgh.parallel_for(
        sycl::nd_range<1>(global, local),
        Bf16DecodeGemmKernel<T, KCV, NR, SGS, MC>{
            A,
            B,
            Bias,
            Out,
            static_cast<int>(M),
            static_cast<int>(N),
            static_cast<int>(K),
            nblocks});
  });
}

template <typename T>
void dispatch_typed(
    sycl::queue& q,
    const T* A,
    const T* B,
    const T* Bias,
    T* Out,
    int64_t M,
    int64_t N,
    int64_t K) {
  if (K < 128) {
    // Short-K (e.g. K=64): KCV=4 fills all 16 lanes in 1 coalesced 128B load.
    if (M == 1) {
      launch_gemm<T, 4, 4, 8, 1>(q, A, B, Bias, Out, M, N, K);
    } else if (M <= 4) {
      launch_gemm<T, 4, 4, 8, 4>(q, A, B, Bias, Out, M, N, K);
    } else {
      launch_gemm<T, 4, 2, 8, 8>(q, A, B, Bias, Out, M, N, K);
    }
    return;
  }

  // Standard/tall-K (K >= 128, K % 8 == 0): KCV=8 (256B coalesced per SG).
  if (N <= 128) {
    // Small N (e.g. routers 128xH, ctrl_down 64x4608, sink 24x2304):
    // use NR=1, SGS=2 for maximum WG parallelism across all 32 Xe-cores.
    if (M == 1) {
      launch_gemm<T, 8, 1, 2, 1>(q, A, B, Bias, Out, M, N, K);
    } else {
      launch_gemm<T, 8, 1, 2, 4>(q, A, B, Bias, Out, M, N, K);
    }
  } else if (N <= 1024 && M == 1) {
    // Medium-small N at M=1 (e.g. 384x2304, 1024x2304): NR=1, SGS=4 gives
    // 96-256 WGs to saturate all Xe-cores.
    launch_gemm<T, 8, 1, 4, 1>(q, A, B, Bias, Out, M, N, K);
  } else {
    // Medium N (e.g. 384x2304, 1024x2304 at M>1, or larger N):
    if (M == 1) {
      launch_gemm<T, 8, 4, 8, 1>(q, A, B, Bias, Out, M, N, K);
    } else {
      launch_gemm<T, 8, 2, 8, 4>(q, A, B, Bias, Out, M, N, K);
    }
  }
}

}  // namespace

void bf16_decode_gemv(
    torch::Tensor& out,
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias) {
  TORCH_CHECK(
      input.is_xpu() && weight.is_xpu() && out.is_xpu(),
      "bf16_decode_gemv: input, weight, and out must be XPU tensors");
  TORCH_CHECK(
      input.get_device() == weight.get_device() &&
          input.get_device() == out.get_device(),
      "bf16_decode_gemv: input, weight, and out must be on the same device");
  TORCH_CHECK(
      input.is_contiguous() && weight.is_contiguous() && out.is_contiguous(),
      "bf16_decode_gemv: input, weight, and out must be contiguous");
  TORCH_CHECK(
      input.dim() == 2 && weight.dim() == 2 && out.dim() == 2,
      "bf16_decode_gemv: input [M, K], weight [N, K], out [M, N] must be 2D");
  const int64_t M = input.size(0);
  const int64_t K = input.size(1);
  const int64_t N = weight.size(0);
  TORCH_CHECK(
      weight.size(1) == K && out.size(0) == M && out.size(1) == N,
      "bf16_decode_gemv: shape mismatch");
  TORCH_CHECK(
      input.scalar_type() == weight.scalar_type() &&
          input.scalar_type() == out.scalar_type() &&
          (input.scalar_type() == at::kBFloat16 ||
           input.scalar_type() == at::kHalf),
      "bf16_decode_gemv: input, weight, and out must be matching bf16 or fp16");
  if (bias.has_value()) {
    TORCH_CHECK(
        bias->is_xpu() && bias->get_device() == input.get_device(),
        "bf16_decode_gemv: bias must be on the same XPU device as input");
    TORCH_CHECK(
        bias->is_contiguous() && bias->dim() == 1 && bias->size(0) == N &&
            bias->scalar_type() == input.scalar_type(),
        "bf16_decode_gemv: bias must be contiguous 1D [N] matching input");
  }
  TORCH_CHECK(
      K > 0 && ((K < 128 && K % 4 == 0) || (K >= 128 && K % 8 == 0)),
      "bf16_decode_gemv: K must be a multiple of 4 (K < 128) or 8 (K >= 128)");

  const size_t vec_align = (K < 128) ? 8 : 16;
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(input.data_ptr()) % vec_align) == 0 &&
          (reinterpret_cast<uintptr_t>(weight.data_ptr()) % vec_align) == 0,
      "bf16_decode_gemv: input and weight base pointers must be ",
      vec_align,
      "-byte aligned");

  if (M == 0 || N == 0) return;

  const at::DeviceGuard device_guard(input.device());
  auto& q = vllm::xpu::vllmGetQueue(input.get_device());
  if (input.scalar_type() == at::kBFloat16) {
    using T = sycl::ext::oneapi::bfloat16;
    dispatch_typed<T>(
        q,
        reinterpret_cast<const T*>(input.data_ptr()),
        reinterpret_cast<const T*>(weight.data_ptr()),
        bias.has_value() ? reinterpret_cast<const T*>(bias->data_ptr())
                         : nullptr,
        reinterpret_cast<T*>(out.data_ptr()),
        M,
        N,
        K);
  } else {
    using T = sycl::half;
    dispatch_typed<T>(
        q,
        reinterpret_cast<const T*>(input.data_ptr()),
        reinterpret_cast<const T*>(weight.data_ptr()),
        bias.has_value() ? reinterpret_cast<const T*>(bias->data_ptr())
                         : nullptr,
        reinterpret_cast<T*>(out.data_ptr()),
        M,
        N,
        K);
  }
}
