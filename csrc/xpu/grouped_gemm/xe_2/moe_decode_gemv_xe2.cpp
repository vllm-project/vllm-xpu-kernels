// 128-GRF Battlemage (Xe2) MoE decode GEMV for NVFP4 (gs=16) and MXFP4 (gs=32).
//
// Targets small decode batches (default total_rows <= 8, BMG only) where
// CUTLASS grouped_gemm_xe2's 256-GRF persistent DPAS kernel is overhead-bound.
// Zero global atomics, zero host sync, zero spills, XPU-graph safe.
//
// Supported layouts (identical to cutlass_grouped_gemm_xe2):
//   NVFP4: A [rows, K] fp16/bf16, B [E, N, K/2] e2m1x2/u8, S [E, N, K/16] e4m3
//   MXFP4: A [rows, K] fp16/bf16, B [E, N, K/2] e2m1x2, S [E, N, K/32] e8m0/u8

#include "moe_decode_gemv_xe2.h"

#include <algorithm>
#include <cstdlib>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include "csrc/utils.h"

namespace MoE {

namespace {

constexpr int kSubGroupSize = 16;

enum class DecodeQuantKind {
  NVFP4,
  MXFP4,
};

// Branchless, zero-LUT E2M1 nibble (0..15) -> 2 * float32 value.
// Caller folds 0.5f into the group scale once per 16/32 weights.
// Packed 4-bit table: 0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12.
inline float decode_e2m1_x2(uint32_t nib) {
  const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
  const float v = static_cast<float>(static_cast<int>(mag));
  return (nib & 8u) ? -v : v;
}

// Branchless IEEE/OCP FP8 E4M3FN byte -> float32 (handles subnormals).
inline float decode_e4m3fn_u8(uint8_t sb) {
  const uint32_t sign = static_cast<uint32_t>(sb & 0x80u) << 24;
  const uint32_t exp = (sb >> 3) & 0xFu;
  const uint32_t mant = sb & 0x7u;
  const uint32_t norm_bits = sign | ((exp + 120u) << 23) | (mant << 20);
  const float norm_v = sycl::bit_cast<float>(norm_bits);
  const float sub_scale = (sb & 0x80u) ? (-1.0f / 512.0f) : (1.0f / 512.0f);
  const float sub_v = static_cast<float>(mant) * sub_scale;
  return (exp != 0u) ? norm_v : sub_v;
}

// OCP E8M0 power-of-two scale byte -> float32.
inline float decode_e8m0_u8(uint8_t sb) {
  const uint32_t bits = static_cast<uint32_t>(sb) << 23;
  return sycl::bit_cast<float>(bits);
}

// Find the slot-th active expert (rows[e] > 0) and its starting row offset.
inline void resolve_active_expert(
    const sycl::nd_item<1>& it,
    const int* rows,
    int E,
    int slot,
    const sycl::local_accessor<int, 1>& slm) {
  const int wi = static_cast<int>(it.get_local_id(0));
  const int ws = static_cast<int>(it.get_local_range(0));
  const int chunk = (E + ws - 1) / ws;
  const int i0 = sycl::min(E, wi * chunk);
  const int i1 = sycl::min(E, i0 + chunk);
  int cnt = 0;
  int rsum = 0;
  for (int i = i0; i < i1; ++i) {
    const int r = rows[i];
    cnt += (r > 0) ? 1 : 0;
    rsum += r;
  }
  const int ecnt =
      sycl::exclusive_scan_over_group(it.get_group(), cnt, sycl::plus<int>());
  const int erows =
      sycl::exclusive_scan_over_group(it.get_group(), rsum, sycl::plus<int>());
  if (wi == 0) {
    slm[0] = -1;
    slm[1] = 0;
  }
  sycl::group_barrier(it.get_group());
  if (slot >= ecnt && slot < ecnt + cnt) {
    int seen = ecnt;
    int pre = erows;
    for (int i = i0; i < i1; ++i) {
      const int r = rows[i];
      if (r > 0) {
        if (seen == slot) {
          slm[0] = i;
          slm[1] = pre;
          break;
        }
        ++seen;
      }
      pre += r;
    }
  }
  sycl::group_barrier(it.get_group());
}

// ---------------------------------------------------------------------------
// K-major 4-bit decode GEMV for NVFP4 (gs=16) and MXFP4 (gs=32)
//   B layout: [E, N, K/2] uint8 (low nibble = 2j, high nibble = 2j+1)
//   S layout: [E, N, K/G] uint8 (E4M3 for NVFP4, E8M0 for MXFP4)
//
// Each subgroup (16 lanes) splits K in chunks of KCV=16 (uint2 = 8B/lane,
// 128B coalesced per subgroup = 2 full cachelines) and computes NR=4 output
// columns at 128-GRF with zero spills and zero global atomics.
//
// Fast path (m_e == 1): single-row register loop (peak single-stream BW).
// Multi-row path (m_e > 1): processes up to MC=4 rows per pass over weights
// in two 8-element activation half-chunks so weights are read once per 4 rows
// without spilling out of 128 GRF.
// ---------------------------------------------------------------------------
template <typename T, DecodeQuantKind KIND, int NR, int SGS_PER_WG>
struct MoeFp4DecodeGemvKernel {
  const T* A;
  const uint8_t* B;
  const uint8_t* S;
  const T* Bias;
  const int* rows;
  T* D;
  int N, K, E, nblocks;
  sycl::local_accessor<int, 1> slm;

  static constexpr int KCV = 16;  // 8B/lane x 16 lanes = 128B (2 cachelines)
  static constexpr int G = (KIND == DecodeQuantKind::NVFP4) ? 16 : 32;
  static constexpr int MC_MULTI = 4;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<kSubGroupSize>,
        sycl::ext::intel::experimental::grf_size<128>};
  }

  void operator()(sycl::nd_item<1> it) const {
    auto sg = it.get_sub_group();
    const int wg = static_cast<int>(it.get_group(0));
    const int slot = wg / nblocks;
    const int nb = wg % nblocks;

    resolve_active_expert(it, rows, E, slot, slm);
    const int e = slm[0];
    const int pre = slm[1];
    if (e < 0) return;

    const int m_e = rows[e];
    const int sgid = static_cast<int>(sg.get_group_linear_id());
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int n0 = (nb * SGS_PER_WG + sgid) * NR;
    if (n0 >= N) return;

    const int ngroups = K / G;
    const uint8_t* Be = B + static_cast<int64_t>(e) * N * (K / 2);
    const uint8_t* Se = S + static_cast<int64_t>(e) * N * ngroups;
    const T* Biase = Bias ? (Bias + static_cast<int64_t>(e) * N) : nullptr;

    using WV = sycl::vec<uint32_t, 2>;  // 8 bytes = 16 E2M1 nibbles
    using AV = sycl::vec<T, 8>;         // 16 bytes = 8 fp16/bf16 elements

    if (m_e == 1) {
      const T* a_row = A + static_cast<int64_t>(pre) * K;
      float acc[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

      for (int kb = lane * KCV; kb < K; kb += kSubGroupSize * KCV) {
        const AV* ap = reinterpret_cast<const AV*>(a_row + kb);
        const AV v0 = ap[0];
        const AV v1 = ap[1];
        float af0[8], af1[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          af0[j] = static_cast<float>(v0[j]);
          af1[j] = static_cast<float>(v1[j]);
        }
        const int g = kb / G;

#pragma unroll
        for (int r = 0; r < NR; ++r) {
          const int n = n0 + r;
          if (n >= N) break;
          const WV w = *reinterpret_cast<const WV*>(
              Be + static_cast<int64_t>(n) * (K / 2) + (kb >> 1));
          const uint8_t sb = Se[static_cast<int64_t>(n) * ngroups + g];
          const float s =
              0.5f * ((KIND == DecodeQuantKind::NVFP4) ? decode_e4m3fn_u8(sb)
                                                       : decode_e8m0_u8(sb));
          float d = 0.0f;
          const uint32_t w0 = w[0];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            d += decode_e2m1_x2((w0 >> (4 * j)) & 0xFu) * af0[j];
          }
          const uint32_t w1 = w[1];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            d += decode_e2m1_x2((w1 >> (4 * j)) & 0xFu) * af1[j];
          }
          acc[r] += d * s;
        }
      }

#pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = n0 + r;
        const float bval =
            (Biase && n < N) ? static_cast<float>(Biase[n]) : 0.0f;
        const float v =
            sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
        if (lane == 0 && n < N) {
          D[static_cast<int64_t>(pre) * N + n] = static_cast<T>(v + bval);
        }
      }
      return;
    }

    // Multi-row path (m_e >= 2): reuse each expert's weights across up to 4
    // token rows per pass so stacked routing (e.g. topk <= 4 or hot experts)
    // never re-reads weights row-by-row.
    for (int m0 = 0; m0 < m_e; m0 += MC_MULTI) {
      const int mc = sycl::min(MC_MULTI, m_e - m0);
      const T* a_rows[MC_MULTI];
#pragma unroll
      for (int m = 0; m < MC_MULTI; ++m) {
        const int mr = (m < mc) ? m : (mc - 1);
        a_rows[m] = A + static_cast<int64_t>(pre + m0 + mr) * K;
      }

      float acc[NR][MC_MULTI];
#pragma unroll
      for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int m = 0; m < MC_MULTI; ++m)
          acc[r][m] = 0.0f;

      for (int kb = lane * KCV; kb < K; kb += kSubGroupSize * KCV) {
        const int g = kb / G;

        // Half 0 (elements 0..7): keeps live activation regs at 32 floats.
        float af[MC_MULTI][8];
#pragma unroll
        for (int m = 0; m < MC_MULTI; ++m) {
          const AV v0 = *reinterpret_cast<const AV*>(a_rows[m] + kb);
#pragma unroll
          for (int j = 0; j < 8; ++j) af[m][j] = static_cast<float>(v0[j]);
        }

        float d_half[NR][MC_MULTI];
        float scales_r[NR];
        uint32_t w1_r[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          const int n = n0 + r;
          if (n >= N) break;
          const WV w = *reinterpret_cast<const WV*>(
              Be + static_cast<int64_t>(n) * (K / 2) + (kb >> 1));
          const uint8_t sb = Se[static_cast<int64_t>(n) * ngroups + g];
          scales_r[r] =
              0.5f * ((KIND == DecodeQuantKind::NVFP4) ? decode_e4m3fn_u8(sb)
                                                       : decode_e8m0_u8(sb));
          w1_r[r] = w[1];
          const uint32_t w0 = w[0];
#pragma unroll
          for (int m = 0; m < MC_MULTI; ++m) d_half[r][m] = 0.0f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float q = decode_e2m1_x2((w0 >> (4 * j)) & 0xFu);
#pragma unroll
            for (int m = 0; m < MC_MULTI; ++m) d_half[r][m] += q * af[m][j];
          }
        }

        // Half 1 (elements 8..15): reuse af registers and w1_r / scales_r.
#pragma unroll
        for (int m = 0; m < MC_MULTI; ++m) {
          const AV v1 = *reinterpret_cast<const AV*>(a_rows[m] + kb + 8);
#pragma unroll
          for (int j = 0; j < 8; ++j) af[m][j] = static_cast<float>(v1[j]);
        }
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          const int n = n0 + r;
          if (n >= N) break;
          const uint32_t w1 = w1_r[r];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float q = decode_e2m1_x2((w1 >> (4 * j)) & 0xFu);
#pragma unroll
            for (int m = 0; m < MC_MULTI; ++m) d_half[r][m] += q * af[m][j];
          }
          const float s = scales_r[r];
#pragma unroll
          for (int m = 0; m < MC_MULTI; ++m) acc[r][m] += d_half[r][m] * s;
        }
      }

#pragma unroll
      for (int r = 0; r < NR; ++r) {
        const int n = n0 + r;
        const float bval =
            (Biase && n < N) ? static_cast<float>(Biase[n]) : 0.0f;
#pragma unroll
        for (int m = 0; m < MC_MULTI; ++m) {
          const float v =
              sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
          if (lane == 0 && m < mc && n < N) {
            D[static_cast<int64_t>(pre + m0 + m) * N + n] =
                static_cast<T>(v + bval);
          }
        }
      }
    }
  }
};

template <typename T, DecodeQuantKind KIND, int NR, int SGS>
void launch_fp4_gemv(
    sycl::queue& q,
    const T* A,
    const uint8_t* B,
    const uint8_t* S,
    const T* Bias,
    const int* rows,
    T* D,
    int64_t total_rows,
    int64_t N,
    int64_t K,
    int64_t E) {
  const int nblocks = static_cast<int>((N + NR * SGS - 1) / (NR * SGS));
  const int64_t slots = std::min<int64_t>(total_rows, E);
  if (slots == 0) return;

  const sycl::range<1> local(SGS * kSubGroupSize);
  const sycl::range<1> global(slots * nblocks * SGS * kSubGroupSize);

  q.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<int, 1> slm(sycl::range<1>(2), cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(global, local),
        MoeFp4DecodeGemvKernel<T, KIND, NR, SGS>{
            A,
            B,
            S,
            Bias,
            rows,
            D,
            static_cast<int>(N),
            static_cast<int>(K),
            static_cast<int>(E),
            nblocks,
            slm});
  });
}

// Read dynamically so tests can toggle GEMV vs CUTLASS within one process.
bool gemv_enabled() {
  const char* env = std::getenv("VLLM_XPU_MOE_DECODE_GEMV");
  if (!env || env[0] == '\0') return true;
  if (env[0] == '0' && env[1] == '\0') return false;
  return true;
}

int max_rows_threshold() {
  const char* env = std::getenv("VLLM_XPU_MOE_DECODE_GEMV_MAX_ROWS");
  if (!env || env[0] == '\0') return 8;
  char* end = nullptr;
  long v = std::strtol(env, &end, 10);
  if (end == env || *end != '\0' || v < 0) return 8;
  return static_cast<int>(v);
}

template <typename T>
bool dispatch_typed(
    const torch::Tensor& ptr_A,
    const torch::Tensor& ptr_B,
    const at::Tensor& scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor& ptr_D,
    const torch::Tensor& rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  const auto B_dtype = ptr_B.scalar_type();
  const auto S_dtype = scales.scalar_type();
  const int64_t total_rows = ptr_A.size(0);
  const int max_rows = max_rows_threshold();
  if (total_rows == 0 || total_rows > max_rows) return false;

  // Mirror CUTLASS grouped_gemm_xe2_interface.hpp dtype & geometry contracts
  // strictly so invalid inputs fall through to CUTLASS's TORCH_CHECKs.
  if (N % 8 != 0 || K % 32 != 0) return false;
  if (ptr_B.dim() != 3 || ptr_B.size(0) != num_experts ||
      ptr_B.size(1) != N || ptr_B.size(2) != K / 2) {
    return false;
  }

  const bool is_nvfp4 =
      (B_dtype == at::kFloat4_e2m1fn_x2 || B_dtype == at::kByte) &&
      S_dtype == at::kFloat8_e4m3fn && scales.dim() == 3 &&
      scales.size(0) == num_experts && scales.size(1) == N &&
      scales.size(2) == K / 16;

  // MXFP4 requires float4_e2m1fn_x2 weights (not bare uint8, which CUTLASS
  // rejects as w16a16 with scales).
  const bool is_mxfp4 =
      B_dtype == at::kFloat4_e2m1fn_x2 &&
      (S_dtype == at::kByte || S_dtype == at::kFloat8_e8m0fnu) &&
      scales.dim() == 3 && scales.size(0) == num_experts &&
      scales.size(1) == N && scales.size(2) == K / 32;

  if (!is_nvfp4 && !is_mxfp4) return false;

  auto& q = vllm::xpu::vllmGetQueue(ptr_A.get_device());
  const T* a_ptr = reinterpret_cast<const T*>(ptr_A.data_ptr());
  const uint8_t* b_ptr = reinterpret_cast<const uint8_t*>(ptr_B.data_ptr());
  const uint8_t* s_ptr = reinterpret_cast<const uint8_t*>(scales.data_ptr());
  const T* bias_ptr = ptr_bias.has_value()
                          ? reinterpret_cast<const T*>(ptr_bias->data_ptr())
                          : nullptr;
  const int* r_ptr = rows_per_expert.data_ptr<int>();
  T* d_ptr = reinterpret_cast<T*>(ptr_D.data_ptr());

  if (is_nvfp4) {
    launch_fp4_gemv<T, DecodeQuantKind::NVFP4, 4, 8>(
        q, a_ptr, b_ptr, s_ptr, bias_ptr, r_ptr, d_ptr, total_rows, N, K,
        num_experts);
    return true;
  }

  launch_fp4_gemv<T, DecodeQuantKind::MXFP4, 4, 8>(
      q, a_ptr, b_ptr, s_ptr, bias_ptr, r_ptr, d_ptr, total_rows, N, K,
      num_experts);
  return true;
}

}  // namespace

bool try_moe_decode_gemv_xe2(
    const torch::Tensor& ptr_A,
    const torch::Tensor& ptr_B,
    const c10::optional<at::Tensor>& ptr_scales,
    const c10::optional<at::Tensor>& ptr_bias,
    torch::Tensor& ptr_D,
    const torch::Tensor& rows_per_expert,
    int64_t N,
    int64_t K,
    int64_t num_experts) {
  if (!gemv_enabled()) return false;
  if (!ptr_scales.has_value()) return false;
  if (!vllm::xpu::is_bmg(ptr_A.get_device())) return false;
  if (!ptr_A.is_contiguous() || !ptr_B.is_contiguous() ||
      !ptr_scales->is_contiguous() || !ptr_D.is_contiguous() ||
      !rows_per_expert.is_contiguous()) {
    return false;
  }
  if (ptr_bias.has_value()) {
    if (!ptr_bias->is_contiguous() ||
        ptr_bias->scalar_type() != ptr_A.scalar_type() ||
        ptr_bias->dim() != 2 || ptr_bias->size(0) != num_experts ||
        ptr_bias->size(1) != N) {
      return false;
    }
  }
  if (ptr_A.dim() != 2 || ptr_D.dim() != 2 || ptr_A.size(1) != K ||
      ptr_D.size(0) != ptr_A.size(0) || ptr_D.size(1) != N ||
      ptr_D.scalar_type() != ptr_A.scalar_type() ||
      rows_per_expert.scalar_type() != at::kInt ||
      rows_per_expert.numel() != num_experts) {
    return false;
  }

  if (ptr_A.scalar_type() == at::kBFloat16) {
    return dispatch_typed<sycl::ext::oneapi::bfloat16>(
        ptr_A, ptr_B, *ptr_scales, ptr_bias, ptr_D, rows_per_expert, N, K,
        num_experts);
  }
  if (ptr_A.scalar_type() == at::kHalf) {
    return dispatch_typed<sycl::half>(
        ptr_A, ptr_B, *ptr_scales, ptr_bias, ptr_D, rows_per_expert, N, K,
        num_experts);
  }
  return false;
}

}  // namespace MoE
