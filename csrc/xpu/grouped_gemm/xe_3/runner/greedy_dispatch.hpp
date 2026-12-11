// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace gpu::cutlass_kernel::grouped_gemm {

// MXFP4W2: MXFP4 on the w2 entry, with its own kernel instances.
enum class GreedyDtype {
  BF16,
  FP16,
  MXFP8,
  MXFP4,
  W4A8,
  FP8Tensor,
  FP8Block,
  MXFP4W2
};

constexpr bool is_mxfp4(GreedyDtype dtype) {
  return dtype == GreedyDtype::MXFP4 || dtype == GreedyDtype::MXFP4W2;
}

// The dtypes on MXFP8's e4m3 block-scaled DPAS: MXFP8 itself and W4A8, whose
// 4-bit B is converted to e4m3 in registers. They share MXFP8's tiles and
// store pipelines.
constexpr bool is_mxfp8_dpas(GreedyDtype dtype) {
  return dtype == GreedyDtype::MXFP8 || dtype == GreedyDtype::W4A8;
}

// Prepacked B (see mainloop/xe_moe_prepacked_b.hpp): the weights are stored
// as the DPAS B register image and land in the
// MMA fragment with plain 2D loads, without the VNNI/transpose load and the
// register reorder. Gated by B element width; each gate changes the weight
// layout the kernel expects, so it must match the host prepack, which asks
// greedy_b_prepack_group() through xe3_grouped_gemm_b_prepack_group.
#ifndef MOE_PREPACKED_B_LOAD_MXFP4
  #define MOE_PREPACKED_B_LOAD_MXFP4 1
#endif
#ifndef MOE_PREPACKED_B_LOAD_FP8
  #define MOE_PREPACKED_B_LOAD_FP8 1
#endif
#ifndef MOE_PREPACKED_B_LOAD_BF16
  #define MOE_PREPACKED_B_LOAD_BF16 1
#endif
// K atoms per prepack group, stored back to back per 16-wide N block; must
// divide the dtype's K tile in DPAS atoms.
#ifndef MOE_PREPACKED_B_ATOM_GROUP_BF16
  #define MOE_PREPACKED_B_ATOM_GROUP_BF16 2
#endif
#ifndef MOE_PREPACKED_B_ATOM_GROUP_FP8
  #define MOE_PREPACKED_B_ATOM_GROUP_FP8 2
#endif
#ifndef MOE_PREPACKED_B_ATOM_GROUP_MXFP4
  #define MOE_PREPACKED_B_ATOM_GROUP_MXFP4 1
#endif

// K atoms per prepack group of a dtype's weights, 0 when its kernel reads B
// unpacked. Per-tensor FP8 runs a 32-wide K tile (one e4m3 atom), so it does
// not group. W4A8 is always prepacked, in single-atom groups: its e2m1 ->
// e4m3 conversion maps each 4-bit register to two 8-bit ones of the same N
// block, which needs the atoms in register order, and its host prepack also
// re-places each dword's bits (cute::Xe_Dequantize_B::place).
constexpr int greedy_b_prepack_group(GreedyDtype dtype) {
  switch (dtype) {
    case GreedyDtype::BF16:
    case GreedyDtype::FP16:
      return MOE_PREPACKED_B_LOAD_BF16 ? MOE_PREPACKED_B_ATOM_GROUP_BF16 : 0;
    case GreedyDtype::MXFP8:
    case GreedyDtype::FP8Block:
    case GreedyDtype::FP8Tensor:
      return MOE_PREPACKED_B_LOAD_FP8 ? MOE_PREPACKED_B_ATOM_GROUP_FP8 : 0;
    case GreedyDtype::MXFP4:
    case GreedyDtype::MXFP4W2:
      return MOE_PREPACKED_B_LOAD_MXFP4 ? MOE_PREPACKED_B_ATOM_GROUP_MXFP4 : 0;
    case GreedyDtype::W4A8:
      return 1;
  }
  return 0;
}

// How the caller picks between the two tile handouts. Default dispatches per
// shape and is the serving path; the other two pin one schedule for a bisect
// or a paired measurement.
enum class GreedyScheduler { Default, Static, Dynamic };

// What every greedy kernel captures.
struct GreedyKernelArguments {
  const void* a;
  const void* sa;
  const void* b;
  const void* sb;
  const float* bias;
  void* d;
  const int* counts;
  int n, k, groups;
  // Per-expert counts stay on the device, but the packed row total is known
  // on the host and bounds the largest possible uniform expert.
  int64_t total_rows;
  // A single device int32, zero-initialized before every launch, used as the
  // shared atomic work-stealing counter that drives cross-core (dynamic) tile
  // scheduling on top of the greedy row-bucketed tile-shape selection.
  int32_t* tile_counter;
  // Selects how absolute tile indices are handed out across workgroups:
  // dynamic atomic work-stealing (true) or a fixed grid stride (false). The
  // greedy row-bucketed tile shapes are identical either way.
  bool dynamic_scheduler;
  bool stream_d;
  // K extent of each expert's B. Equals k, except for prepacked weights whose
  // K is not a whole prepack group: their image is zero-padded to one.
  int b_k;
};

// Which kernel of an MXFP4 split launch runs the tiles (see launch_greedy).
enum class GreedyDecodeGate : int {
  None,     // not split
  Prefill,  // prefill kernel: exits when every expert fits one Tiny row tile
  Decode    // general kernel: runs only its decode schedule
};

// A launch's arguments: the kernels' plus what only some of them capture.
struct GreedyArguments : GreedyKernelArguments {
  // Byte offset from counts to the layer's compacted decode plan in device
  // memory, 0 for none (see shares_decode_plan): the MXFP4 w13 launch writes
  // the plan, the w2 launch of the same layer reads it instead of building
  // its own. Only the MXFP4 kernels capture it, so no other dtype's kernel
  // arguments change; and as 4 bytes, not a pointer, theirs keep their size.
  int plan_offset = 0;
  // The caller asked for "static" or "dynamic": the device keeps that handout.
  bool scheduler_pinned = false;
  // The plan was written before the launch (remap_hidden_states).
  bool plan_ready = false;
  // MXFP4 split launch half; captured by the MXFP4 kernels only.
  GreedyDecodeGate decode_gate = GreedyDecodeGate::None;
};

// The decode plan a GreedyArguments::plan_offset locates.
inline int* shared_plan(const int* counts, int plan_offset) {
  return reinterpret_cast<int*>(
      reinterpret_cast<std::uintptr_t>(counts) + std::intptr_t(plan_offset));
}

// The w2 launch's tile counter, in the shared plan after the active count:
// the w13 launch zeroes it with the plan, so w2 needs no counter fill.
constexpr int shared_plan_counter(int groups) { return 4 * groups + 1; }

// Rows one Tiny row tile holds (greedy::kFastDecodeMaxRows).
constexpr int kSharedPlanMaxRows = 128;

// Whether a layer's w13 and w2 launches share the compacted decode plan
// (greedy::PlanRecord per active expert, then the active count). Both see
// the same counts, so the plan is the same; it is only defined when every
// expert fits one Tiny row tile, which the host knows from a decode-sized row
// total or from the token count (a token routes to an expert at most once).
// A w13 launch sharing the plan never splits, so it always writes the plan.
constexpr bool
shares_decode_plan(int64_t total_rows, int groups, int64_t num_tokens) {
  return total_rows > 0 && total_rows < int64_t(groups) * kSharedPlanMaxRows &&
         (total_rows <= kSharedPlanMaxRows ||
          (num_tokens > 0 && num_tokens <= kSharedPlanMaxRows));
}

// Rows an expert may hold on the MXFP4 decode launchers.
constexpr int kMxfp4DecodeMaxRows = 32;
// Limits from a paired MXFP4 decode sweep on CRI.
constexpr int kMxfp4DecodeMaxExperts = 128;
constexpr int kMxfp4DecodeW13MinKTiles = 32;
constexpr int kMxfp4DecodeW13MaxN = 1024;
constexpr int kMxfp4DecodeW13MaxRows = 16;
constexpr int kMxfp4DecodeW2MaxKTiles = 4;
constexpr int64_t kMxfp4DecodeW2MinTiles = 64;

// Whether an MXFP4 launch runs on kernel/xe_moe_decode_mxfp4.hpp.
inline bool mxfp4_decode_takes(
    GreedyDtype dtype,
    int n,
    int k,
    int groups,
    int64_t total_rows,
    int num_tokens,
    bool bias,
    bool plan_ready) {
  // The launchers need prepacked B (MOE_PREPACKED_B_LOAD_MXFP4).
  if (!MOE_PREPACKED_B_LOAD_MXFP4 || !is_mxfp4(dtype) || bias ||
      total_rows <= 0)
    return false;
  const int64_t max_rows =
      num_tokens > 0 ? std::min<int64_t>(total_rows, num_tokens) : total_rows;
  if (max_rows > kMxfp4DecodeMaxRows) return false;
  // w13: two K halves of 128-wide tiles. w2: 512-wide tiles.
  if (dtype == GreedyDtype::MXFP4)
    return !plan_ready && max_rows <= kMxfp4DecodeW13MaxRows &&
           groups <= kMxfp4DecodeMaxExperts && k % 256 == 0 &&
           k / 128 >= kMxfp4DecodeW13MinKTiles && n % 128 == 0 &&
           n <= kMxfp4DecodeW13MaxN;
  return k % 128 == 0 && k / 128 <= kMxfp4DecodeW2MaxKTiles && n % 512 == 0 &&
         std::min<int64_t>(groups, total_rows) * (n / 512) >=
             kMxfp4DecodeW2MinTiles;
}

// Limits of the MXFP8 decode launchers (kernel/xe_moe_decode_mxfp8.hpp).
constexpr int kMxfp8DecodeMaxRows = 128;
constexpr int kMxfp8DecodeMidMaxRows = 16;
constexpr int kMxfp8DecodeMaxExperts = 128;
// Short K (w2): 128 rows to K = 256, then 16 rows and rows x K <= 16 x 768.
constexpr int kMxfp8DecodeShortMaxK = 256;
constexpr int kMxfp8DecodeShortMidMaxK = 768;
constexpr int64_t kMxfp8DecodeShortMaxRowsK = 16 * 768;
// One row an expert (w13) at 1024 <= K <= 2048.
constexpr int kMxfp8DecodeLongMinK = 1024;
constexpr int kMxfp8DecodeLongMaxK = 2048;

enum class Mxfp8DecodeLaunch { None, ShortK, OneRow };

// Which MXFP8 decode launcher a launch runs on, None for the general kernels.
inline Mxfp8DecodeLaunch mxfp8_decode_launch(
    GreedyDtype dtype,
    int n,
    int k,
    int groups,
    int64_t total_rows,
    int num_tokens,
    bool bias) {
  if (!MOE_PREPACKED_B_LOAD_FP8 || dtype != GreedyDtype::MXFP8 || bias ||
      total_rows <= 0 || groups > kMxfp8DecodeMaxExperts || k % 64)
    return Mxfp8DecodeLaunch::None;
  const int64_t max_rows =
      num_tokens > 0 ? std::min<int64_t>(total_rows, num_tokens) : total_rows;
  if (max_rows > kMxfp8DecodeMaxRows) return Mxfp8DecodeLaunch::None;
  if (n % 256 == 0 &&
      (k <= kMxfp8DecodeShortMaxK ||
       (k <= kMxfp8DecodeShortMidMaxK && max_rows <= kMxfp8DecodeMidMaxRows &&
        total_rows * k <= kMxfp8DecodeShortMaxRowsK)))
    return Mxfp8DecodeLaunch::ShortK;
  if (max_rows == 1 && k >= kMxfp8DecodeLongMinK && k <= kMxfp8DecodeLongMaxK &&
      n % 64 == 0)
    return Mxfp8DecodeLaunch::OneRow;
  return Mxfp8DecodeLaunch::None;
}

// Whether an MXFP8 launch runs on kernel/xe_moe_decode_mxfp8.hpp.
inline bool mxfp8_decode_takes(
    GreedyDtype dtype,
    int n,
    int k,
    int groups,
    int64_t total_rows,
    int num_tokens,
    bool bias) {
  return mxfp8_decode_launch(
             dtype, n, k, groups, total_rows, num_tokens, bias) !=
         Mxfp8DecodeLaunch::None;
}

// num_tokens: as in greedy_wants_dynamic(). Host-side only.
template <GreedyDtype Dtype>
void launch_greedy(sycl::queue& stream, GreedyArguments args, int num_tokens);

// Whether GreedyScheduler::Default resolves to the dynamic handout. Needs the
// dtype's tile geometry, so it is instantiated alongside launch_greedy(); the
// caller runs it first so a static launch never allocates the tile counter.
// num_tokens is the routed token count before the topk expansion, 0 when the
// caller does not know it.
template <GreedyDtype Dtype>
bool greedy_wants_dynamic(
    sycl::queue& stream,
    int n,
    int k,
    int groups,
    int64_t total_rows,
    int num_tokens);

// -----------------------------------------------------------------------------
// Fused gate/up (gemm1 + activation) launch API.
// -----------------------------------------------------------------------------
//
// The fused kernel runs grouped gemm1 (the w13 / gate+up projection) and folds
// the gate/up activation into the epilogue, writing the activated inter-wide
// output directly. `b` points at the 2*inter-wide weight; the kernel reads the
// gate half as [0, inter) N and the up half as [inter, 2*inter) N. `n` is the
// inter width (half the weight width), `d` is [total_rows, inter].
//
// Geometry: the tile N is halved relative to the plain grouped GEMM so that one
// subgroup owning gate+up (two inter-tile accumulators) keeps the same register
// pressure as the plain kernel's single accumulator (see the fused policies).
enum class MoEActivationKind {
  Silu = 0,
  Gelu = 1,
  GeluTanh = 2,
  SwigluOai = 3,
  Relu2NoMul = 4,
  SwigluStep = 5,
};

// Compile-time activation tag used by the fused mainloop. Defined fully in
// mainloop/xe_moe_activation.hpp; forward-declared here so the per-(dtype,act,
// clamp) instantiation TUs and the lightweight switch TU can name
// launch_gate_up_act_clamp without pulling the CuTe kernel definition into
// every translation unit.
enum class MoEActivationType;

// Rows an expert above which a launch takes the MXFP4-output general kernel's
// wide-tile variant (launch_gate_up_general's QuantLarge): on CRI it measured
// within 1% of the other kernel at 40-64 rows an expert and faster above,
// slower by up to 1.6% at 16-32.
inline constexpr int kGateUpQuantLargeRows = 48;

struct GateUpArguments {
  const void* a;
  const void* sa;
  const void* b;  // 2*inter-wide weight (gate then up along N)
  const void* sb;
  const float* bias;  // fp32 [total_rows, 2*inter], gate then up along N
  void* d;            // [total_rows, inter]
  const int* counts;
  int n, k, groups;  // n == inter (one half)
  int64_t total_rows;
  int32_t* tile_counter;
  bool dynamic_scheduler;
  // MXFP4 output on the general kernel: the launch averages more rows an
  // expert than kGateUpQuantLargeRows, see launch_gate_up_act_clamp.
  bool quant_large;
  int b_k;
  MoEActivationKind activation;
  bool has_clamp;
  float clamp_limit;
  // Fused MXFP4 output quantization (MXFP4 half-width prefill kernel only).
  // When set, d is packed e2m1 [total_rows, inter/2] and d_scale the e8m0
  // per-expert MN-major, M-padded-to-4 scale surface gemm2 reads
  // (scale(row, k) at scale_offset*(inter/32) + k*padded_rows + local_row).
  void* d_scale = nullptr;
};

// One fully-specialized fused gate/up kernel: (dtype, activation, clamp).
// Defined in the kernel header (kernel/xe_moe_gate_up_greedy.hpp) but only
// *declared* here, so the switch TU (launch_gate_up) and each generated
// per-(dtype,act,clamp) instantiation TU can reference it without instantiating
// the CuTe kernel in every translation unit (that is what caused the build
// OOM). Which triples are actually instantiated is driven by the
// kernel_configs whitelist; the build defines GATE_UP_HAS_<ACT>_<CLAMP> on each
// dtype's switch TU for the ones it generated for that dtype, so the switch
// only references those.
template <GreedyDtype Dtype, MoEActivationType Act, bool HasClamp>
void launch_gate_up_act_clamp(sycl::queue& stream, GateUpArguments args);

template <GreedyDtype Dtype>
void launch_gate_up(sycl::queue& stream, GateUpArguments args);

template <GreedyDtype Dtype>
bool gate_up_wants_dynamic(
    sycl::queue& stream,
    int n,
    int k,
    int groups,
    int64_t total_rows,
    int num_tokens);

}  // namespace gpu::cutlass_kernel::grouped_gemm
