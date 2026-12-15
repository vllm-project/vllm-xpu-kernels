// SPDX-License-Identifier: Apache-2.0
// TU 10 = the Spec kernel again, built for long-context rows (runtime
// long_scores checks, long select). Kept in its own image so the short-context
// Spec binary is unchanged.
#if defined(Q4_TU) && Q4_TU == 10
  #undef Q4_TU
  #define Q4_TU 9
  #define Q4_SPEC_LONG_ON
  #define Spec SpecLong
  #define launch_qsa_spec launch_qsa_spec_long
#endif
#include <algorithm>
#include <type_traits>

#include "gdn.h"
#include "qsa.h"

#include <level_zero/ze_api.h>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

namespace vllm::xpu::qwen4_mono {
namespace {

template <bool SingleRow>
inline void route(
    Item item,
    const Step& p,
    const Bf16* m1_logits = nullptr,
    uint32_t epoch = 0) {
  auto& w = *p.work;
  const auto sg = item.get_sub_group();
  if (sg.get_group_linear_id() != 0) return;
  const int row = item.get_group_linear_id(), lane = sg.get_local_linear_id();
  if (row >= p.rows) return;
  const auto* logits = SingleRow ? m1_logits : w.route_logits[row];
  static_assert(Experts == 256);
  uint32_t keys[Experts / Subgroup];
#pragma unroll
  for (int i = 0; i < Experts / Subgroup; ++i) {
    const int expert = i * Subgroup + lane;
    const float x = float(logits[expert]);
    const float score = sycl::isfinite(x) ? (x == 0.f ? 0.f : x) : -1.e30f;
    const uint32_t bits = sycl::bit_cast<uint32_t>(score);
    const uint32_t order = bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
    keys[i] = (order & 0xffffff00u) | uint32_t(Experts - 1 - expert);
  }
  float selected[Choices];
  for (int k = 0; k < Choices; ++k) {
    uint32_t key = 0;
#pragma unroll
    for (int i = 0; i < Experts / Subgroup; ++i)
      key = sycl::max(key, keys[i]);
    key = sycl::reduce_over_group(sg, key, sycl::maximum<uint32_t>());
    const int expert = Experts - 1 - (key & 255u);
#pragma unroll
    for (int i = 0; i < Experts / Subgroup; ++i)
      if (keys[i] == key) keys[i] = 0;
    if (lane == 0) {
      const float logit = float(logits[expert]);
      selected[k] = sycl::isfinite(logit) ? logit : -1.e30f;
      if constexpr (SingleRow) {
        w.active_experts[k] = expert;
      } else {
        w.route[row][k] = expert;
      }
    }
  }
  if (lane == 0) {
    if constexpr (SingleRow)
      Arrival(p.control->moe_route_epoch)
          .store(epoch, sycl::memory_order::release);
    const float first = selected[0];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < Choices; ++k) {
      const float v = sycl::exp(selected[k] - first);
      w.route_weight[row][k] = v;
      sum += v;
    }
#pragma unroll
    for (int k = 0; k < Choices; ++k)
      w.route_weight[row][k] /= sum;
    if constexpr (!SingleRow)
      w.route_weight[row][Choices] =
          float(Bf16(sigmoid(float(w.shared_logits[row]))));
  }
}

inline void pack_experts(Item item, float* slm, const Step& p) {
  if (item.get_group_linear_id() != 0) return;
  auto& w = *p.work;
  auto group = item.get_group();
  const int e = item.get_local_linear_id();
  auto* routes = reinterpret_cast<int32_t*>(slm);
  for (int i = e; i < p.rows * Choices; i += Threads)
    routes[i] = w.route[i / Choices][i % Choices];
  item.barrier(sycl::access::fence_space::local_space);
  int count = 0;
  if (e <= Experts) {
    for (int r = 0; r < p.rows; ++r) {
      if (e == Experts) {
        w.assignment[e][count++] = r * (Choices + 1) + Choices;
      } else {
        for (int k = 0; k < Choices; ++k) {
          if (routes[r * Choices + k] == e) {
            w.assignment[e][count++] = r * (Choices + 1) + k;
            break;
          }
        }
      }
    }
    w.expert_count[e] = count;
  }
  const int active = count > 0;
  const int out =
      sycl::exclusive_scan_over_group(group, active, sycl::plus<int>());
  if (active) w.active_experts[out] = e;
  if (e == Threads - 1) w.active_expert_count = out;
}

template <int Repeat, int K, int SliceK, typename Input>
inline void expert_tile(
    sycl::sub_group sg,
    Matrix matrix,
    int first_k,
    int column,
    int count,
    Input input,
    DpasAccumulator<Repeat>& lower,
    DpasAccumulator<Repeat>& upper,
    const uint32_t* packed = nullptr) {
  const int lane = sg.get_local_linear_id();
  const Bf16* rows[(Repeat + 1) / 2];
#pragma unroll
  for (int j = 0; j < (Repeat + 1) / 2; ++j) {
    const int row = 2 * j + lane / 8;
    rows[j] = row < count ? input(row) : nullptr;
  }
  const auto input_tile = [&](int k) {
    if constexpr (Repeat == 1) {
      if (packed) return UInt4{packed[k / 2 + lane % 8], 0, 0, 0};
    }
    UInt4 a{};
#pragma unroll
    for (int j = 0; j < (Repeat + 1) / 2; ++j) {
      if (rows[j]) {
        const auto* x = rows[j] + k + 2 * (lane % 8);
        a[j] = *reinterpret_cast<const uint32_t*>(x);
      }
    }
    return a;
  };
#pragma unroll 2
  for (int k = first_k; k < first_k + SliceK; k += 32) {
    const auto block = kn_tile_pair(matrix, K, column, k);
    const auto a0 = input_tile(k);
    const auto a1 = input_tile(k + 16);
    mma<Repeat>(lower, a0, expand_fp8<0>(block));
    mma<Repeat>(lower, a1, expand_fp8<4>(block));
    mma<Repeat>(upper, a0, expand_fp8<8>(block));
    mma<Repeat>(upper, a1, expand_fp8<12>(block));
  }
}

template <int K, int SliceK, bool PairColumns, typename Operand>
inline void expert_fp16_dot(
    Matrix weight,
    int first,
    int column,
    Operand input,
    DpasAccumulator<1>& lo,
    DpasAccumulator<1>& hi) {
  for (int k = first; k < first + SliceK; k += 32) {
    const auto a0 = input(k), a1 = input(k + 16);
    if constexpr (PairColumns) {
      const auto block = kn_tile_pair(weight, K, column, k);
      mma_fp16(lo, a0, expand_fp8_permuted_half<0>(block));
      mma_fp16(lo, a1, expand_fp8_permuted_half<4>(block));
      mma_fp16(hi, a0, expand_fp8_permuted_half<8>(block));
      mma_fp16(hi, a1, expand_fp8_permuted_half<12>(block));
    } else {
      const auto block = kn_tile<true>(weight, K, column, k);
      mma_fp16(lo, a0, expand_fp8_permuted_half<0>(block));
      mma_fp16(lo, a1, expand_fp8_permuted_half<4>(block));
    }
  }
}

constexpr int GateUpPanel = 2 * Subgroup;
constexpr int GateUpColumns = 2 * GateUpPanel;
constexpr int GateUpTiles = ExpertWidth / GateUpColumns;

// A work-group owns matching gate/up channels. Its K slices feed SiLU in
// SLM, preserving the BF16 rounding of both projections.
template <int Repeat, bool Half = false, typename Assignment>
inline void gate_up_tile(
    Item item,
    float* slm,
    const Step& p,
    Matrix matrix,
    Assignment assignment,
    int count,
    int column,
    const uint32_t* packed = nullptr,
    float restore_input = 1.f) {
  constexpr int Panels = GateUpColumns / GateUpPanel;
  constexpr int Slices = Subgroups / (2 * Panels);
  constexpr int SliceK = Hidden / Slices;
  const auto sg = item.get_sub_group();
  const int sub = sg.get_group_linear_id();
  const int lane = sg.get_local_linear_id();
  const int slice = sub % Slices;
  const int panel = sub / Slices % Panels;
  const int n =
      column + panel * GateUpPanel + (sub / (Slices * Panels)) * ExpertWidth;
  const int lid = item.get_local_linear_id();
  DpasAccumulator<Repeat> lower{}, upper{};
  if constexpr (Half) {
    static_assert(Repeat == 1);
    const auto input = [&](int k) {
      return UInt4{packed[k / 2 + lane % 8], 0, 0, 0};
    };
    expert_fp16_dot<Hidden, SliceK, true>(
        matrix, slice * SliceK, n, input, lower, upper);
  } else {
    expert_tile<Repeat, Hidden, SliceK>(
        sg,
        matrix,
        slice * SliceK,
        n,
        count,
        [&](int r) { return p.work->mixed[assignment(r) / (Choices + 1)]; },
        lower,
        upper,
        packed);
  }
#pragma unroll
  for (int r = 0; r < Repeat; ++r) {
    slm[(sub * Repeat + r) * GateUpPanel + lane] = lower[r];
    slm[(sub * Repeat + r) * GateUpPanel + Subgroup + lane] = upper[r];
  }
  item.barrier(sycl::access::fence_space::local_space);
  if (lid < count * GateUpColumns) {
    const int r = lid / GateUpColumns, c = lid % GateUpColumns;
    const int group = (c / GateUpPanel) * Slices;
    const int lane_col = c % GateUpPanel;
    float g = 0.f, u = 0.f;
#pragma unroll
    for (int s = 0; s < Slices; ++s) {
      g += slm[((group + s) * Repeat + r) * GateUpPanel + lane_col];
      u +=
          slm[((group + s + Slices * Panels) * Repeat + r) * GateUpPanel +
              lane_col];
    }
    const float scale = *matrix.scale;
    const float gate = float(Bf16(fp8_dot_result(g * restore_input, scale)));
    const float up = float(Bf16(fp8_dot_result(u * restore_input, scale)));
    p.work->intermediate[assignment(r)][column + c] =
        Bf16(gate * sigmoid(gate) * up);
  }
  item.barrier(sycl::access::fence_space::local_space);
}

template <typename Assignment>
inline void gate_up_rows(
    Item item,
    float* slm,
    const Step& p,
    Matrix matrix,
    Assignment assignment,
    int count,
    int column) {
  for (int start = 0; start < count; start += 8) {
    const int n = sycl::min(count - start, 8);
    const auto rows = [&](int row) { return assignment(start + row); };
    if (n == 1)
      gate_up_tile<1>(item, slm, p, matrix, rows, n, column);
    else if (n == 2)
      gate_up_tile<2>(item, slm, p, matrix, rows, n, column);
    else if (n <= 4)
      gate_up_tile<4>(item, slm, p, matrix, rows, n, column);
    else
      gate_up_tile<8>(item, slm, p, matrix, rows, n, column);
  }
}

inline void gate_up_experts(Item item, float* slm, const Step& p) {
  const auto& w = *p.work;
  const int experts = w.active_expert_count - int(p.rows == 1);
  for (int task = item.get_group_linear_id(); task < experts * GateUpTiles;
       task += Groups) {
    const int e = w.active_experts[task / GateUpTiles];
    Matrix matrix = p.weights.shared_gate_up;
    if (e != Experts) {
      matrix = p.weights.gate_up;
      matrix.data = static_cast<const uint8_t*>(matrix.data) +
                    e * 2 * ExpertWidth * Hidden;
      matrix.scale += e;
    }
    const int col = (task % GateUpTiles) * GateUpColumns;
    gate_up_rows(
        item,
        slm,
        p,
        matrix,
        [&](int row) { return w.assignment[e][row]; },
        w.expert_count[e],
        col);
  }
}

constexpr int TailColumns = Hidden / Groups;

template <int Repeat, typename Assignment>
inline void down_tile(
    sycl::sub_group sg,
    Bf16* slm,
    const Workspace& w,
    Matrix matrix,
    Assignment assignment,
    int count,
    int column,
    int local_column) {
  DpasAccumulator<Repeat> lower{}, upper{};
  expert_tile<Repeat, ExpertWidth, ExpertWidth>(
      sg,
      matrix,
      0,
      column,
      count,
      [&](int r) { return w.intermediate[assignment(r)]; },
      lower,
      upper);
  const int lane = sg.get_local_linear_id();
  const float scale = *matrix.scale;
  for (int r = 0; r < count; ++r) {
    auto* out = slm + assignment(r) * TailColumns + local_column + lane;
    out[0] = Bf16(fp8_dot_result(lower[r], scale));
    out[Subgroup] = Bf16(fp8_dot_result(upper[r], scale));
  }
}

inline void pack_down_fp16(
    sycl::sub_group sg,
    const Bf16* input,
    uint32_t* packed,
    float* restore_scale) {
  const int lane = sg.get_local_linear_id();
  float maximum = 0;
#pragma unroll
  for (int k = lane; k < ExpertWidth; k += Subgroup)
    maximum = sycl::fmax(maximum, sycl::fabs(float(input[k])));
  const float scale = fp16_input_scale(
      sycl::reduce_over_group(sg, maximum, sycl::maximum<float>()));
#pragma unroll
  for (int i = lane; i < ExpertWidth / 4; i += Subgroup) {
    const auto* x = input + 4 * i;
    packed[2 * i] = scaled_half_pair(float(x[0]), float(x[2]), scale);
    packed[2 * i + 1] = scaled_half_pair(float(x[1]), float(x[3]), scale);
  }
  if (lane == 0) *restore_scale = 1.f / scale;
}

inline void down_tile_fp16(
    sycl::sub_group sg,
    Bf16* slm,
    Matrix matrix,
    int slot,
    int column,
    int local_column,
    const uint32_t* packed,
    float restore_input) {
  const int lane = sg.get_local_linear_id();
  const auto input = [&](int k) {
    return UInt4{packed[k / 2 + lane % 8], 0, 0, 0};
  };
  DpasAccumulator<1> lo{}, hi{};
  expert_fp16_dot<ExpertWidth, ExpertWidth, true>(
      matrix, 0, column, input, lo, hi);
  auto* out = slm + slot * TailColumns + local_column + lane;
  const float scale = *matrix.scale;
  out[0] = Bf16(fp8_dot_result(lo[0] * restore_input, scale));
  out[Subgroup] = Bf16(fp8_dot_result(hi[0] * restore_input, scale));
}

// Keep every expert contribution for this work-group's 64 columns in SLM.
// The same work-items sum the route slots and send their TP2 result.
inline void down_experts(Item item, Bf16* slm, const Step& p) {
  const auto& w = *p.work;
  const auto sg = item.get_sub_group();
  constexpr int Width = 2 * Subgroup;
  constexpr int Tiles = TailColumns / Width;
  static_assert(
      Rows * (Choices + 1) * TailColumns * sizeof(Bf16) <=
      SlmFloats * sizeof(float));
  for (int task = sg.get_group_linear_id();
       task < w.active_expert_count * Tiles;
       task += Subgroups) {
    const int e = w.active_experts[task / Tiles];
    auto matrix = e == Experts ? p.weights.shared_down : p.weights.down;
    if (e != Experts) {
      matrix.data =
          static_cast<const uint8_t*>(matrix.data) + e * Hidden * ExpertWidth;
      matrix.scale += e;
    }
    const int local_column = task % Tiles * Width;
    const int column = item.get_group_linear_id() * TailColumns + local_column;
    const auto* assignments = w.assignment[e];
    const int count = w.expert_count[e];
    for (int start = 0; start < count; start += 8) {
      const int n = sycl::min(count - start, 8);
      const auto rows = [&](int row) { return assignments[start + row]; };
      if (n == 1)
        down_tile<1>(sg, slm, w, matrix, rows, n, column, local_column);
      else if (n == 2)
        down_tile<2>(sg, slm, w, matrix, rows, n, column, local_column);
      else if (n <= 4)
        down_tile<4>(sg, slm, w, matrix, rows, n, column, local_column);
      else
        down_tile<8>(sg, slm, w, matrix, rows, n, column, local_column);
    }
  }
  item.barrier(sycl::access::fence_space::local_space);
}

template <bool Half = false>
inline void gate_up_experts_m1(
    Item item,
    float* slm,
    const Step& p,
    const uint32_t* packed = nullptr,
    float restore_input = 1.f) {
  static_assert(Choices * GateUpTiles == Groups);
  const int gid = item.get_group_linear_id();
  const int slot = gid / GateUpTiles;
  const int expert = p.work->active_experts[slot];
  Matrix matrix = p.weights.gate_up;
  matrix.data = static_cast<const uint8_t*>(matrix.data) +
                expert * 2 * ExpertWidth * Hidden;
  matrix.scale += expert;
  gate_up_tile<1, Half>(
      item,
      slm,
      p,
      matrix,
      [slot](int) { return slot; },
      1,
      gid % GateUpTiles * GateUpColumns,
      packed,
      restore_input);
}

inline void down_experts_m1(Item item, Bf16* slm, const Step& p) {
  constexpr int Width = 2 * Subgroup;
  constexpr int Tiles = TailColumns / Width;
  static_assert((Choices + 1) * Tiles <= Subgroups);
  const auto sg = item.get_sub_group();
  const int task = sg.get_group_linear_id();
  const int slot = task / Tiles;
  constexpr int Slots = Choices + 1;
  constexpr int OutputBytes = Slots * TailColumns * sizeof(Bf16);
  constexpr int PackedWords = Slots * ExpertWidth / 2;
  static_assert(OutputBytes % alignof(uint32_t) == 0);
  static_assert(
      OutputBytes + (PackedWords + Slots) * 4 <= SlmFloats * sizeof(float));
  auto* packed = reinterpret_cast<uint32_t*>(slm + Slots * TailColumns);
  auto* scale = reinterpret_cast<float*>(packed + PackedWords);
  if (task < Slots)
    pack_down_fp16(
        sg,
        p.work->intermediate[task],
        packed + task * (ExpertWidth / 2),
        scale + task);
  item.barrier(sycl::access::fence_space::local_space);
  if (slot <= Choices) {
    Matrix matrix = p.weights.shared_down;
    if (slot < Choices) {
      const int expert = p.work->active_experts[slot];
      matrix = p.weights.down;
      matrix.data = static_cast<const uint8_t*>(matrix.data) +
                    expert * Hidden * ExpertWidth;
      matrix.scale += expert;
    }
    const int local = task % Tiles * Width;
    const int column = item.get_group_linear_id() * TailColumns + local;
    down_tile_fp16(
        sg,
        slm,
        matrix,
        slot,
        column,
        local,
        packed + slot * (ExpertWidth / 2),
        scale[slot]);
  }
  item.barrier(sycl::access::fence_space::local_space);
}

inline void
finish_route_m1(Item item, float* slm, const Step& p, uint32_t epoch) {
  auto& w = *p.work;
  const int lid = item.get_local_linear_id();
  auto* logits = reinterpret_cast<Bf16*>(slm);
  if (lid < Experts) {
    float logit = 0.f;
#pragma unroll 8
    for (int g = 0; g < Groups; ++g)
      logit += w.router_partial[g][lid];
    logits[lid] = Bf16(logit);
  }
  item.barrier(sycl::access::fence_space::local_space);
  route<true>(item, p, logits, epoch);
  // Other subgroups can begin their partials while subgroup zero selects.
  const auto* gate = static_cast<const Bf16*>(p.weights.shared_gate.data);
  float sum = 0.f;
#pragma unroll
  for (int k = lid; k < Hidden; k += Threads)
    sum += float(w.mixed[0][k]) * float(gate[k]);
  sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
  if (lid == 0) {
    const Bf16 rounded(sum);
    w.shared_logits[0] = rounded;
    w.route_weight[0][Choices] = float(Bf16(sigmoid(float(rounded))));
  }
  if (lid < Experts) w.route_logits[0][lid] = logits[lid];
}

template <int Columns>
inline void shared_gate_up_m1(
    Item item,
    float* slm,
    const Step& p,
    int first,
    const uint32_t* packed,
    float restore_input) {
  constexpr int RoutedPanels = GateUpColumns / GateUpPanel;
  constexpr int Slices = Subgroups / (2 * RoutedPanels);
  constexpr int SliceK = Hidden / Slices;
  static_assert(Columns == Subgroup || Columns == 2 * Subgroup);
  static_assert(2 * Slices <= Subgroups);
  const auto sg = item.get_sub_group();
  const int sub = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
  auto& w = *p.work;
  const Matrix weight = p.weights.shared_gate_up;
  if (sub < 2 * Slices) {
    const int start = sub % Slices * SliceK;
    const int column = first + sub / Slices * ExpertWidth;
    DpasAccumulator<1> lo{}, hi{};
    const auto input = [&](int k) {
      return UInt4{packed[k / 2 + lane % 8], 0, 0, 0};
    };
    expert_fp16_dot<Hidden, SliceK, Columns != Subgroup>(
        weight, start, column, input, lo, hi);
    slm[sub * Columns + lane] = lo[0];
    if constexpr (Columns > Subgroup)
      slm[sub * Columns + Subgroup + lane] = hi[0];
  }
  item.barrier(sycl::access::fence_space::local_space);
  const int lid = item.get_local_linear_id();
  if (lid < Columns) {
    float gate = 0.f, up = 0.f;
#pragma unroll
    for (int slice = 0; slice < Slices; ++slice) {
      gate += slm[slice * Columns + lid];
      up += slm[(Slices + slice) * Columns + lid];
    }
    const float scale = *weight.scale;
    const float rounded_gate =
        float(Bf16(fp8_dot_result(gate * restore_input, scale)));
    const float rounded_up =
        float(Bf16(fp8_dot_result(up * restore_input, scale)));
    w.intermediate[Choices][first + lid] =
        Bf16(rounded_gate * sigmoid(rounded_gate) * rounded_up);
  }
}

inline bool wait_moe_route_m1(const Step& p, Item item, uint32_t epoch) {
  auto group = item.get_group();
  bool ready = false;
  if (group.leader()) {
    WaitClock clock{sx::clock<sx::clock_scope::sub_group>()};
    uint32_t polls = 0;
    while (true) {
      if (poll_uncached(&p.control->moe_route_epoch) == epoch) {
        sycl::atomic_fence(
            sycl::memory_order::acquire, sycl::memory_scope::device);
        ready = true;
        break;
      }
      if ((++polls & 255u) == 0 &&
          (failed(p) ||
           clock.expired(sx::clock<sx::clock_scope::sub_group>()))) {
        record_failure(p, 120);
        break;
      }
    }
  }
  item.barrier(sycl::access::fence_space::global_and_local);
  return sycl::group_broadcast(group, ready);
}

inline bool moe_m1(Grid& grid, float* slm, const uint32_t* tags) {
  const auto& p = grid.step;
  const auto item = grid.item;
  const int gid = item.get_group_linear_id();
  constexpr int Columns = 16;
  constexpr int FirstSharedUpGroup = Groups - ExpertWidth / Columns;
  const uint32_t epoch = tags[1];
  if (gid == 0) finish_route_m1(item, slm, p, epoch);
  auto* packed = reinterpret_cast<uint32_t*>(slm + SlmReductionFloats);
  const auto* input = reinterpret_cast<const uint32_t*>(p.work->mixed[0]);
  const float restore_input =
      pack_fp16_row_m1(item, reinterpret_cast<const Bf16*>(input), packed);
  if (gid >= FirstSharedUpGroup)
    shared_gate_up_m1<Columns>(
        item,
        slm,
        p,
        (gid - FirstSharedUpGroup) * Columns,
        packed,
        restore_input);
  if (!wait_moe_route_m1(p, item, epoch)) return false;
  gate_up_experts_m1<true>(item, slm, p, packed, restore_input);
  return grid.sync();
}

template <bool SingleRow>
inline bool moe(Grid& grid, float* slm, const uint32_t* tags) {
  if constexpr (SingleRow) return moe_m1(grid, slm, tags);
  const auto& p = grid.step;
  auto item = grid.item;
  auto& w = *p.work;
  dense<Hidden, Experts, 32, false>(
      item,
      slm,
      p.weights.router,
      &w.mixed[0][0],
      &w.route_logits[0][0],
      p.rows);
  // Router tiles use 16 groups. Use the others for one shared-gate
  // reduction per row, with four contiguous chunks of K across the group.
  constexpr int RouterGroups = Experts / Subgroup;
  const int gid = item.get_group_linear_id();
  if (gid >= RouterGroups) {
    const auto* gate = static_cast<const Bf16*>(p.weights.shared_gate.data);
    const int lid = item.get_local_linear_id();
    for (int row = gid - RouterGroups; row < p.rows;
         row += Groups - RouterGroups) {
      float sum = 0.f;
#pragma unroll
      for (int k = lid; k < Hidden; k += Threads)
        sum += float(w.mixed[row][k]) * float(gate[k]);
      sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
      if (lid == 0) w.shared_logits[row] = Bf16(sum);
    }
  }
  // Every row uses the shared expert. Its input is ready with the
  // router input, so spare groups can finish gate/up before routing.
  constexpr int FirstSharedUpGroup = Groups - GateUpTiles;
  static_assert(RouterGroups < FirstSharedUpGroup);
  if (p.rows == 1 && gid >= FirstSharedUpGroup)
    gate_up_tile<1>(
        item,
        slm,
        p,
        p.weights.shared_gate_up,
        [](int) { return Choices; },
        1,
        (gid - FirstSharedUpGroup) * GateUpColumns);
  if (!grid.sync()) return false;
  route<SingleRow>(item, p);
  if (!grid.sync()) return false;
  if constexpr (SingleRow) {
    gate_up_experts_m1(item, slm, p);
  } else {
    pack_experts(item, slm, p);
    if (!grid.sync()) return false;
    gate_up_experts(item, slm, p);
  }
  if (!grid.sync()) return false;
  return true;
}

inline Bf16
combine_experts(const Workspace& w, const Bf16* slm, int row, int col) {
  const auto* values = slm + row * (Choices + 1) * TailColumns;
  float sum = 0;
#pragma unroll
  for (int k = 0; k < Choices; ++k)
    sum += float(values[k * TailColumns + col]) * w.route_weight[row][k];
  const float shared =
      float(values[Choices * TailColumns + col]) * w.route_weight[row][Choices];
  return Bf16(float(Bf16(sum)) + float(Bf16(shared)));
}

template <bool QsaLayer, bool SingleRow, int Part = 0>
class Decode;

template <bool SingleRow>
class DecodeLongQsa;

// Part 0 = whole layer; 4 = K3 of the M=1 QSA fast path (sparse tiles .. layer
// end), launched after the Spec kernel on the same queue.
template <bool QsaLayer, bool SingleRow, bool LongContext = false, int Part = 0>
void submit(sycl::queue& queue, Step step) {
  using Kernel = std::conditional_t<
      LongContext,
      DecodeLongQsa<SingleRow>,
      Decode<QsaLayer, SingleRow, Part>>;
  queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<float> local(SlmFloats, h);
    sycl::local_accessor<uint32_t> mailbox_tags(Rows, h);
    sycl::local_accessor<float> extra_slm(ExtraSlmFloats, h);
    h.parallel_for<Kernel>(
        sycl::nd_range<1>(Groups * Threads, Threads),
        sx::properties{ix::grf_size<256>},
        [=](Item item) [[sycl::reqd_sub_group_size(Subgroup)]] {
          auto p = step;
          if constexpr (SingleRow) {
            p.rows = 1;
            if constexpr (!QsaLayer) p.gdn.width = 1;
          }
          if (load_uncached(reinterpret_cast<uint32_t*>(p.health))) return;
          Grid grid{item, p};
          auto* slm = local.get_multi_ptr<sycl::access::decorated::no>().get();
          auto& w = *p.work;
          auto* tags =
              mailbox_tags.get_multi_ptr<sycl::access::decorated::no>().get();
          grid.tags = tags;
          grid.extra =
              extra_slm.get_multi_ptr<sycl::access::decorated::no>().get();
          const int lid = item.get_local_linear_id();
          // Every group snapshots the current row tags before the first grid
          // hand-off. The final collective can then retire without a grid join.
          if (lid < p.rows) {
            tags[lid] =
                (load_uncached(p.control->launches + lid) + 1) & 0xffffu;
            // Only M1 updates the route epoch. All groups read the previous
            // value before the first HC hand-off, including after a wrap.
            if constexpr (SingleRow)
              tags[1] = load_uncached(&p.control->moe_route_epoch) + 1;
          }
          HcM1NormInputs local_hc;
          if constexpr (SingleRow) preload_hc_m1(item, p, local_hc);
          UInt8 front_prefix[OutPrefetch];
          UInt8 out_prefix[OutPrefetch];
          if constexpr (Part == 4) {
            // Rebuild the values hc0 carries into hc1 in registers
            // (bit-identical).
            if constexpr (SingleRow) {
              const int gid = item.get_group_linear_id();
              if (gid < Branches) {
#pragma unroll
                for (int i = 0; i < Hidden / Threads; ++i)
                  local_hc.combined[i] = preload_bf16(
                      &w.combined[0][gid * Hidden + lid + i * Threads]);
                local_hc.injection_factor[1] =
                    2.f * sigmoid(
                              float(preload_bf16(&w.lowrank[0][Rank + gid])) /
                              Branches);
              }
            }
            if (!qsa_co_tiles(grid, slm, out_prefix)) return;
          } else {
            if (!hc<SingleRow>(
                    grid,
                    slm,
                    0,
                    p.input,
                    p.previous,
                    p.injection,
                    p.injection_stride,
                    &w.combined[0][0],
                    [&] {
                      if constexpr (SingleRow && !QsaLayer)
                        preload_dense_m1<GdnProjection, 2>(
                            item, p.weights.projection, front_prefix);
                    },
                    tags,
                    &local_hc))
              return;
            if constexpr (QsaLayer) {
              if (!qsa<SingleRow, LongContext>(
                      grid, slm, front_prefix, out_prefix))
                return;
            } else {
              if (!gdn<SingleRow>(grid, slm, front_prefix, out_prefix)) return;
            }
          }
          if constexpr (SingleRow) {
            if constexpr (QsaLayer) {
              project_out_m1(item, slm, p, out_prefix);
            } else {
              project_out_m1(item, slm, p, out_prefix, [&](uint32_t* packed) {
                pack_gdn_out_m1(item, p, packed);
              });
            }
          } else {
            dense<Hidden, Hidden, 8, true>(
                item,
                slm,
                p.weights.out,
                &w.mixer[0][0],
                &w.reduced[0][0],
                p.rows);
          }
          // The projection and the collective own the same columns.
          item.barrier(sycl::access::fence_space::global_and_local);
          all_reduce<true>(
              item,
              p,
              tags,
              [&](int row, int col) { return w.reduced[row][col]; },
              &w.mixer[0][0],
              0);
          if (!grid.sync()) return;
          if (!hc<SingleRow>(
                  grid,
                  slm,
                  1,
                  &w.combined[0][0],
                  &w.mixer[0][0],
                  &w.lowrank[0][Rank],
                  MergeWidth,
                  p.hidden,
                  [] {},
                  tags,
                  &local_hc))
            return;
          if (!moe<SingleRow>(grid, slm, tags)) return;
          auto* expert_values = reinterpret_cast<Bf16*>(slm);
          if constexpr (SingleRow)
            down_experts_m1(item, expert_values, p);
          else
            down_experts(item, expert_values, p);
          all_reduce(
              item,
              p,
              tags,
              [&](int row, int col) {
                return combine_experts(
                    w, expert_values, row, col % TailColumns);
              },
              p.output,
              1);
          if constexpr (Part == 4) {
            // K3 ends the fast-path call; Spec read co_launches before it ran
            // (same queue).
            if (item.get_group_linear_id() == 0 &&
                item.get_local_linear_id() == 0) {
              p.control->co_launches++;
              // Same condition as select_keys_distributed taking the
              // distributed branch.
              if (p.qsa.long_scores &&
                  visible<false>(p.qsa, 0) / Compress > BlocksSelected)
                p.control->co_dist_launches++;
            }
          }
          grid.finish();
        });
  });
}

#if Q4_TU == 9
class Spec;

// WG-specialized front: groups 0..31 run P (hc0 + projection + prepare),
// groups 32..63 run I (indexer + top-k). One launch, roles split at entry.
inline void submit_spec(sycl::queue& queue, Step step) {
  queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<float> local(SlmFloats, h);
    sycl::local_accessor<uint32_t> mailbox_tags(Rows, h);
    h.parallel_for<Spec>(
        sycl::nd_range<1>(2 * Groups * Threads, Threads),
        sx::properties{ix::grf_size<128>},
        [=](Item item) [[sycl::reqd_sub_group_size(Subgroup)]] {
          auto p = step;
          p.rows = 1;
          if (load_uncached(reinterpret_cast<uint32_t*>(p.health))) return;
          auto* slm = local.get_multi_ptr<sycl::access::decorated::no>().get();
          const int lid = item.get_local_linear_id();
          if (item.get_group_linear_id() >= Groups) {
            // ---- I role ----
            const uint32_t epoch =
                (load_uncached(&p.control->co_launches) + 1) * Groups;
            uint32_t* proj_done = &p.control->co_proj_done;
            uint32_t* main_done = &p.control->co_main_done;
            uint32_t* hist_base = &p.control->score_hist[0][0];
  #ifdef Q4_SPEC_LONG_ON
            uint32_t* dist_scratch = &p.control->dist_scratch[0];
  #else
            uint32_t* dist_scratch = nullptr;
  #endif
            const uint32_t dist_tag =
                (load_uncached(&p.control->co_dist_launches) & 0x7fffu) + 1u;
            p.control = reinterpret_cast<Control*>(
                reinterpret_cast<char*>(p.control) +
                offsetof(Control, co_arrivals) - offsetof(Control, arrivals));
            Grid grid{item, p};
            const CoPrep prep = qsa_co_prepare_load(
                item, p, int(item.get_group_linear_id()) - Groups);
            if (!qsa_co_index(
                    grid,
                    slm,
                    epoch,
                    proj_done,
                    int(item.get_group_linear_id()) - Groups,
                    hist_base,
                    dist_scratch,
                    dist_tag))
              return;
            qsa_co_prepare(
                item,
                p,
                epoch,
                main_done,
                int(item.get_group_linear_id()) - Groups,
                prep);
            return;
          }
          // ---- P role ----
          Grid grid{item, p};
          auto& w = *p.work;
          auto* tags =
              mailbox_tags.get_multi_ptr<sycl::access::decorated::no>().get();
          grid.tags = tags;
          if (lid < 1)
            tags[0] = (load_uncached(p.control->launches) + 1) & 0xffffu;
          if (lid == 0)
            tags[1] = load_uncached(&p.control->moe_route_epoch) + 1;
          HcM1NormInputs local_hc;
          preload_hc_m1(item, p, local_hc);
          UInt8 front_prefix[OutPrefetch];
          if (!hc<true>(
                  grid,
                  slm,
                  0,
                  p.input,
                  p.previous,
                  p.injection,
                  p.injection_stride,
                  &w.combined[0][0],
                  [] {},
                  tags,
                  &local_hc))
            return;
          qsa_co_front(grid, slm, front_prefix);
        });
  });
}
#endif

template <typename Kernel>
std::vector<int64_t> resources(sycl::queue& queue) {
  const auto id = sycl::get_kernel_id<Kernel>();
  const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(
      queue.get_context(), {queue.get_device()}, {id});
  const auto kernel = bundle.get_kernel(id);
  auto native = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(kernel);
  uint32_t resident = 0;
  ze_kernel_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
  if (zeKernelSetGroupSize(native, Threads, 1, 1) != ZE_RESULT_SUCCESS ||
      zeKernelSuggestMaxCooperativeGroupCount(native, &resident) !=
          ZE_RESULT_SUCCESS ||
      zeKernelGetProperties(native, &props) != ZE_RESULT_SUCCESS)
    return {};
  return {
      resident, props.localMemSize, props.privateMemSize, props.spillMemSize};
}

}  // namespace

// Each decode_tuN.cpp builds one kernel variant into its own device image;
// TU 99 holds the host dispatcher.
void launch_qsa_m1(sycl::queue&, const Step&);
void launch_gdn_m1(sycl::queue&, const Step&);
void launch_qsa_mn(sycl::queue&, const Step&);
void launch_gdn_mn(sycl::queue&, const Step&);
void launch_long(sycl::queue&, const Step&);
std::vector<int64_t> res_qsa_m1(sycl::queue&);
std::vector<int64_t> res_gdn_m1(sycl::queue&);
std::vector<int64_t> res_qsa_mn(sycl::queue&);
std::vector<int64_t> res_gdn_mn(sycl::queue&);
std::vector<int64_t> res_long_m1(sycl::queue&);
std::vector<int64_t> res_long_mn(sycl::queue&);
#if Q4_TU == 1
void launch_qsa_m1(sycl::queue& q, const Step& s) { submit<true, true>(q, s); }
std::vector<int64_t> res_qsa_m1(sycl::queue& q) {
  return resources<Decode<true, true>>(q);
}
#elif Q4_TU == 9
void launch_qsa_spec(sycl::queue& q, const Step& s) { submit_spec(q, s); }
#elif Q4_TU == 6
void launch_qsa_co_back(sycl::queue& q, const Step& s) {
  submit<true, true, false, 4>(q, s);
}
#elif Q4_TU == 2
void launch_gdn_m1(sycl::queue& q, const Step& s) { submit<false, true>(q, s); }
std::vector<int64_t> res_gdn_m1(sycl::queue& q) {
  return resources<Decode<false, true>>(q);
}
#elif Q4_TU == 3
void launch_qsa_mn(sycl::queue& q, const Step& s) { submit<true, false>(q, s); }
std::vector<int64_t> res_qsa_mn(sycl::queue& q) {
  return resources<Decode<true, false>>(q);
}
#elif Q4_TU == 4
void launch_gdn_mn(sycl::queue& q, const Step& s) {
  submit<false, false>(q, s);
}
std::vector<int64_t> res_gdn_mn(sycl::queue& q) {
  return resources<Decode<false, false>>(q);
}
#elif Q4_TU == 5
void launch_long(sycl::queue& q, const Step& s) {
  if (s.rows == 1)
    submit<true, true, true>(q, s);
  else
    submit<true, false, true>(q, s);
}
std::vector<int64_t> res_long_m1(sycl::queue& q) {
  return resources<DecodeLongQsa<true>>(q);
}
std::vector<int64_t> res_long_mn(sycl::queue& q) {
  return resources<DecodeLongQsa<false>>(q);
}
#elif Q4_TU == 99
void launch(sycl::queue& queue, const Step& step, bool qsa_layer) {
  if (qsa_layer && step.qsa.long_scores)
    launch_long(queue, step);
  else if (step.rows == 1) {
    if (qsa_layer)
      launch_qsa_m1(queue, step);
    else
      launch_gdn_m1(queue, step);
  } else if (qsa_layer)
    launch_qsa_mn(queue, step);
  else
    launch_gdn_mn(queue, step);
}

std::vector<int64_t>
kernel_resources(sycl::queue& queue, bool qsa_layer, bool long_context) {
  std::vector<int64_t> whole, single;
  if (long_context) {
    whole = res_long_mn(queue);
    single = res_long_m1(queue);
  } else if (qsa_layer) {
    whole = res_qsa_mn(queue);
    single = res_qsa_m1(queue);
  } else {
    whole = res_gdn_mn(queue);
    single = res_gdn_m1(queue);
  }
  if (whole.size() != 4 || single.size() != 4) return {};
  whole[0] = std::min(whole[0], single[0]);
  for (int i = 1; i < 4; ++i)
    whole[i] = std::max(whole[i], single[i]);
  return whole;
}
#endif
}  // namespace vllm::xpu::qwen4_mono
