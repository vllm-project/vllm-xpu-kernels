// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <type_traits>

#include "stages.h"

namespace vllm::xpu::qwen4_mono {

inline const int32_t* state_ids(const Gdn& cache, int request) {
  return request < cache.slots.requests
             ? cache.slots.ids + request * cache.slots.stride
             : nullptr;
}

inline int accepted_index(const Gdn& cache, int req) {
  return cache.accepted
             ? sycl::clamp(cache.accepted[req] - 1, 0, cache.width - 1)
             : 0;
}

template <bool ProjectionOwner>
inline void convolve(Item item, const Step& p) {
  const auto& cache = p.gdn;
  auto& w = *p.work;
  static_assert(GdnProjection % (Groups * Subgroup) == 0);
  constexpr int ProjectionColumns = GdnProjection / Groups;
  const int first =
      ProjectionOwner ? item.get_group_linear_id() * ProjectionColumns : 0;
  const int columns = ProjectionOwner
                          ? sycl::min(ProjectionColumns, ConvChannels - first)
                          : ConvChannels;
  if (columns <= 0) return;
  if constexpr (ProjectionOwner)
    item.barrier(sycl::access::fence_space::global_and_local);
  for (int i = ProjectionOwner ? item.get_local_linear_id()
                               : item.get_global_linear_id();
       i < p.rows / cache.width * columns;
       i += ProjectionOwner ? Threads : Groups * Threads) {
    const int req = i / columns, channel = first + i % columns;
    const int32_t* ids = state_ids(cache, req);
    const int conv_id = ids ? ids[0] : 0;
    if (conv_id <= 0 || conv_id >= cache.conv_pages) continue;
    const int accepted = accepted_index(cache, req);
    auto* conv = cache.conv + int64_t(conv_id) * cache.conv_stride +
                 channel * cache.conv_channel_stride;
    float window[3], weights[4];
#pragma unroll
    for (int j = 0; j < 3; ++j)
      window[j] = float(conv[(accepted + j) * cache.conv_time_stride]);
#pragma unroll
    for (int j = 0; j < 4; ++j)
      weights[j] = float(p.weights.conv_weight[channel * 4 + j]);
    if (cache.width > 1) {
      conv[0] = Bf16(window[1]);
      conv[cache.conv_time_stride] = Bf16(window[2]);
    }
    for (int t = 0; t < cache.width; ++t) {
      const int row = req * cache.width + t;
      const float next = float(w.projection[row][channel]);
      float sum = window[0] * weights[0];
      sum += window[1] * weights[1];
      sum += window[2] * weights[2];
      sum += next * weights[3];
      w.conv_projected[row][channel] = Bf16(sum * sigmoid(sum));
      conv[(t + 2) * cache.conv_time_stride] = Bf16(next);
      window[0] = window[1];
      window[1] = window[2];
      window[2] = next;
    }
    if (cache.width == 1) {
      conv[0] = Bf16(window[0]);
      conv[cache.conv_time_stride] = Bf16(window[1]);
    }
  }
}

// One work-group owns half a value head, as in Qwen3.6's TP2 GDN
// kernel. Verify starts at the accepted rollback slot and writes one new
// checkpoint for each proposed token.
template <typename State, bool SingleRow>
inline void recurrence(Item item, float* slm, const Step& p) {
  const auto& cache = p.gdn;
  auto& w = *p.work;
  constexpr int ValueHalf = StateDim / 2;
  constexpr int LocalChannels = 2 * StateDim + ValueHalf;
  constexpr int StatePerLane = StateDim / Subgroup;
  using StateBits =
      std::conditional_t<std::is_same_v<State, float>, float, uint16_t>;
  using StateVector = sycl::vec<StateBits, StatePerLane>;
  auto sg = item.get_sub_group();
  const int lid = item.get_local_linear_id();
  const int lane = sg.get_local_linear_id(), sub = sg.get_group_linear_id();
  const int owner = item.get_group_linear_id();
  const int head = owner / 2, key_head = head / 2;
  const int value_start = head * StateDim + owner % 2 * ValueHalf;
  auto* state = static_cast<State*>(cache.state);
  const int channel =
      lid < StateDim ? key_head * StateDim + lid
      : lid < 2 * StateDim
          ? (KeyHeads + key_head - 1) * StateDim + lid
          : 2 * KeyHeads * StateDim + value_start + lid - 2 * StateDim;

  for (int req = 0; req < p.rows / cache.width; ++req) {
    const int first = req * cache.width;
    const int32_t* ids = state_ids(cache, req);
    const int conv_id = ids ? ids[0] : 0;
    const int state_id = ids ? ids[accepted_index(cache, req)] : 0;
    if (conv_id <= 0 || state_id <= 0 || conv_id >= cache.conv_pages ||
        state_id >= cache.state_pages) {
      if (lid < ValueHalf)
        for (int t = 0; t < cache.width; ++t)
          w.mixer[first + t][value_start + lid] = Bf16(0);
      continue;
    }
    const auto* src =
        state + int64_t(state_id) * cache.state_stride + value_start * StateDim;
    float values[2][StatePerLane];
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      StateVector packed;
      __builtin_memcpy(
          &packed,
          src + (2 * sub + v) * StateDim + lane * StatePerLane,
          sizeof(packed));
#pragma unroll
      for (int i = 0; i < StatePerLane; ++i)
        values[v][i] = float(sycl::bit_cast<State>(StateBits(packed[i])));
    }

    for (int t = 0; t < cache.width; ++t) {
      const int row = first + t;
      if (lid < LocalChannels) slm[lid] = float(w.conv_projected[row][channel]);
      item.barrier(sycl::access::fence_space::local_space);
      if (sub < 2) {
        float sum = 0;
#pragma unroll
        for (int i = lane; i < StateDim; i += Subgroup) {
          const float x = slm[sub * StateDim + i];
          sum += x * x;
        }
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        if (lane == 0)
          slm[LocalChannels + sub] = sycl::rsqrt(sum + 1.e-6f) *
                                     (sub == 0 ? 0.0883883476483184f : 1.f);
      }
      item.barrier(sycl::access::fence_space::local_space);

      float beta, decay;
      if constexpr (SingleRow) {
        beta = w.gdn_beta[head];
        decay = w.gdn_decay[head];
      } else {
        beta = sigmoid(float(w.ba[row][head]));
        const float a = float(w.ba[row][ValueHeads + head]) +
                        float(p.weights.dt_bias[head]);
        const float softplus = a < 20.f ? sycl::log1p(sycl::exp(a)) : a;
        decay = sycl::exp(-sycl::exp(p.weights.a_log[head]) * softplus);
      }
      const int dst_id = ids[t];
      auto* dst = dst_id > 0 && dst_id < cache.state_pages
                      ? state + int64_t(dst_id) * cache.state_stride +
                            value_start * StateDim
                      : nullptr;
      float keys[StatePerLane], queries[StatePerLane];
#pragma unroll
      for (int i = 0; i < StatePerLane; ++i) {
        const int k = lane * StatePerLane + i;
        keys[i] = slm[StateDim + k] * slm[LocalChannels + 1];
        queries[i] = slm[k] * slm[LocalChannels];
      }
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        float kv = 0;
#pragma unroll
        for (int i = 0; i < StatePerLane; ++i) {
          values[v][i] *= decay;
          kv += values[v][i] * keys[i];
        }
        kv = sycl::reduce_over_group(sg, kv, sycl::plus<float>());
        const int column = 2 * sub + v;
        const float correction = (slm[2 * StateDim + column] - kv) * beta;
        float out = 0;
        StateVector packed;
#pragma unroll
        for (int i = 0; i < StatePerLane; ++i) {
          values[v][i] += keys[i] * correction;
          out += values[v][i] * queries[i];
          packed[i] = sycl::bit_cast<StateBits>(State(values[v][i]));
        }
        if (dst)
          __builtin_memcpy(
              dst + column * StateDim + lane * StatePerLane,
              &packed,
              sizeof(packed));
        out = sycl::reduce_over_group(sg, out, sycl::plus<float>());
        if (lane == 0) w.mixer[row][value_start + column] = Bf16(out);
      }
      item.barrier(sycl::access::fence_space::local_space);
    }
  }
}

inline void pack_gdn_out_m1(Item item, const Step& p, uint32_t* packed) {
  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id(), head = sg.get_group_linear_id();
  if (head >= ValueHeads) return;
  const auto& w = *p.work;
  const int offset = head * StateDim;
  float values[StateDim / Subgroup], squares = 0;
#pragma unroll
  for (int i = 0; i < StateDim / Subgroup; ++i) {
    const float x = float(w.mixer[0][offset + i * Subgroup + lane]);
    values[i] = x;
    squares += x * x;
  }
  const float inv = sycl::rsqrt(
      sycl::reduce_over_group(sg, squares, sycl::plus<float>()) / StateDim +
      p.epsilon);
#pragma unroll
  for (int i = 0; i < StateDim / Subgroup; ++i) {
    const int d = i * Subgroup + lane;
    const float gate = w.gdn_output_gate[offset + d];
    const Bf16 value(
        values[i] * inv * float(p.weights.projection_norm[0][d]) * gate);
    const auto bits = sycl::bit_cast<uint16_t>(value);
    const uint16_t next = sycl::select_from_group(sg, uint32_t(bits), lane ^ 1);
    if ((lane & 1) == 0) {
      packed[offset + i * Subgroup + lane / 2] = uint32_t(bits) | uint32_t(next)
                                                                      << 16;
      packed[offset + i * Subgroup + lane / 2 + Subgroup / 2] = 0;
    }
  }
}

template <bool SingleRow>
inline bool
gdn(Grid& grid, float* slm, const UInt8* front_prefix, UInt8* out_prefix) {
  const auto& p = grid.step;
  const auto item = grid.item;
  auto& w = *p.work;
  if constexpr (SingleRow) {
    constexpr int Columns = GdnProjection / Groups;
    const int first = item.get_group_linear_id() * Columns;
    project_rows<1, Hidden, 2, true, true, true>(
        item,
        slm,
        p.weights.projection,
        first,
        Columns,
        1,
        [&](int row) { return w.mixed[row]; },
        [&](int row, int col, float value) {
          const auto rounded = Bf16(value);
          w.projection[row][col] = rounded;
          if (col >= ConvChannels) {
            const float z = float(rounded);
            w.gdn_output_gate[col - ConvChannels] =
                sigmoid(z) * (p.gdn.sigmoid_gate ? 1.f : z);
          }
        },
        front_prefix);
  } else {
    dense<Hidden, GdnProjection, 2, true>(
        item,
        slm,
        p.weights.projection,
        &w.mixed[0][0],
        &w.projection[0][0],
        p.rows);
  }
  // The ordinary convolution uses only columns produced by this group.
  // Put the two BA tiles on groups that have no convolution columns.
  if (p.gdn.width == 1) convolve<true>(item, p);
  constexpr int FirstBaGroup = Groups - 2 * ValueHeads / Subgroup;
  const int gid = item.get_group_linear_id();
  if (gid >= FirstBaGroup)
    projection<Hidden, 32, true>(
        item,
        slm,
        p.weights.ba,
        (gid - FirstBaGroup) * Subgroup,
        Subgroup,
        p.rows,
        [&](int row) { return w.mixed[row]; },
        [&](int row, int col, float value) {
          const auto rounded = Bf16(value);
          w.ba[row][col] = rounded;
          if constexpr (SingleRow) {
            if (col < ValueHeads) {
              w.gdn_beta[col] = sigmoid(float(rounded));
            } else {
              const int head = col - ValueHeads;
              const float a = float(rounded) + float(p.weights.dt_bias[head]);
              const float softplus = a < 20.f ? sycl::log1p(sycl::exp(a)) : a;
              w.gdn_decay[head] =
                  sycl::exp(-sycl::exp(p.weights.a_log[head]) * softplus);
            }
          }
        });
  if constexpr (SingleRow) {
    // The next stage owns one half-head. Its old state is independent of
    // projection, so prefetch it after publishing the front stage.
    if (!grid.sync([&] {
          const auto& cache = p.gdn;
          const auto* ids = state_ids(cache, 0);
          const int slot = ids ? ids[0] : 0;
          if (slot <= 0 || slot >= cache.conv_pages ||
              slot >= cache.state_pages)
            return;
          constexpr int Line = 64;
          constexpr int Elements = StateDim * StateDim / 2;
          const int size = cache.state_bf16 ? sizeof(Bf16) : sizeof(float);
          const int lid = item.get_local_linear_id();
          const int offset = lid * Line;
          if (offset < Elements * size) {
            const auto* state =
                static_cast<const uint8_t*>(cache.state) +
                (int64_t(slot) * cache.state_stride + gid * Elements) * size;
            const auto global = sycl::address_space_cast<
                sycl::access::address_space::global_space,
                sycl::access::decorated::yes>(state + offset);
            sx::prefetch(global, Line, sx::properties{sx::prefetch_hint_L2});
          }
        }))
      return false;
  } else if (!grid.sync()) {
    return false;
  }
  if (p.gdn.width != 1) {
    convolve<false>(item, p);
    if (!grid.sync()) return false;
  }
  if (p.gdn.state_bf16)
    recurrence<Bf16, SingleRow>(item, slm, p);
  else
    recurrence<float, SingleRow>(item, slm, p);
  if constexpr (SingleRow)
    return grid.sync([&] {
      preload_dense_m1<Hidden, OutSplit>(item, p.weights.out, out_prefix);
    });
  if (!grid.sync()) return false;

  const auto sg = item.get_sub_group();
  const int lane = sg.get_local_linear_id(), sub = sg.get_group_linear_id();
  for (int task = sub * Groups + item.get_group_linear_id();
       task < p.rows * ValueHeads;
       task += Groups * Subgroups) {
    const int row = task / ValueHeads, offset = (task % ValueHeads) * StateDim;
    float values[StateDim / Subgroup];
    float squares = 0;
#pragma unroll
    for (int i = 0; i < StateDim / Subgroup; ++i) {
      const float x = float(w.mixer[row][offset + i * Subgroup + lane]);
      values[i] = x;
      squares += x * x;
    }
    const float inv = sycl::rsqrt(
        sycl::reduce_over_group(sg, squares, sycl::plus<float>()) / StateDim +
        p.epsilon);
#pragma unroll
    for (int i = 0; i < StateDim / Subgroup; ++i) {
      const int d = i * Subgroup + lane;
      float gate;
      if constexpr (SingleRow) {
        gate = w.gdn_output_gate[offset + d];
      } else {
        const float z = float(w.projection[row][ConvChannels + offset + d]);
        gate = sigmoid(z) * (p.gdn.sigmoid_gate ? 1.f : z);
      }
      w.mixer[row][offset + d] =
          Bf16(values[i] * inv * float(p.weights.projection_norm[0][d]) * gate);
    }
  }
  return grid.sync();
}

}  // namespace vllm::xpu::qwen4_mono
