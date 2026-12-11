// SPDX-License-Identifier: Apache-2.0
// Host and device helpers for the 128-bit mid-expert classification mask.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>

#include "../runner/greedy_dispatch.hpp"
#include "xe_moe_mid_tables.hpp"

namespace gpu::cutlass_kernel::grouped_gemm::greedy {

// Test whether an expert with `rows` rows runs on the Mid tile buckets.
constexpr bool mid_mask_has(MidMask const& mid_mask, int32_t rows) {
  const uint32_t bit = static_cast<uint32_t>(rows - kMidMaskFirstM) /
                       uint32_t{kMidMaskRowsPerBit};
  const uint32_t lo = (bit & 32u) ? mid_mask.w1 : mid_mask.w0;
  const uint32_t hi = (bit & 32u) ? mid_mask.w3 : mid_mask.w2;
  const uint32_t word = (bit & 64u) ? hi : lo;
  return ((word >> (bit & 31u)) & static_cast<uint32_t>(bit < 128u)) != 0u;
}

inline void mid_formula_terms(
    float (&term)[kMidFormulaTerms], int mid_n, float const (&v)[3]) {
  const float e = v[0] - 5.0f, n = v[1] - 11.5f, k = v[2] - 11.5f;
  term[0] = 1.0f;
  term[1] = e;
  term[2] = n;
  term[3] = k;
  term[4] = e * e;
  term[5] = e * n;
  term[6] = e * k;
  term[7] = n * n;
  term[8] = n * k;
  term[9] = k * k;
  term[10] = mid_n == 384 ? 1.0f : 0.0f;
}

inline float mid_formula_score(
    float const (&coefficients)[kMidFormulaTerms],
    float const (&term)[kMidFormulaTerms]) {
  float score = 0.0f;
  for (int t = 0; t < kMidFormulaTerms; ++t)
    score += coefficients[t] * term[t];
  return score;
}

inline void
set_mid_formula_class(uint64_t (&half)[2], MidFormulaClass const& bits) {
  for (int bit = bits.first_bit; bit <= bits.last_bit; ++bit)
    half[bit / 64] |= uint64_t{1} << (bit % 64);
}

inline bool mid_mask_from_formula(
    MidMask& mask,
    int msu,
    MidScaleTag scale_kind,
    int a_bits,
    int b_bits,
    int n,
    int k,
    int groups,
    int mid_n) {
  for (MidFormula const& f : kMidFormulas) {
    if (f.msu != msu || f.scale_kind != scale_kind || f.a_bits != a_bits ||
        f.b_bits != b_bits) {
      continue;
    }
    float v[3] = {
        std::log2(float(groups)), std::log2(float(n)), std::log2(float(k))};
    for (int i = 0; i < 3; ++i)
      v[i] = std::clamp(v[i], f.log2_min[i], f.log2_max[i]);
    float term[kMidFormulaTerms];
    mid_formula_terms(term, mid_n, v);
    uint64_t half[2] = {0, 0};
    for (size_t c = 0; c < std::size(kMidFormulaClasses); ++c) {
      if (mid_formula_score(f.coefficients[c], term) > 0.0f) {
        set_mid_formula_class(half, kMidFormulaClasses[c]);
      }
    }
    mask = MidMask{half[0], half[1]};
    return true;
  }
  return false;
}

inline MidMask apply_mid_cell(
    MidMask mask, uint64_t const (&mid)[2], uint64_t const (&normal)[2]) {
  return MidMask{
      (mask.low_half() | mid[0]) & ~normal[0],
      (mask.high_half() | mid[1]) & ~normal[1]};
}

template <size_t NCount, size_t KCount, size_t ECount, class CellAt>
inline MidMask mid_mask_from_corners(
    MidMask mask,
    int const (&ns)[NCount],
    int const (&ks)[KCount],
    int const (&es)[ECount],
    int n,
    int k,
    int groups,
    CellAt cell_at) {
  auto bracket = [](auto const& values, int v, int& lo, int& hi) {
    const int count = int(std::size(values));
    if (v < values[0] || v > values[count - 1]) return false;
    for (lo = 0; lo + 1 < count && values[lo + 1] <= v; ++lo) {
    }
    hi = values[lo] == v ? lo : lo + 1;
    return true;
  };
  int n_lo, n_hi, k_lo, k_hi, e_lo, e_hi;
  if (!bracket(ns, n, n_lo, n_hi) || !bracket(ks, k, k_lo, k_hi) ||
      !bracket(es, groups, e_lo, e_hi)) {
    return mask;
  }
  uint64_t mid[2] = {~0ull, ~0ull}, normal[2] = {~0ull, ~0ull};
  bool swept = false;
  for (int ni = n_lo; ni <= n_hi; ++ni)
    for (int ki = k_lo; ki <= k_hi; ++ki)
      for (int ei = e_lo; ei <= e_hi; ++ei) {
        MidSweepCell const* cell = cell_at(ni, ki, ei);
        if (cell == nullptr) continue;
        for (int half = 0; half < 2; ++half) {
          mid[half] &= cell->mid[half];
          normal[half] &= cell->normal[half];
        }
        swept = true;
      }
  if (!swept) return mask;
  return apply_mid_cell(mask, mid, normal);
}

template <size_t NCount, size_t KCount, size_t ECount, size_t TableCount>
inline MidMask mid_mask_with_sweep(
    MidMask mask,
    MidSweepGrid<NCount, KCount, ECount> const (&tables)[TableCount],
    int const (&ns)[NCount],
    int const (&ks)[KCount],
    int const (&es)[ECount],
    int msu,
    int a_bits,
    int b_bits,
    int n,
    int k,
    int groups) {
  for (MidSweepGrid<NCount, KCount, ECount> const& table : tables) {
    if (table.msu != msu || table.a_bits != a_bits || table.b_bits != b_bits)
      continue;
    return mid_mask_from_corners(
        mask,
        ns,
        ks,
        es,
        n,
        k,
        groups,
        [&](int ni, int ki, int ei) -> MidSweepCell const* {
          MidSweepCell const& cell = table.cells[ni][ki][ei];
          const bool missing = cell.mid[0] == ~0ull && cell.normal[0] == ~0ull;
          return missing ? nullptr : &cell;
        });
  }
  return mask;
}

// Host-only 3-net MLP ensemble mid-mask predictor (implemented in
// grouped_gemm_xe3.cpp for 20-MSU devices).
bool mid_mask_from_mlp(
    MidMask& mask,
    GreedyDtype dtype,
    MidScaleTag scale_kind,
    int a_bits,
    int b_bits,
    int normal_n,
    int mid_n,
    int msu,
    int cores,
    int n,
    int k,
    int groups);

// Compute the 128-bit MidMask for a uniform-expert launch.
inline MidMask compute_uniform_mid_mask(
    GreedyDtype dtype,
    int n,
    int k,
    int groups,
    bool has_mid,
    int mid_n,
    int msu,
    int normal_n = 512,
    int cores = 0) {
  if (!has_mid || groups <= 0 || n <= 0 || k <= 0) return MidMask{};
  MidScaleTag sk = MidScaleTag::Plain;
  int a_bits = 16, b_bits = 16;
  switch (dtype) {
    case GreedyDtype::BF16:
    case GreedyDtype::FP16:
      sk = MidScaleTag::Plain;
      a_bits = 16;
      b_bits = 16;
      break;
    case GreedyDtype::FP8Tensor:
      sk = MidScaleTag::Tensor;
      a_bits = 8;
      b_bits = 8;
      break;
    case GreedyDtype::FP8Block:
      sk = MidScaleTag::BlockFp8;
      a_bits = 8;
      b_bits = 8;
      break;
    case GreedyDtype::MXFP8:
      sk = MidScaleTag::Block;
      a_bits = 8;
      b_bits = 8;
      break;
    case GreedyDtype::W4A8:
      sk = MidScaleTag::Block;
      a_bits = 8;
      b_bits = 4;
      break;
    case GreedyDtype::MXFP4:
    case GreedyDtype::MXFP4W2:
      sk = MidScaleTag::Block;
      a_bits = 4;
      b_bits = 4;
      break;
  }
  const int msu_key = msu == 16 ? 16 : 20;
  if (msu_key == 20 && cores > 0) {
    MidMask mlp_mask{};
    if (mid_mask_from_mlp(
            mlp_mask,
            dtype,
            sk,
            a_bits,
            b_bits,
            normal_n,
            mid_n,
            msu_key,
            cores,
            n,
            k,
            groups)) {
      return mlp_mask;
    }
  }
  MidMask mask{};
  if (!mid_mask_from_formula(
          mask, msu_key, sk, a_bits, b_bits, n, k, groups, mid_n)) {
    for (MidMaskDefault const& d : kMidMaskDefaults) {
      if (d.scale_kind == sk && d.elem_bits == a_bits &&
          d.weight_bits == b_bits && k >= d.min_k) {
        mask = d.mask;
      }
    }
  }
  MidMaskOverride const* first = msu_key == 16
                                     ? std::begin(kMidMaskOverridesMsu16)
                                     : std::begin(kMidMaskOverridesMsu20);
  MidMaskOverride const* last = msu_key == 16
                                    ? std::end(kMidMaskOverridesMsu16)
                                    : std::end(kMidMaskOverridesMsu20);
  for (MidMaskOverride const* it = first; it != last; ++it) {
    if (it->scale_kind == sk && it->elem_bits == a_bits && it->N == n &&
        it->K == k) {
      mask = it->mask;
      break;
    }
  }
  if (sk != MidScaleTag::Block) return mask;
  mask = mid_mask_with_sweep(
      mask,
      kMidSweepTables,
      kMidSweepN,
      kMidSweepK,
      kMidSweepE,
      msu_key,
      a_bits,
      b_bits,
      n,
      k,
      groups);
  return mask;
}

}  // namespace gpu::cutlass_kernel::grouped_gemm::greedy
