// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "qsa_config.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

namespace vllm::xpu::qwen4_mono {

using Bf16 = sycl::ext::oneapi::bfloat16;

constexpr int Hidden = 2048;
constexpr int Branches = 4;
constexpr int Streams = Branches * Hidden;
constexpr int Rank = 256;
constexpr int MergeWidth = 272;
constexpr int Experts = 256;
constexpr int Choices = 8;
constexpr int ExpertWidth = 256;
constexpr int Rows = 32;
constexpr int ShortContext = 33792;
constexpr int MaxContext = 1048576;
constexpr int Groups = 32;
constexpr int HcColumns = Streams / Groups;
constexpr int Threads = 512;
constexpr int Subgroup = 16;
constexpr int Subgroups = Threads / Subgroup;
constexpr int SlmReductionFloats = Subgroups * Subgroup * 8;
constexpr int SlmFloats = SlmReductionFloats + Hidden * 4;
constexpr int ExtraSlmFloats = 4096;
constexpr int HeadDim = 256;
constexpr int Heads = 8;
constexpr int IndexDim = 128;
constexpr int IndexHeads = 4;
constexpr int Compress = 4;
constexpr int BlocksSelected = 512;
constexpr int SelectionWidth = BlocksSelected * Compress + Compress;
constexpr int SparseTileWidth = 32;
constexpr int SparseTiles =
    (SelectionWidth + SparseTileWidth - 1) / SparseTileWidth;
constexpr int IndexColumns = ShortContext / Compress;
constexpr int MainQkv = (2 * Heads + 2) * HeadDim;
constexpr int QkvIndex = MainQkv + (IndexHeads + 1) * IndexDim;
constexpr int StateDim = 128;
constexpr int ValueHeads = 16;
constexpr int KeyHeads = 8;
constexpr int ConvChannels = (ValueHeads + 2 * KeyHeads) * StateDim;
constexpr int GdnProjection = ConvChannels + ValueHeads * StateDim;

struct Matrix {
  const void* data;
  const float* scale;
  int k_stride;
};

// Projections use physical [K, N] layout, including routed and HC weights.
struct HcWeights {
  const Bf16* norm;
  Matrix down;
  Matrix up;
};

struct Weights {
  HcWeights hc[2];
  Matrix out, router, shared_gate;
  Matrix gate_up, down, shared_gate_up, shared_down;
  const Bf16* projection_norm[4];
  Matrix projection, ba;
  const Bf16* conv_weight;
  const float* a_log;
  const Bf16* dt_bias;
  const void* rope;
  int rope_length;
  bool rope_fp32;
};

struct Table {
  const int32_t* ids;
  int stride;
  int columns;
  int requests;
};

struct PagedCache {
  Bf16* data;
  int64_t page_stride;
  int64_t token_stride;
  int page_size;
  int pages;
};

struct Gdn {
  Bf16* conv;
  void* state;
  bool state_bf16;
  bool sigmoid_gate;
  int64_t conv_stride;
  int64_t state_stride;
  int conv_time_stride;
  int conv_channel_stride;
  int conv_width;
  int conv_pages;
  int state_pages;
  Table slots;
  const int32_t* accepted;
  int width;
};

struct Qsa {
  PagedCache kv, raw, compressed;
  Table kv_pages, raw_pages, compressed_pages;
  const int64_t *kv_slots, *raw_slots, *compressed_slots, *logical;
  const int32_t* requests;
  const int64_t* positions;
  int64_t position_stride;
  int64_t axis_stride;
  int32_t* selection;
  int selection_stride;
  int active_rows;
  bool raw_has_rope;
  bool skip_topk;
  float* long_scores;
  int score_stride;
};

struct Workspace {
  Bf16 combined[Rows][Streams];
  Bf16 normalized[Rows][Streams];
  Bf16 lowrank[Rows][MergeWidth];
  Bf16 mixed[Rows][Hidden];
  Bf16 projection[Rows][GdnProjection];
  Bf16 ba[Rows][2 * ValueHeads];
  Bf16 conv_projected[Rows][ConvChannels];
  Bf16 mixer[Rows][Hidden];
  Bf16 reduced[Rows][Hidden];
  Bf16 route_logits[Rows][Experts];
  float router_partial[Groups][Experts];
  Bf16 shared_logits[Rows];
  int32_t route[Rows][Choices];
  float route_weight[Rows][Choices + 1];
  int32_t active_expert_count;
  int32_t active_experts[Experts + 1];
  int32_t expert_count[Experts + 1];
  int32_t assignment[Experts + 1][Rows];
  Bf16 intermediate[Rows * (Choices + 1)][ExpertWidth];
  Bf16 query[Rows][Heads * HeadDim];
  Bf16 index_query[Rows][IndexHeads * IndexDim];
  float scores[Rows][IndexColumns];
  float partial[Rows][Heads][SparseTiles][HeadDim + 2];
  float gdn_beta[ValueHeads];
  float gdn_decay[ValueHeads];
  float gdn_output_gate[Hidden];
};

struct Control {
  uint32_t generation;
  uint32_t launches[Rows];
  alignas(64) uint32_t arrivals;
  uint32_t moe_route_epoch;
  uint32_t hc_norm_arrived[2];
  // one-row QSA: histogram of score bits [31:20], built by the Spec I score
  // phase and read by its top-k. Double-buffered by call parity; each call
  // clears the other buffer.
  alignas(64) uint32_t score_hist[2][4096];
  // Spec (P and I roles) -> K3: P publishes projection completion, I has its
  // own grid counter
  alignas(64) uint32_t co_proj_done;
  alignas(64) uint32_t co_main_done;
  alignas(64) uint32_t co_arrivals;
  // Completed M=1 fast-path calls (Spec + K3). The fast-path counters above
  // advance only in those calls, so their targets cannot use launches[0], which
  // every row count advances.
  alignas(64) uint32_t co_launches;
  // Completed fast-path calls that ran the distributed long select. Its tags
  // must change between consecutive calls that publish them, so they come from
  // this count.
  uint32_t co_dist_launches;
  alignas(64) uint32_t
      dist_scratch[145408];  // Spec-long distributed select (tagged rows; zero
                             // once at allocation)
};

constexpr size_t MailboxBytes = 2 * Rows * (Hidden / 2) * sizeof(uint64_t);

struct Step {
  const Bf16 *input, *previous, *injection;
  int injection_stride;
  uint32_t layer_slot;
  Bf16 *hidden, *output, *next_injection;
  int rows;
  float epsilon;
  Weights weights;
  Workspace* work;
  Control* control;
  int32_t* health;
  uint64_t *own, *peer;
  Gdn gdn;
  Qsa qsa;
};

void launch(sycl::queue& queue, const Step& step, bool qsa);
void launch_qsa_co_back(sycl::queue&, const Step&);
void launch_qsa_spec(sycl::queue&, const Step&);
void launch_qsa_spec_long(sycl::queue&, const Step&);
std::vector<int64_t>
kernel_resources(sycl::queue& queue, bool qsa, bool long_context = false);

}  // namespace vllm::xpu::qwen4_mono
