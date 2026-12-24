#include "pytorch_shim.h"

#include "core/registration.h"
#include "xpu/attn/attn_interface.h"
#include "xpu/attn/paged_kv_utils.h"
#include "xpu/attn/paged_decode_tuning.h"
#include "utils.h"
#include <torch/all.h>

#include <cstdlib>
#include <string>

namespace FLASH_NAMESPACE {

// Tuned XE3P decode (xpu/attn/paged_decode_tuning.h): head-size bucket 128 or
// 256 (0 if untuned), Q/KV precision, the byte distance between consecutive
// tokens of one KV head in the paged cache and whether the launcher runs the
// packed 32/64-row head_dim-128 tiles, plus the rows per work-group of the
// head_dim-256 tile it launches (0 elsewhere).
struct TunedDecodeConfig {
  int head_dim = 0;
  vllm::xpu::paged_decode_tuning::Precision precision{};
  int64_t kv_token_stride_bytes = 0;
  bool q32_q64_tile = false;
  int h256_tile_rows = 0;
};

inline int get_num_splits(
    const sycl::queue& queue,
    const int& batch_size,
    const int& num_heads_q,
    const int& num_heads_kv,
    const int& max_seqlen_k,
    const int& block_size,
    const TunedDecodeConfig& tuned = {}) {
  auto device = queue.get_device();
  int num_xe_cores =
      device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
      device
          .get_info<sycl::ext::intel::info::device::gpu_subslices_per_slice>();

  // The decode kernel iterates kv_tile-sized work units within each page,
  // not page-sized units. The dispatch (see paged_decode_utils.hpp::
  // dispatch_by_page_size) routes
  //   block_size > 0 && %% 64 == 0  -> kv_tile=_64 (SubgroupLayoutQK<_1,_4,_1>,
  //   SGPerWG=4)
  //   block_size == 32              -> kv_tile=_32 (SubgroupLayoutQK<_1,_2,_1>,
  //   SGPerWG=2)
  //   every other multiple of 16 (16, 48, 80, 96, 112, 160, ...)
  //                                 -> kv_tile=_16 (SubgroupLayoutQK<_1,_1,_1>,
  //   SGPerWG=1)
  int kv_tile;
  int sg_per_wg;
  int policy_split_cap;
  if (block_size > 0 && (block_size % 64) == 0) {
    kv_tile = 64;
    sg_per_wg = 4;
    policy_split_cap = 64;
  } else if (block_size == 32) {
    kv_tile = 32;
    sg_per_wg = 2;
    policy_split_cap = 32;
  } else {
    // 16, 48, 80, 96, 112, 160, ... (every other multiple of 16)
    kv_tile = 16;
    sg_per_wg = 1;
    policy_split_cap = 16;
  }

  int kv_tiles = (int64_t{max_seqlen_k} + kv_tile - 1) / kv_tile;

  namespace tuning = vllm::xpu::paged_decode_tuning;
  if (tuning::is_tuned(tuned.head_dim, kv_tile)) {
    // Full fp8 head_dim 256 with 17..32 packed Q rows per KV head (e.g. MTP
    // spec decode packing q_len 3..4 into the rows) runs two 16-row
    // work-groups per KV head (xe_3/paged_decode_xe3.cpp). Sweeps on CRI
    // (18K..100K, batch 1..4) peak at about 2 * num_xe_cores split
    // work-groups per q-tile row.
    //
    // That stream count alone drops to one split from batch 17 (two KV heads)
    // on. With ragged lengths (serving batches) one split leaves the longest
    // sequence on a single work-group chain while the short ones are long
    // done: Qwen3.6 MTP verify (16 Q / 2 KV heads, q_len 4) at batch 20..32
    // over 11K..236K tokens is 2.4-4x slower than with 16-32 splits on CRI.
    // get_num_splits only sees max_seqlen_k, so it also bounds the work of
    // the longest sequence: at most kMaxTilesPerSplit KV tiles per split.
    constexpr int kMaxTilesPerSplit = 256;  // 16K tokens at kv_tile 64
    const int group = num_heads_q / std::max(1, num_heads_kv);
    // Full fp8 head_dim 256 with 33..64 packed Q rows per KV head (e.g.
    // Qwen3.5/3.6, 16 Q / 2 KV heads, verifying 4..7 draft tokens) on the
    // 64-row tile: one 8-subgroup work-group per KV head and split. A split
    // sweep on CRI (batch 1..64, 4K..62K tokens, q_len 5/6/8, block 64 and
    // 2176) streams best at about 3 work-groups per Xe core, and 4 still fit
    // in one wave. The tuned model below stops splitting at 2 streams per Xe
    // core, which leaves half of the slots empty: batch 32 at 8K..62K tokens
    // ran 1.13-1.33x slower unsplit than with 2 splits.
    //
    // As in the 17..32-row branch below, max_seqlen_k also bounds the work
    // of the longest sequence, here at most kMaxTilesPerSplit64 KV tiles per
    // split: with ragged lengths the stream count alone leaves the longest
    // sequence on one work-group chain. Batch 24..64 with one or four
    // sequences of 62K..236K tokens among 4K..16K ones ran 1.9-8.4x slower
    // with the stream count than with the best split; at 64 tiles per split
    // the geomean is within 1% of the best (worst 4%), against 1.25x (worst
    // 1.72x) at 256. Uniform lengths pay a geomean 4% for it.
    constexpr int kMaxTilesPerSplit64 = 64;  // 4K tokens at kv_tile 64
    if (tuned.head_dim == 256 &&
        tuned.precision == tuning::Precision::kFullFp8 &&
        tuned.h256_tile_rows == 64 && kv_tiles >= tuning::kMinTilesForSplit) {
      const int streams = std::max(1, batch_size * num_heads_kv);
      const int fill = (3 * num_xe_cores + streams - 1) / streams;
      const int one_wave = 4 * num_xe_cores / streams;
      const int splits = std::max(
          std::min(fill, one_wave),
          (kv_tiles + kMaxTilesPerSplit64 - 1) / kMaxTilesPerSplit64);
      return std::clamp(splits, 1, std::min(32, std::max(1, kv_tiles / 4)));
    }
    if (tuned.head_dim == 256 &&
        tuned.precision == tuning::Precision::kFullFp8 && group > 16 &&
        group <= 32 && kv_tiles >= tuning::kMinTilesForSplit) {
      const int streams = std::max(1, batch_size * num_heads_kv);
      const int splits = std::max(
          2 * num_xe_cores / streams,
          (kv_tiles + kMaxTilesPerSplit - 1) / kMaxTilesPerSplit);
      return std::clamp(splits, 1, std::min(32, kv_tiles / 4));
    }
    // The kernel also caps work-groups per Xe core for these shapes.
    return tuning::num_splits(
        tuned.head_dim,
        tuned.precision,
        batch_size,
        num_heads_q,
        num_heads_kv,
        kv_tiles,
        num_xe_cores,
        tuned.kv_token_stride_bytes,
        tuned.q32_q64_tile);
  }

  // Below ~16 tiles total the kernel falls back to single-split anyway; any
  // splitting only adds ReduceSplitK overhead.
  if (kv_tiles < 16) return 1;

  // Effective number of WG slots on the GPU.  Each Xe core hosts up to
  // (4 / sg_per_wg) decode WGs concurrently (4 SGs per Xe core at sg_size=16
  // on Intel Xe2; smaller kv_tile policies use fewer SGs per WG and therefore
  // pack more WGs per core).
  int num_wg_slots = num_xe_cores * 4 / sg_per_wg;

  int wgs_per_split = batch_size * num_heads_kv;

  // Saturation guard: if the FMHA already saturates WG slots and the sequence
  // is not long enough for splitting to deliver bandwidth gains, splitting
  // only adds ReduceSplitK overhead.
  if (wgs_per_split >= num_wg_slots && kv_tiles < 64) return 1;

  // (1) Parallelism term: enough splits so total FMHA WGs reach 4x WG-slot
  //     oversubscription, hiding memory latency.
  int splits_par =
      std::max(1, (4 * num_wg_slots + wgs_per_split - 1) / wgs_per_split);

  // (2) Bandwidth term: long sequences benefit from finer K splits even when
  //     parallelism is already met (per-WG K reduction shortens, total memory
  //     traffic is invariant to splits).  ~12 tiles per split is the empirical
  //     knee.
  int splits_bw = std::max(1, kv_tiles / 12);

  int splits = std::max(splits_par, splits_bw);

  // (3) Reduction-cost cap: ReduceSplitK output volume scales with
  //     batch_size * num_heads_q * num_kv_splits.  Cap so that this does not
  //     dwarf the FMHA epilogue.  Empirically 128 * num_xe_cores partial
  //     "head-rows" total is a good ceiling.
  int red_work = std::max(1, batch_size * num_heads_q);
  int red_cap = std::max(2, 128 * num_xe_cores / red_work);
  splits = std::min(splits, red_cap);

  // (4) Each split must process at least ~4 KV tiles to amortize overhead.
  int max_splits_tiles = std::max(1, kv_tiles / 4);
  // (5) Hard cap of 32 (beyond this the ReduceSplitK kernel dominates).
  return std::max(
      1, std::min({splits, max_splits_tiles, 32, policy_split_cap}));
}

// Tuned decode configuration for these tensors: the XE3P paged decode kernels
// (csrc/xpu/attn/xe_3, selected on XE3P devices, see attn_interface.cpp) with
// 16-bit Q/KV, fp8 KV and a 16-bit query, or full
// fp8, and the policy head-size buckets (96, 128] and (192, 256]. Must match
// XeFMHAFwdSplitKVKernel::kTunedDecode / kPrecision (get_num_splits checks the
// KV tile). is_local/is_sink are the decode launch's mask flags, which decide
// whether the packed 32/64-row head_dim-128 tiles launch.
inline TunedDecodeConfig tuned_decode_config(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    int max_seqlen_k,
    bool is_local = false,
    bool is_sink = false,
    int spec_q_len = 1,
    int batch_size = -1) {
  using vllm::xpu::paged_decode_tuning::Precision;
  auto is_fp8 = [](at::ScalarType t) {
    return t == at::kFloat8_e4m3fn || t == at::kFloat8_e5m2;
  };
  auto bucket = [](int64_t d) {
    return (d > 96 && d <= 128) ? 128 : (d > 192 && d <= 256) ? 256 : 0;
  };
  const auto q_type = q.scalar_type();
  const auto k_type = k.scalar_type();
  const bool q16 = q_type == at::kBFloat16 || q_type == at::kHalf;
  if (!(q16 || is_fp8(q_type)) || k_type != v.scalar_type() ||
      !(k_type == q_type || (q16 && is_fp8(k_type))) ||
      bucket(q.size(-1)) != bucket(v.size(-1)) ||
      !vllm::xpu::is_xe3p_arch(q.device().index())) {
    return {};
  }
  // Paged K/V are [num_blocks, block_size, num_heads_kv, head_dim] views; dim
  // 1 steps from token to token (num_heads_kv * head_dim elements when
  // token-major, head_dim when every KV head's page is contiguous).
  return {
      bucket(q.size(-1)),
      is_fp8(q_type)   ? Precision::kFullFp8
      : is_fp8(k_type) ? Precision::kFp8KV
                       : Precision::k16Bit,
      std::max(k.stride(1) * k.element_size(), v.stride(1) * v.element_size()),
      paged_decode_uses_q32_q64_tile(
          q, k, max_seqlen_k, is_local, is_sink, spec_q_len, batch_size),
      bucket(q.size(-1)) == 256
          ? paged_decode_tile_rows(
                q, k, max_seqlen_k, is_local, is_sink, spec_q_len, batch_size)
          : 0};
}

int64_t get_paged_decode_num_splits(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    int64_t max_seqlen_k) {
  CHECK_DEVICE(q);
  CHECK_DEVICE(k);
  CHECK_DEVICE(v);
  TORCH_CHECK(
      q.device() == k.device() && q.device() == v.device(),
      "Q/K/V must be on the same device");
  TORCH_CHECK(
      q.dim() == 3 && k.dim() == 4 && v.dim() == 4,
      "Expected single-token Q [batch, heads, dim] and paged K/V caches");
  TORCH_CHECK(
      q.size(0) > 0 && q.size(0) <= std::numeric_limits<int>::max() &&
          q.size(1) > 0 && q.size(1) <= std::numeric_limits<int>::max() &&
          q.size(0) * q.size(1) <= std::numeric_limits<int>::max() &&
          k.size(1) <= std::numeric_limits<int>::max() && k.size(2) > 0 &&
          q.size(1) % k.size(2) == 0 && k.size(0) == v.size(0) &&
          k.size(1) == v.size(1) && k.size(2) == v.size(2) &&
          q.size(2) == k.size(3),
      "Invalid paged decode shape");
  TORCH_CHECK(
      max_seqlen_k > 0 && max_seqlen_k <= std::numeric_limits<int>::max(),
      "max_seqlen_k must be a positive int32");
  TORCH_CHECK(
      k.size(1) == 16 || k.size(1) == 32 ||
          (k.size(1) > 0 && k.size(1) % 64 == 0),
      "block_size must be 16, 32, or a positive multiple of 64");
  return get_num_splits(
      vllm::xpu::vllmGetQueue(q.device().index()),
      q.size(0),
      q.size(1),
      k.size(2),
      static_cast<int>(max_seqlen_k),
      k.size(1),
      tuned_decode_config(q, k, v, static_cast<int>(max_seqlen_k)));
}

// Device-side speculative-decode helpers (spec_decode_pack.cpp).
void spec_decode_pack(
    const at::Tensor& q,
    const at::Tensor& cu_seqlens_q,
    int64_t spec_q_len,
    int64_t num_heads_kv,
    at::Tensor& q_packed);
std::vector<at::Tensor> spec_decode_expand_meta(
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& seqused_k,
    const at::Tensor& block_table,
    int64_t total);

// Native unpacked speculative decode addresses Q in place, which beats
// gathering it into the packed per-sequence layout first (one extra kernel,
// then plain block loads) only where the kernel loads Q cheaply. Measured on
// CRI against main's packed path (head_dim 64/128/256, B = 1 and 16):
// - one KV head with packed rows: Q is already in the packed layout;
// - bf16 Q with an fp8 KV cache loads Q once, so straddled loads are cheap
//   unless a subgroup's 8 rows span more than two positions (GQA ratio < 6,
//   except 4, which splits the rows evenly; at head_dim 256 only 4 and
//   multiples of 8 keep up);
// - full fp8 also loads Q once but loses below 8 rows per position (and at
//   head_dim 256 off multiples of 8), and on the q32/q64 tiles once the grid
//   exceeds 4 work-groups per Xe core (16-row subgroups that straddle
//   positions) while each work-group streams <= 8 KV tiles, or with a sink
//   above 32 rows;
// - a 16-bit KV cache reloads Q every KV tile: only the 8-row-subgroup q32/q64
//   head_dim-128 tiles (plain decode, ratio >= 8) and head_dim 256 (ratio 4 or
//   a multiple of 8) keep up.
// Anything else, including head_dim 64, fp16 Q with an fp8 KV cache and other
// head sizes, gathers Q first. VLLM_XPU_SPEC_DECODE_NATIVE=1 (or 0) forces
// native (or gathered) Q.
static bool native_spec_decode_wins(
    const sycl::queue& queue,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    int64_t batch,
    int max_seqlen_k,
    bool is_sink,
    int64_t spec_q_len,
    std::optional<int> num_splits) {
  if (const char* env = std::getenv("VLLM_XPU_SPEC_DECODE_NATIVE")) {
    const std::string mode(env);
    if (mode == "1" || mode == "true") return true;
    if (mode == "0" || mode == "false") return false;
  }
  auto is_fp8 = [](at::ScalarType t) {
    return t == at::kFloat8_e4m3fn || t == at::kFloat8_e5m2;
  };
  const int64_t head_dim = q.size(-1);
  const int64_t num_heads_kv = k.size(2);
  const int64_t hg = q.size(1) / num_heads_kv;
  const int64_t rows = hg * spec_q_len;
  if (num_heads_kv == 1 && q.stride(0) == q.size(1) * q.stride(1)) return true;
  if (head_dim != 128 && head_dim != 256) return false;
  if (is_fp8(q.scalar_type())) {
    if (hg < 8 || (head_dim == 256 && hg % 8 != 0)) return false;
    if (head_dim != 128) return true;
    if (is_sink && rows > 32) return false;
    if (!paged_decode_uses_q32_q64_tile(
            q,
            k,
            max_seqlen_k,
            false,
            is_sink,
            static_cast<int>(spec_q_len),
            static_cast<int>(batch))) {
      return true;
    }
    const int block_size = static_cast<int>(k.size(1));
    const int splits = std::max(
        1,
        num_splits.value_or(get_num_splits(
            queue,
            static_cast<int>(batch),
            static_cast<int>(q.size(1) * spec_q_len),
            static_cast<int>(num_heads_kv),
            max_seqlen_k,
            block_size,
            tuned_decode_config(
                q,
                k,
                v,
                max_seqlen_k,
                false,
                is_sink,
                static_cast<int>(spec_q_len),
                static_cast<int>(batch)))));
    const auto device = queue.get_device();
    const int num_xe_cores =
        device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
        device.get_info<
            sycl::ext::intel::info::device::gpu_subslices_per_slice>();
    const int kv_tile = std::max(1, get_paged_decode_kv_tile(block_size));
    const int64_t kv_tiles = (int64_t{max_seqlen_k} + kv_tile - 1) / kv_tile;
    const int64_t q_tiles = (rows + 63) / 64;
    return vllm::xpu::paged_decode_tuning::split_q_rows(
               batch * num_heads_kv * q_tiles * splits, num_xe_cores) ||
           (kv_tiles + splits - 1) / splits > 8;
  }
  if (is_fp8(k.scalar_type())) {
    return q.scalar_type() == at::kBFloat16 &&
           (hg == 4 || (head_dim == 128 ? hg >= 6 : hg % 8 == 0));
  }
  if (head_dim == 256) return hg == 4 || hg % 8 == 0;
  return hg >= 8 && !is_sink &&
         paged_decode_uses_q32_q64_tile(
             q,
             k,
             max_seqlen_k,
             false,
             is_sink,
             static_cast<int>(spec_q_len),
             static_cast<int>(batch));
}

std::vector<at::Tensor> mha_varlen_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    std::optional<at::Tensor>& out_,
    const at::Tensor& cu_seqlens_q,  // b+1
    const at::Tensor& cu_seqlens_k,  // b+1
    std::optional<at::Tensor>& seqused_k,
    std::optional<const at::Tensor>& leftpad_k_,  // batch_size
    std::optional<at::Tensor>&
        block_table_,  // batch_size x max_num_blocks_per_seq
    std::optional<at::Tensor>& alibi_slopes_,  // num_heads or b x num_heads
    int max_seqlen_q,
    int max_seqlen_k,
    float p_dropout,
    std::optional<const at::Tensor>& q_scale,
    std::optional<const at::Tensor>& k_scale,
    std::optional<const at::Tensor>& v_scale,
    float softmax_scale,
    std::optional<const at::Tensor>& softmax_sink_,
    const bool zero_tensors,
    bool is_causal,
    int window_size_left,
    int window_size_right,
    const float softcap,
    const bool return_softmax,
    std::optional<at::Generator> gen_,
    std::optional<int> num_splits,
    bool mix_batch,
    std::optional<at::Tensor>& splits_per_seq,
    std::optional<at::Tensor>& work_list,
    std::optional<const at::Tensor>& dynamic_causal,
    std::optional<const at::Tensor>& bidir_range,
    bool bidir_clamp,
    int64_t spec_q_len,
    int64_t num_sink_tokens,
    bool split_seq_major) {
  auto q_type = q.scalar_type();
  auto k_type = k.scalar_type();
  bool q_is_fp8 = q_type == at::ScalarType::Float8_e5m2 ||
                  q_type == at::ScalarType::Float8_e4m3fn;
  TORCH_CHECK(
      q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16 ||
          q_is_fp8,
      "VLLM Kernel XPU only supports fp16, bf16, and fp8 (e4m3/e5m2) query "
      "types");

  TORCH_CHECK(
      v.scalar_type() == k_type, "key and value must have the same dtype");
  // Int4-KV: packed uint8 K/V + per-token-head float scales (not fp8
  // per-tensor broadcast). Detected here so dtype checks accept Byte KV.
  const bool is_int4_kv = k_type == at::ScalarType::Byte &&
                          k_scale.has_value() && v_scale.has_value() &&
                          k_scale->scalar_type() == at::ScalarType::Float &&
                          v_scale->scalar_type() == at::ScalarType::Float &&
                          k_scale->numel() > 1 && v_scale->numel() > 1;
  if (k_type != at::ScalarType::Float8_e5m2 &&
      k_type != at::ScalarType::Float8_e4m3fn && !is_int4_kv) {
    TORCH_CHECK(
        k.scalar_type() == q_type, "query and key must have the same dtype");
    TORCH_CHECK(
        v.scalar_type() == q_type, "query and value must have the same dtype");
  }
  if (is_int4_kv) {
    TORCH_CHECK(
        q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16,
        "int4 KV requires fp16/bf16 query");
    TORCH_CHECK(
        k.dim() == 4 && k.size(-1) == q.size(-1) / 2,
        "int4 KV packed last-dim must be head_size/2 (got K=",
        k.sizes(),
        " Q head=",
        q.size(-1),
        ")");
    // block_table_ is the paged-KV optional; is_paged is assigned later.
    TORCH_CHECK(
        block_table_.has_value(), "int4 KV M1 requires paged KV (block_table)");
    // Prefill / mix_batch not in M1 slice — decode-only vertical.
    TORCH_CHECK(
        max_seqlen_q == 1,
        "int4 KV M1 is decode-only (max_seqlen_q==1); got ",
        max_seqlen_q);
  }

  CHECK_DEVICE(q);
  CHECK_DEVICE(k);
  CHECK_DEVICE(v);

  TORCH_CHECK(
      q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
  TORCH_CHECK(
      k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
  TORCH_CHECK(
      v.stride(-1) == 1, "Input tensor must have contiguous last dimension");
  CHECK_STRIDE_ALIGNMENT(q);
  CHECK_STRIDE_ALIGNMENT(k);
  CHECK_STRIDE_ALIGNMENT(v);
  TORCH_CHECK(q.dim() == 3, "query must be in ragged format");

  // Row i: inclusive key range [start, end] holding query token i, or (-1, -1).
  if (bidir_range.has_value()) {
    const at::Tensor& range = *bidir_range;
    CHECK_DEVICE(range);
    CHECK_CONTIGUOUS(range);
    TORCH_CHECK(
        range.device() == q.device(),
        "bidir_range must be on the same device as q");
    TORCH_CHECK(
        range.scalar_type() == torch::kInt32,
        "bidir_range must have dtype torch.int32");
    TORCH_CHECK(
        range.dim() == 2 && range.size(1) == 2 && range.size(0) >= q.size(0),
        "bidir_range must be [num_query_tokens, 2]");
    TORCH_CHECK(is_causal, "bidir_range requires is_causal=true");
    TORCH_CHECK(
        !dynamic_causal.has_value(),
        "bidir_range cannot be combined with dynamic_causal");
    TORCH_CHECK(spec_q_len == 1, "bidir_range requires spec_q_len=1");
  }

  at::Tensor block_table;
  bool is_paged = block_table_.has_value();
  if (is_paged) {
    block_table = *block_table_;
    CHECK_DEVICE(block_table);
    TORCH_CHECK(
        block_table.dtype() == torch::kInt32,
        "page_table must have dtype torch.int32");
    TORCH_CHECK(
        block_table.stride(-1) == 1,
        "page_table must have contiguous last dimension");
    // The XE kernels address row i of the page table at i * size(1) (they get
    // max_blocks_per_seq = size(1) and no row stride), so a view whose rows
    // are further apart -- e.g. block_table[:, k:] -- would read the wrong
    // blocks. Pack such views; row slices like block_table[a:b] stay zero-copy.
    if (block_table.dim() == 2 && block_table.size(0) > 1 &&
        block_table.stride(0) != block_table.size(1)) {
      block_table = block_table.contiguous();
    }
    check_paged_kv_cache_strides(k, v);
  }

  CHECK_DEVICE(cu_seqlens_q);
  CHECK_CONTIGUOUS(cu_seqlens_q);
  TORCH_CHECK(
      cu_seqlens_q.dtype() == torch::kInt32,
      "cu_seqlens_q must have dtype torch.int32");

  CHECK_DEVICE(cu_seqlens_k);
  CHECK_CONTIGUOUS(cu_seqlens_k);
  TORCH_CHECK(
      cu_seqlens_k.dtype() == torch::kInt32,
      "cu_seqlens_k must have dtype torch.int32");

  if (dynamic_causal.has_value()) {
    const auto& dynamic_causal_tensor = dynamic_causal.value();
    CHECK_DEVICE(dynamic_causal_tensor);
    CHECK_CONTIGUOUS(dynamic_causal_tensor);
    TORCH_CHECK(
        dynamic_causal_tensor.device() == q.device(),
        "dynamic_causal must be on the same device as query");
    TORCH_CHECK(
        dynamic_causal_tensor.dtype() == torch::kInt32,
        "dynamic_causal must have dtype torch.int32");
    TORCH_CHECK(
        dynamic_causal_tensor.dim() == 1,
        "dynamic_causal must be a 1-D tensor");
    TORCH_CHECK(
        dynamic_causal_tensor.numel() == cu_seqlens_q.numel() - 1,
        "dynamic_causal length must equal the number of sequences");
  }

  auto& queue = vllm::xpu::vllmGetQueue(q.device().index());

  at::Tensor out;
  if (out_.has_value()) {
    out = *out_;
  }

  bool is_varlen = true;
  bool is_local = (window_size_left != -1) | (window_size_right != -1);
  bool is_sink = softmax_sink_.has_value();

  // StreamingLLM attention-sink tokens: the first num_sink_tokens KV positions
  // stay visible next to the sliding window. Independent of softmax_sink (a
  // learned per-head sink logit); both may be combined. Without a window every
  // token is visible already, so the value is ignored.
  TORCH_CHECK(
      num_sink_tokens >= 0 &&
          num_sink_tokens <= std::numeric_limits<int>::max(),
      "num_sink_tokens must be a non-negative int32, got ",
      num_sink_tokens);
  if (!is_local) num_sink_tokens = 0;
  TORCH_CHECK(
      num_sink_tokens == 0 || (is_paged && max_seqlen_q == 1),
      "num_sink_tokens > 0 is only supported by paged decode "
      "(max_seqlen_q == 1 with a block_table)");
  TORCH_CHECK(
      num_sink_tokens == 0 || !bidir_range.has_value(),
      "bidir_range does not support num_sink_tokens > 0");

  // Allocated when return_softmax is true; written by the chunk_prefill
  // kernel for prefill rows and by the paged decode kernels (FMHA epilogue
  // or ReduceSplitK) for decode rows.
  std::optional<at::Tensor> softmax_lse_opt;
  if (return_softmax) {
    int total_seqlen_q = q.size(0);
    int num_heads_q = q.size(1);
    // (nheads, total_seqlen_q) matches the CUDA/upstream FlashAttention
    // softmax_lse convention, and the writer kernel writes directly in
    // this layout (see chunk_prefill_kernel.hpp), so no transpose/copy is
    // needed on the caller side (e.g. vLLM's xpu_ops wrapper).
    softmax_lse_opt = torch::empty(
        {num_heads_q, total_seqlen_q},
        q.options().dtype(at::kFloat).device(q.device()));
  }

  at::Tensor seqlens_k = is_paged ? *seqused_k : cu_seqlens_k;
  // Ranges add no keys to decode rows, except unclamped ones left of a window.
  bool bidir_extends_window =
      bidir_range.has_value() && is_local && !bidir_clamp;
  // Native unpacked varlen speculative decode: caller passes native ragged
  // q [total_q, num_heads_q, D], out [total_q, num_heads_q, Dv], cu_seqlens_q
  // [batch + 1], and s_aux [num_heads_q] with max_seqlen_q == spec_q_len > 1.
  // XE3 paged decode reads per-request q_len directly from device cu_seqlens_q
  // so ragged / graph-padded verify batches need no host-shape assumptions.
  const bool is_unpacked_spec_decode =
      is_paged && !mix_batch && spec_q_len > 1 && max_seqlen_q == spec_q_len &&
      !is_local && !bidir_range.has_value() && !work_list.has_value() &&
      !return_softmax && !dynamic_causal.has_value() &&
      vllm::xpu::is_xe3p_arch(q.device().index());
  // Where native Q addressing is slower than plain block loads, gather each
  // request's q_len_b rows (from device cu_seqlens_q) into the packed
  // per-sequence layout once; the decode kernel then loads Q directly and
  // keeps native output addressing.
  std::optional<at::Tensor> q_prepacked;
  if (is_unpacked_spec_decode) {
    TORCH_CHECK(
        k.size(2) > 0 && q.size(1) % k.size(2) == 0,
        "num_heads_q must be a multiple of num_heads_kv");
    const int64_t spec_batch = cu_seqlens_q.size(0) - 1;
    if (!native_spec_decode_wins(
            queue,
            q,
            k,
            v,
            spec_batch,
            max_seqlen_k,
            is_sink,
            spec_q_len,
            num_splits)) {
      q_prepacked = at::empty(
          {spec_batch, q.size(1) * spec_q_len, q.size(2)}, q.options());
      spec_decode_pack(q, cu_seqlens_q, spec_q_len, k.size(2), *q_prepacked);
    }
  }
  bool is_prefill_only =
      (!mix_batch && max_seqlen_q > 1 && !is_unpacked_spec_decode) | !is_paged |
      bidir_extends_window;

  if (is_prefill_only) {
    if (!out_.has_value()) {
      // For fp8 query the output cannot be fp8; default to fp16 (matches the
      // compute dtype inferred by the Python wrapper for fp8 inputs).
      auto out_dtype = q_is_fp8 ? at::kHalf : q_type;
      out = torch::empty_like(q, q.options().dtype(out_dtype));
    }
    // Non-paged: always use chunk_prefill for everything
    std::optional<const at::Tensor> no_mask = std::nullopt;
    cutlass_chunk_prefill_interface(
        queue,
        q,
        k,
        v,
        out,
        block_table,
        cu_seqlens_q,
        seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q_scale,
        k_scale,
        v_scale,
        softmax_scale,
        softmax_sink_,
        window_size_left,
        window_size_right,
        is_varlen,
        is_paged,
        is_causal,
        is_local,
        is_sink,
        softmax_lse_opt,
        no_mask,
        dynamic_causal,
        bidir_range,
        bidir_clamp);
  } else if (max_seqlen_q > 1 && !is_unpacked_spec_decode) {
    if (!out_.has_value()) {
      // For fp8 query the output cannot be fp8; default to fp16 (matches the
      // compute dtype inferred by the Python wrapper for fp8 inputs).
      auto out_dtype = q_is_fp8 ? at::kHalf : q_type;
      out = torch::empty_like(q, q.options().dtype(out_dtype));
    }
    int batch_size = static_cast<int>(cu_seqlens_q.size(0)) - 1;
    at::Tensor seq_lens_q = cu_seqlens_q.slice(0, 1, batch_size + 1) -
                            cu_seqlens_q.slice(0, 0, batch_size);
    at::Tensor is_prefill_mask = seq_lens_q.gt(1);
    std::optional<const at::Tensor> is_prefill_opt = is_prefill_mask;

    cutlass_chunk_prefill_interface(
        queue,
        q,
        k,
        v,
        out,
        block_table,
        cu_seqlens_q,
        seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q_scale,
        k_scale,
        v_scale,
        softmax_scale,
        softmax_sink_,
        window_size_left,
        window_size_right,
        is_varlen,
        is_paged,
        is_causal,
        is_local,
        is_sink,
        softmax_lse_opt,
        is_prefill_opt,
        dynamic_causal,
        bidir_range,
        bidir_clamp);

    // Paged decode: processes only decode batches (skips prefill)
    int eff_window_left =
        window_size_left == -1 ? max_seqlen_k : window_size_left;
    int eff_window_right =
        window_size_right == -1 ? max_seqlen_k : window_size_right;
    int effective_seqlen_k =
        is_local ? std::min(max_seqlen_k, eff_window_left + 1) : max_seqlen_k;

    int num_tokens = batch_size;
    int num_heads_q = q.size(1);
    int head_dim = q.size(2);
    int num_heads_kv = k.size(2);
    int kv_block_size = k.size(1);

    int num_kv_splits = 1;
    at::Tensor tmp_out = out;
    at::Tensor decode_softmax_lse_accum;

    cutlass_paged_decode_interface(
        queue,
        q,
        k,
        v,
        out,
        tmp_out,
        decode_softmax_lse_accum,
        block_table,
        cu_seqlens_q,
        seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q_scale,
        k_scale,
        v_scale,
        softmax_scale,
        softmax_sink_,
        eff_window_left,
        eff_window_right,
        is_varlen,
        is_paged,
        false,  // is_causal: always false for decode;
        is_local,
        is_sink,
        num_kv_splits,
        is_prefill_opt,
        splits_per_seq,
        work_list,
        softmax_lse_opt);
  } else {
    // Normalize -1 (unbounded) to max_seqlen_k for kernel masking logic
    // In decode phase the window_size_right doesn't have effect
    int eff_window_left =
        window_size_left == -1 ? max_seqlen_k : window_size_left;
    int eff_window_right =
        window_size_right == -1 ? max_seqlen_k : window_size_right;
    int effective_seqlen_k =
        is_local
            ? static_cast<int>(std::min<int64_t>(
                  max_seqlen_k, int64_t{eff_window_left} + 1 + num_sink_tokens))
            : max_seqlen_k;

    int num_tokens = q.size(0);
    int batch_size = static_cast<int>(cu_seqlens_q.size(0)) - 1;
    int num_heads_q = q.size(1);
    // Int4: V storage last-dim is packed_hs; logical output head dim is Q's.
    int v_head_dim = is_int4_kv ? static_cast<int>(q.size(-1))
                                : static_cast<int>(v.size(-1));
    int num_heads_kv = k.size(2);
    int block_size = k.size(1);
    const int packed_num_heads_q =
        is_unpacked_spec_decode ? num_heads_q * static_cast<int>(spec_q_len)
                                : num_heads_q;

    // NOTE: large head sizes (MLA head_size_qk=576, head_size_vo=512) used to
    // be restricted to q_packed <= 8 here. The paged decode epilogue's
    // cross-SG SLM reduction buffer is q_packed * ShapeOut_V * SGPerWG *
    // sizeof(float), and with a full-width V tile q_packed=16 asked for
    // 128 KiB, which exceeds the per-WG SLM cap and hung at submit. The
    // decode policies now cap ShapeOut_V at 256 and split V across grid.x
    // (see decode_shapeout_v in fmha_utils.hpp), so with kv_tile=_64
    // (SGPerWG=4) q_packed=16 needs only 64 KiB and the guard is no longer
    // required. XE3P keeps the full-width V tile but never uses q_packed=16
    // above head_size 256 (see paged_decode_xe3.cpp).

    // Output shape uses V's head_dim (may differ from Q/K for MLA).
    // For fp8 query the output cannot be fp8; default to fp16 (matches the
    // compute dtype inferred by the Python wrapper for fp8 inputs).
    if (!out_.has_value()) {
      auto out_dtype = q_is_fp8 ? at::kHalf : q_type;
      out = torch::empty(
          {num_tokens, num_heads_q, v_head_dim},
          q.options().dtype(out_dtype).device(q.device()));
    } else if (is_unpacked_spec_decode) {
      TORCH_CHECK(
          out.stride(-1) == 1,
          "Output tensor must have contiguous last dimension");
    }

    // Packed speculative decode: each sequence's spec_q_len query positions
    // are folded into the head dim (position-major within each KV head group)
    // so the KV cache is streamed once for all positions; the kernel applies
    // the per-position causal limit.
    TORCH_CHECK(spec_q_len >= 1, "spec_q_len must be >= 1");
    if (spec_q_len > 1) {
      TORCH_CHECK(
          !is_local && (max_seqlen_q == 1 || is_unpacked_spec_decode) &&
              !mix_batch && !work_list.has_value() && !return_softmax,
          "spec_q_len > 1 requires plain single-row paged decode "
          "without softmax_lse");
      TORCH_CHECK(
          (packed_num_heads_q / num_heads_kv) % spec_q_len == 0,
          "spec_q_len must divide num_heads_q / num_heads_kv");
    }

    // R6 Phase A: int4 Cute deep-only split-K when VLLM_XPU_FA_INT4_SPLITK=1
    // (default OFF). Uses num_splits_int4 — never fp16 get_num_splits
    // (STOP_SPLITK_KEY). M1 always forces splits=1.
    const bool int4_allow_splitk =
        is_int4_kv && vllm::xpu::fa_int4_splitk() &&
        !vllm::xpu::env_flag("VLLM_XPU_FA_INT4_M1_SYCL", /*default_on=*/false);
    int num_kv_splits = 1;
    if (is_int4_kv && !int4_allow_splitk) {
      num_kv_splits = 1;
    } else if (is_int4_kv && int4_allow_splitk) {
      if (num_splits.has_value()) {
        num_kv_splits = num_splits.value();
      } else {
        // Int4 Cute path requires block_size % 64 == 0 → kv_tile=64.
        constexpr int kInt4KvTile = 64;
        int kv_tiles = static_cast<int>(
            (int64_t{effective_seqlen_k} + kInt4KvTile - 1) / kInt4KvTile);
        auto device = queue.get_device();
        int num_xe_cores =
            device.get_info<sycl::ext::intel::info::device::gpu_slices>() *
            device.get_info<
                sycl::ext::intel::info::device::gpu_subslices_per_slice>();
        num_kv_splits = vllm::xpu::paged_decode_tuning::num_splits_int4(
            /*head_dim=*/128,
            batch_size,
            num_heads_q,
            num_heads_kv,
            effective_seqlen_k,
            kv_tiles,
            num_xe_cores);
      }
    } else {
      num_kv_splits = num_splits.value_or(get_num_splits(
          queue,
          batch_size,
          packed_num_heads_q,
          num_heads_kv,
          effective_seqlen_k,
          block_size,
          tuned_decode_config(
              q,
              k,
              v,
              max_seqlen_k,
              is_local,
              is_sink,
              is_unpacked_spec_decode ? static_cast<int>(spec_q_len) : 1,
              batch_size)));
    }

    const int accum_rows = is_unpacked_spec_decode ? batch_size : num_tokens;
    // The partial outputs carry the output precision, which differs from Q's
    // for full fp8 attention.
    at::Tensor tmp_out =
        num_kv_splits == 1
            ? out
            : at::empty(
                  {accum_rows, packed_num_heads_q * num_kv_splits, v_head_dim},
                  out.options().device(out.device()));
    at::Tensor softmax_lse_accum =
        num_kv_splits == 1
            ? at::Tensor()
            : at::empty(
                  {accum_rows, packed_num_heads_q, num_kv_splits},
                  q.options().dtype(at::kFloat).device(q.device()));

    std::optional<const at::Tensor> no_mask = std::nullopt;

    // For paged decode (single query per sequence), causal masking is a
    // no-op: seqused_k already constrains KV to only the valid past tokens,
    // so there are no "future" tokens to mask. Passing is_causal=true
    // triggers a seq_len formula that adds +q_sg_tile extra KV positions,
    // causing invalid cache entries to pollute the attention output.
    cutlass_paged_decode_interface(
        queue,
        q,
        k,
        v,
        out,
        tmp_out,
        softmax_lse_accum,
        block_table,
        cu_seqlens_q,
        seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q_scale,
        k_scale,
        v_scale,
        softmax_scale,
        softmax_sink_,
        eff_window_left,
        eff_window_right,
        is_varlen,
        is_paged,
        false,  // is_causal: always false for decode; see comment above
        is_local,
        is_sink,
        num_kv_splits,
        no_mask,
        splits_per_seq,
        work_list,
        softmax_lse_opt,
        static_cast<int>(spec_q_len),
        static_cast<int>(num_sink_tokens),
        split_seq_major,
        q_prepacked.has_value() ? &*q_prepacked : nullptr);
  }

  if (return_softmax) {
    at::Tensor softmax_lse =
        softmax_lse_opt.has_value() ? *softmax_lse_opt : torch::empty({});
    return {out, softmax_lse};
  } else {
    at::Tensor softmax_lse;
    return {out, softmax_lse};
  }
}

// Rows per work-group of the XE3P head_dim-256 paged decode tile mha_varlen_fwd
// launches for this decode (packed speculative decode: q holds num_heads_q *
// spec_q_len heads). For tests; 0 where it does not apply.
int64_t get_paged_decode_tile_rows(
    const at::Tensor& q, const at::Tensor& k, int64_t max_seqlen_k) {
  CHECK_DEVICE(q);
  CHECK_DEVICE(k);
  TORCH_CHECK(
      q.dim() == 3 && k.dim() == 4 && k.size(2) > 0 &&
          q.size(1) % k.size(2) == 0 && q.size(2) == k.size(3),
      "Expected single-token Q [batch, heads, dim] and a paged K cache");
  TORCH_CHECK(
      max_seqlen_k > 0 && max_seqlen_k <= std::numeric_limits<int>::max(),
      "max_seqlen_k must be a positive int32");
  return paged_decode_tile_rows(
      q,
      k,
      static_cast<int>(max_seqlen_k),
      /*is_local=*/false,
      /*is_sink=*/false);
}
}  // namespace FLASH_NAMESPACE

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "get_paged_decode_num_splits(Tensor q, Tensor k, Tensor v, "
      "int max_seqlen_k) -> int");
  ops.impl(
      "get_paged_decode_num_splits",
      torch::kXPU,
      &FLASH_NAMESPACE::get_paged_decode_num_splits);
  ops.def(
      "get_paged_decode_tile_rows(Tensor q, Tensor k, int max_seqlen_k) -> "
      "int");
  ops.impl(
      "get_paged_decode_tile_rows",
      torch::kXPU,
      &FLASH_NAMESPACE::get_paged_decode_tile_rows);
  ops.def(
      "varlen_fwd(Tensor q, Tensor k, Tensor v, Tensor!? out, Tensor "
      "cu_seqlens_q, "
      "Tensor cu_seqlens_k, Tensor? seqused_k, Tensor? leftpad_k, Tensor? "
      "block_table, Tensor? alibi_slopes, "
      "int max_seqlen_q, int max_seqlen_k, float p_dropout, Tensor? q_scale, "
      "Tensor? k_scale, "
      "Tensor? v_scale, "
      "float softmax_scale, Tensor? softmax_sink, bool zero_tensors, "
      "bool is_causal, int window_size_left, int window_size_right, float "
      "softcap, bool return_softmax, "
      "Generator? gen, int? num_splits, bool mix_batch, Tensor? "
      "splits_per_seq, Tensor? work_list, Tensor? dynamic_causal=None, "
      "Tensor? bidir_range=None, bool bidir_clamp=False, int spec_q_len=1, "
      "int num_sink_tokens=0, bool split_seq_major=False) -> Tensor[]");
  ops.impl(
      "varlen_fwd",
      torch::kXPU,
      make_pytorch_shim(&FLASH_NAMESPACE::mha_varlen_fwd));
  ops.def(
      "spec_decode_expand_meta(Tensor cu_seqlens_q, Tensor seqused_k, "
      "Tensor block_table, int total) -> Tensor[]");
  ops.impl(
      "spec_decode_expand_meta",
      torch::kXPU,
      &FLASH_NAMESPACE::spec_decode_expand_meta);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
