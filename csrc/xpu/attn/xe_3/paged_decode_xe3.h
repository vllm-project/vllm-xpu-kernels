#include <torch/all.h>

namespace vllm::xpu::xe3 {
void cutlass_paged_decode_xe3(
    sycl::queue& queue,
    const at::Tensor& query,      // [seq_q, heads, head_size]
    const at::Tensor& key_cache,  // [num_block, block_size, heads, head_size]
    const at::Tensor& value_cache,
    at::Tensor& out,
    at::Tensor&
        temp_out,  // [batch, num_head_q, seq_q, head_size, num_kv_splits]
    at::Tensor& softmax_lse_accum,  // [batch, num_head_q, seq_q, num_kv_splits]
    const at::Tensor& block_table,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    int max_seqlen_q,
    int max_seqlen_k,
    std::optional<const at::Tensor>& q_scale,
    std::optional<const at::Tensor>& k_scale,
    std::optional<const at::Tensor>& v_scale,
    double sm_scale,
    std::optional<const at::Tensor>& sm_sink_,
    int window_size_left,
    int window_size_right,
    bool is_varlen,
    bool is_paged,
    bool is_causal,
    bool is_local,
    bool is_sink,
    int num_kv_splits,
    std::optional<const at::Tensor>& is_prefill,
    std::optional<at::Tensor>& splits_per_seq,
    std::optional<at::Tensor>& work_list,
    std::optional<at::Tensor>& softmax_lse,
    int spec_q_len = 1,
    int num_sink_tokens = 0,
    bool split_seq_major = false,
    // Pre-gathered packed Q [batch, Hq * spec_q_len, D] for native
    // speculative decode (see flash_api.cpp); null reads query directly.
    const at::Tensor* q_prepacked = nullptr);

// Whether cutlass_paged_decode_xe3 runs this paged decode on the packed
// 32/64-row head_dim-128 tiles (decode_policy_q32_h128_p64 /
// decode_policy_q64_h128_p64). The host split heuristic uses it to model the
// tile that actually launches.
bool paged_decode_uses_q32_q64_tile(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    int max_seqlen_k,
    bool is_causal,
    bool is_local,
    bool is_sink,
    int spec_q_len = 1,
    int batch_size = -1);

// Rows per work-group of the head_dim 129..256 tile that
// cutlass_paged_decode_xe3 launches for this paged decode (8, 16, 32 or 64; 0
// for other head dims). The packed speculative decode passes num_heads_q *
// spec_q_len query heads.
int paged_decode_tile_rows(
    const at::Tensor& query,
    const at::Tensor& key_cache,
    int max_seqlen_k,
    bool is_causal,
    bool is_local,
    bool is_sink,
    int spec_q_len = 1,
    int batch_size = -1);

}  // namespace vllm::xpu::xe3
