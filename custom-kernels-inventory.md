# Custom kernel inventory

This inventory tracks Python-visible custom operators added to this repository.

| Extension | Operator | Purpose |
| --- | --- | --- |
| `_C` | `topk_transform_ragged` | DSA prefill fused top-k: select per-row top-k of contiguous-KV scores, emit selected column + out_offset (port of sglang `topk_transform_ragged_v2`). |
| `_C` | `topk_transform_paged` | DSA decode fused top-k + page-table transform, with raw/page/dual output modes (port of sglang `topk_transform_paged_v2`). |
| `_C` | `topk_transform_sparse` | DSA V4.1 sparse indexer fused top-k over bf16 logits, emit block-table transform (port of sglang `topk_transform_sparse`). |
| `_xpu_C` | `qwen4_exp_ple_ngram_ids` | Compute request-aware PLE n-gram embedding IDs. |
| `_xpu_C` | `qwen4_exp_ple_conv` | Run decode, prefill, or speculative dilated short convolution and update persistent state. |
| `_xpu_C` | `qwen4_exp_qsa_visible_blocks` | Derive visible compressed-block counts. |
| `_xpu_C` | `qwen4_exp_qsa_expand_block_indices` | Expand selected compressed blocks to causal token indices. |
| `_xpu_C` | `qwen4_exp_qsa_store_cache_rows` | Store fixed-width data or position rows into paged caches. |
| `_xpu_C` | `qwen4_exp_qsa_compress_groups` | Pool completed raw-key groups and recover their first RoPE positions. |
| `_C` | `fused_gelu_mxfp8_quant` | Fuse GELU activation (`none` or `tanh`) with 32-element-group MXFP8 quantization, producing FP8 values and e8m0 scales; supports transposed scale storage. |
| `_xpu_C` | `cutlass_grouped_gemm_w2_interface` | Run the MoE down-projection (w2) grouped GEMM; same arguments as `cutlass_grouped_gemm_interface`. |
| `_xpu_C` | `cutlass_grouped_gemm_gate_up_interface` | Run the Xe3P gate/up grouped GEMM with the activation (and optionally the gemm2 input quantization) fused into its epilogue. |
| `_xpu_C` | `cutlass_grouped_gemm_gate_up_supported` | List the fused gate/up (dtype, activation, clamp) kernels this build compiled. |
| `_xpu_C` | `xe3_grouped_gemm_b_prepack_group` | Report the K-atom group the Xe3P grouped GEMM expects prepacked weights in, or 0 for unpacked. |
| `_C` | `hisparse_resolve_residency` | Map HiSparse top-k tokens to hot-buffer slots, evict by LRU, and emit the host-to-device swap list. |
| `_C` | `hisparse_gather_compact` | Copy the compact decode swap list from host KV rows into the hot buffer. |
| `_C` | `hisparse_gather_plan` | Copy the rows marked in a prefill miss mask from host KV rows into the hot buffer. |
| `_C` | `hisparse_invalidate_written_slots` | Drop hot-buffer entries whose device slots were just overwritten. |
| `_C` | `xpu_host_alloc` | Allocate a USM host buffer of exactly the requested size that kernels can read directly. |
| `_C` | `memcpy_batch_async` | `cuMemcpyBatchAsync` counterpart: copy N independent (src, dst, size) triples on the current XPU stream for vLLM's CPU KV offload paths. |
| `_xpu_C` | `deepseek_fused_indexer_qk_rope_fp8_cache` | Fuse the sparse-attention indexer Q RoPE/FP8 quant with K LayerNorm, RoPE, FP8 quant and paged-cache insert; `rope_first` selects the GLM-5 / DeepSeek-V3.2 layout. |
| `_C_cache_ops` | `mla_norm_rope_cache` | Fuse HY V4 MLA latent RMSNorm, Q/K RoPE and KV-cache insert. |
| `_vllm_fa2_C` | `spec_decode_expand_meta` | Build expanded speculative-decode metadata (per-token cu_seqlens, causal seqused_k, block-table rows) from device `cu_seqlens_q` in one kernel; ragged and graph-padded batches need no host sync. |
| `_vllm_fa2_C` | `get_paged_decode_num_splits` | Report the KV split count `varlen_fwd` picks for a single-token paged decode, for tests of the split heuristic. |
| `_vllm_fa2_C` | `get_paged_decode_tile_rows` | Report the rows per work-group of the XE3P head_dim 129..256 paged decode tile `varlen_fwd` launches (0 where it does not apply). |
| `_C` | `persistent_topk` | Select the per-row top-k of the DSA indexer logits for rows of varying length, with a cooperative multi-work-group path for long rows. |
| `_C` | `dsa_topk_ragged` | DSA prefill top-k over contiguous-KV scores; emits the selected column plus a per-row offset. |
| `_C` | `dsa_topk_paged` | DSA decode top-k with an optional page-table transform; can also emit the raw column indices. |
| `_C` | `dsa_topk_sparse` | DSA sparse-indexer top-k over fp32 or bf16 candidate logits, mapped through each row's block list. |
