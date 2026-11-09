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
