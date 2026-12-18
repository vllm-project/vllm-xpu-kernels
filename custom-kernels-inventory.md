# Custom kernel inventory

This inventory tracks Python-visible custom operators added to this repository.

| Extension | Operator | Purpose |
| --- | --- | --- |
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
| `_xpu_C` | `kda_prefill` | Kimi Delta Attention varlen prefill from raw gate/beta projections with per-sequence initial/final states and optional prefill checkpoints; matches vLLM's Triton `chunk_kda_with_fused_gate`, wrapped by `vllm_xpu_kernels.kda_interface.chunk_kda_with_fused_gate`. |
| `_xpu_C` | `kda_recurrent` | Kimi Delta Attention decode and speculative decode in place on the state pool; matches vLLM's Triton `fused_recurrent_kda` (and `fused_recurrent_kda_packed_decode` via strided q/k/v views), wrapped by the functions of the same names in `vllm_xpu_kernels.kda_interface`. |
| `_C` | `fused_rms_norm_gated` | Gated RMSNorm `rms_norm(x) * weight * act(g)` with `sigmoid` or `swish` gate; reads row-strided input and gate in place. |
