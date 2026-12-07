# Custom kernel inventory

This checkout did not contain an inventory before the Qwen4-Exp work. The
entries below cover the operators added by that effort and by later MoE work.

| Extension | Operator | Purpose |
| --- | --- | --- |
| `_xpu_C` | `qwen4_exp_ple_ngram_ids` | Compute request-aware PLE n-gram embedding IDs. |
| `_xpu_C` | `qwen4_exp_ple_conv` | Run decode, prefill, or speculative dilated short convolution and update persistent state. |
| `_xpu_C` | `qwen4_exp_qsa_visible_blocks` | Derive visible compressed-block counts. |
| `_xpu_C` | `qwen4_exp_qsa_expand_block_indices` | Expand selected compressed blocks to causal token indices. |
| `_xpu_C` | `qwen4_exp_qsa_store_cache_rows` | Store fixed-width data or position rows into paged caches. |
| `_xpu_C` | `qwen4_exp_qsa_compress_groups` | Pool completed raw-key groups and recover their first RoPE positions. |
| `_xpu_C` | `cutlass_grouped_gemm_w2_interface` | Run the MoE down-projection (w2) grouped GEMM; same arguments as `cutlass_grouped_gemm_interface`. |
| `_xpu_C` | `cutlass_grouped_gemm_gate_up_interface` | Run the Xe3P gate/up grouped GEMM with the activation (and optionally the gemm2 input quantization) fused into its epilogue. |
| `_xpu_C` | `cutlass_grouped_gemm_gate_up_supported` | List the fused gate/up (dtype, activation, clamp) kernels this build compiled. |
| `_xpu_C` | `xe3_grouped_gemm_b_prepack_group` | Report the K-atom group the Xe3P grouped GEMM expects prepacked weights in, or 0 for unpacked. |
| `_C` | `masked_moe_activation` | Apply a MoE activation to each expert's valid token prefix only. |
| `_C` | `masked_silu_and_mul_quant` | Run `silu_and_mul_quant` on the leading valid rows only. |
| `_C` | `masked_silu_and_mul_per_block_quant` | Run `silu_and_mul_per_block_quant` on the leading valid rows only. |
