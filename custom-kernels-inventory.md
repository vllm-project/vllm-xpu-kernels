# Custom kernel inventory

This checkout did not contain an inventory before the Qwen4-Exp work. The
entries below cover the operators added by that effort.

| Extension | Operator | Purpose |
| --- | --- | --- |
| `_xpu_C` | `qwen4_exp_ple_ngram_ids` | Compute request-aware PLE n-gram embedding IDs. |
| `_xpu_C` | `qwen4_exp_ple_conv` | Run decode, prefill, or speculative dilated short convolution and update persistent state. |
| `_xpu_C` | `qwen4_exp_qsa_visible_blocks` | Derive visible compressed-block counts. |
| `_xpu_C` | `qwen4_exp_qsa_expand_block_indices` | Expand selected compressed blocks to causal token indices. |
| `_xpu_C` | `qwen4_exp_qsa_store_cache_rows` | Store fixed-width data or position rows into paged caches. |
| `_xpu_C` | `qwen4_exp_qsa_compress_groups` | Pool completed raw-key groups and recover their first RoPE positions. |
| `_xpu_C` | `qwen4_mono::supported` | Check whether the active device and queue support Qwen4 TP2 monokernel decode. |
| `_xpu_C` | `qwen4_mono::kernel_resources`, `qwen4_mono::long_qsa_kernel_resources` | Report device resources for the compiled GDN and QSA kernels. |
| `_xpu_C` | `qwen4_mono::mailbox_bytes`, `qwen4_mono::control_words` | Report storage requirements for peer exchange and per-layer control. |
| `_xpu_C` | `qwen4_mono::workspace_bytes`, `qwen4_mono::workspace_bytes_for_context` | Size the scratch workspace for short and long decode. |
| `_xpu_C` | `torch.classes.qwen4_mono.Region` | Own a TP2 peer region and its health word. |
| `_xpu_C` | `torch.classes.qwen4_mono.Layer` | Run a whole GDN or QSA decoder layer on an eligible XPU. |
