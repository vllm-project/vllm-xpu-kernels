# Kernel Configuration Files

This directory contains `.conf` files that control which attention kernel
variants are compiled.

| File | Kernels | Use Case |
|------|---------|----------|
| `chunk_prefill_full.conf` | 240 | Chunk prefill — all combinations |
| `chunk_prefill_default.conf` | 104 | Chunk prefill — Llama, Qwen, DeepSeek MLA, Falcon, Gemma, Phi, GLM |
| `paged_decode_full.conf` | 384 | Paged decode — all combinations |
| `paged_decode_default.conf` | 57 | Paged decode — Llama, Qwen, DeepSeek MLA, Falcon, Starcoder2, Phi, VLM2Vec |

For config file format, usage examples, model-specific guidance, and
troubleshooting, see **[KERNEL_CONFIGURATION.md](../../../../KERNEL_CONFIGURATION.md)**
at the repository root.

Note: each chunk prefill config line expands to two kernels (the standard and
`_b16` policy for that head size), so the 52 unique tuples in
`chunk_prefill_default.conf` produce 104 kernels. Paged decode config tuples map
one-to-one to kernels; its default file contains 57 unique tuples (XE2 skips the
XE3-only `32` / `64` qgroup entries). XE3 additionally builds a full-fp8 variant
of every paged decode kernel and of the `head_size` 128 / 256 (non-`_b16`) chunk
prefill kernels.
