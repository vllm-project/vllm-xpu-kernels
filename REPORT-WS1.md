# REPORT-WS1 — Cute/DPAS Int4KV paged_decode

Date: 2026-11-26 (R4 update 2026-11-29)  
Branch: `fa2-int4-xpu`  
Tree: `/home/herdr/work/coder/vllm-xpu-kernels`

## What landed

- Enabled `DecodeFwdMainloop::Int4KV` (`can_implement` + per-token-head dequant FE into ElementQ DPAS fragments).
- Host hot path: uint8 KV + per-token-head scales → Cute `decode_int4_dispatch` (q8/q16 × h128 × p64 only).
- M1 scalar SYCL retired from hot path; restore with `VLLM_XPU_FA_INT4_M1_SYCL=1`.
- `FA_INT4.md` updated.

## R3 / JOB5–6 (keep tip `9494265`)

- R3 `f517ffb` full-row `dequant_row_to` + sink soft-prefetch → JOB5 KEY tg ~½.
- `f189edf` dropped soft-prefetch; `9494265` scale-hoist only → JOB6 PASS KEY ~54–57.
- **Bans:** never hot-path `dequant_row_to`; never sink-memcpy soft-prefetch.

## R4 (DESIGN-fa-int4-r4) — Phases A/B/C

| Phase | What | Flag (defaults) |
|-------|------|-----------------|
| **A** | Packed-u8 vector row load; dequant only MMA lanes; keep scale-hoist | `VLLM_XPU_FA_INT4_TILE_FE` **ON** (`0` → `9494265` FE) |
| **B** | Cute `XE_PREFETCH_2D` `%%null` on packed-u8 | `VLLM_XPU_FA_INT4_LSC_PREFETCH` **OFF** |
| **C** | `num_kv_splits>1` + ReduceSplitK | `VLLM_XPU_FA_INT4_SPLITK` **OFF** (graph-safe) |
| **D** | Spec-OFF harness | ops only — see `FA_INT4.md` |

**XPU graph fix:** Int4KV uses `local_mem_size` / `local_accessor` instead of `work_group_scratch_memory` so muse boot with `VLLM_XPU_ENABLE_XPU_GRAPH=1` works (oneAPI < 2026.0 cannot capture WG-scratch kernels).

## Scope locks

- hd=128, packed_hs=64, block_size % 64 == 0, decode-only, xe_2
- No WS2/WS3 (Hadamard / fused write)

## Tester queue — wheel build

```bash
source /opt/intel/oneapi/setvars.sh
cd /home/herdr/work/coder/vllm-xpu-kernels
uv pip install --no-build-isolation -e .
```

A/B: default Cute path vs `VLLM_XPU_FA_INT4_M1_SYCL=1`.  
Gates: ≥15 GB/s @8k; KEY ≥50; Oracle A; Spec OFF for attribution.

## Push

Remote fork only: `fork` → `krisclarkdev/vllm-xpu-kernels` (never `origin` / vllm-project).
