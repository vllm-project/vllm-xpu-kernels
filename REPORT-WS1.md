# REPORT-WS1 — Cute/DPAS Int4KV paged_decode

Date: 2026-11-26 (R5 Phase A 2026-11-29)  
Branch: `fa2-int4-xpu`  
Tree: `/home/herdr/work/coder/vllm-xpu-kernels`  
KEEP tip before R5A: `4e5c0fa` (JOB9c KEY 58.94)

## What landed

- Enabled `DecodeFwdMainloop::Int4KV` (`can_implement` + per-token-head dequant FE into ElementQ DPAS fragments).
- Host hot path: uint8 KV + per-token-head scales → Cute `decode_int4_dispatch` (q8/q16 × h128 × p64 only).
- M1 scalar SYCL retired from hot path; restore with `VLLM_XPU_FA_INT4_M1_SYCL=1`.
- `FA_INT4.md` updated.

## R3 / JOB5–6 (keep tip `9494265`)

- R3 `f517ffb` full-row `dequant_row_to` + sink soft-prefetch → JOB5 KEY tg ~½.
- `f189edf` dropped soft-prefetch; `9494265` scale-hoist only → JOB6 PASS KEY ~54–57.
- **Bans:** never hot-path `dequant_row_to`; never sink-memcpy soft-prefetch.

## R5 (DESIGN-fa-int4-r5) — Phase A

| Phase | What | Flag (defaults) |
|-------|------|-----------------|
| **A#1** | Needed-byte u32 FE — JOB12b **FLAT** vs TILE=1 Spec-OFF | retired as win path |
| **A#2** | Cute `make_block_2d_copy_B` on packed_hs=64 + MMA-lane `dequant_lane` | `TILE_FE` **1**; opt-in **`3`** / `PACKED_FE=1` |
| **B** | LSC — not this job | `LSC_PREFETCH` **OFF** |
| **C** | Split-K — not this job | `SPLITK` **OFF** |

**R5A#2 FE:** one XE_LOAD_2D packed K tile per K; V per-VV packed slice matching PV tile; scale-hoist + `dequant_lane` only. Never `load_packed_u8_row(64)` / `dequant_row_to` / sink-prefetch. Default tip stays level 1 until KEY≥58.

### JOB7/8 STOP carry-forward

| Tag | Evidence | Action |
|-----|----------|--------|
| **STOP_TILE_ROW** | JOB8: full-row `load_packed_u8_row(64)` → KEY ~54→~7 | Env `2` clamped; hot path gone |
| **STOP_LSC** | Unproven alone vs KEY≥58 | Default **OFF** |
| **STOP_SPLITK_KEY** | fp16 splitter over-splits short KEY | Default **OFF** |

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
