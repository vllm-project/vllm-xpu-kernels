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

## R5 (DESIGN-fa-int4-r5) — Phase A STOP (2 attempts)

| Phase | What | Verdict |
|-------|------|---------|
| **A#1** | Needed-byte u32 FE | JOB12b **FLAT** (20.09 vs 20.04) |
| **A#2** | Cute `make_block_2d_copy_B` packed_hs=64 | JOB13b **REGRESS** Spec-OFF KEY 15.16 vs TILE=1 20.59 (−26%) |
| **B/C** | LSC / SPLITK | still **OFF** |

### STOP tags

| Tag | Evidence | Action |
|-----|----------|--------|
| **STOP_TILE_ROW** | JOB8: full-row `load_packed_u8_row(64)` → KEY ~54→~7 | Env `2` clamped→1 |
| **STOP_PACKED_FE** | JOB13b: TILE_FE=3 Cute copy KEY −26% Spec-OFF | Env `3` clamped→1; `PACKED_FE` ignored |
| **STOP_LSC** | Unproven alone vs KEY≥58 | Default **OFF** |
| **STOP_SPLITK_KEY** | fp16 splitter over-splits short KEY | Default **OFF**; R6 uses `num_splits_int4` instead |

## R6 (DESIGN-fa-int4-r6) — Phase A attempt #1

Deep-only int4-calibrated split-K on KEEP tip FE (`TILE_FE=1`). No FE/LSC/PACKED changes.

| Rule | Attempt #1 |
|------|------------|
| Gate | `seqlen_k < 8192` OR `kv_tiles < 8` → **splits=1** |
| Cap | `≤ 4`; fewer than fp16 (`kv_tiles/16`) |
| Saturation | `batch * Hkv ≥ num_xe_cores` → **1** |
| Flag | `VLLM_XPU_FA_INT4_SPLITK` default **OFF** |
| M1 | always splits=1 |

Gates: Spec-OFF KEY ≥21.79 (JOB11); APPROX ≥58; deep ≥ JOB11; Oracle A splits=1 vs N.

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
