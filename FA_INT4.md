# FA2 int4-KV (greenfield) — local fork notes

Pinned upstream clone SHA at clone time: see `PINNED_SHA.txt`.

## Status (WS1 Cute/DPAS + R4/R5)

| Piece | Status |
|-------|--------|
| `csrc/xpu/attn/int4_kv_dequant.hpp` | **Landed** — sparse lane + R5 needed-byte u32 helpers; soft-prefetch deleted (JOB5) |
| `DecodeFwdMainloop::Int4KV` | **R5A#2** — tip scalar+hoist; TILE_FE=3 / PACKED_FE = Cute `make_block_2d_copy_B` on packed_hs; STOP_TILE_ROW; LSC/SPLITK OFF |
| Host dispatch (`paged_decode_xe2.cpp`) | **Cute hot path** for uint8 KV + per-token-head scales (hd=128, block%64) |
| M1 SYCL `paged_decode_int4.hpp` | **Rollback only** — `VLLM_XPU_FA_INT4_M1_SYCL=1` (A/B unchanged); splits≤1 |
| `flash_api.cpp` | Byte KV allowed; decode-only; split-K gated by `VLLM_XPU_FA_INT4_SPLITK` |
| `FA_INT4_AVAILABLE` in `flash_attn_interface.py` | **True** (wheel links int4 decode; still needs env) |
| M1 target (kept) | decode, hd=128, block=64, xe_2 |
| Write path | Reuse Triton `reshape_and_cache_int4` (vLLM) |

Baseline KEEP: tip `4e5c0fa` (JOB9c KEY ~58.94; scalar+hoist = `9494265`). JOB5/JOB8 bans: no `dequant_row_to`; no sink-prefetch; no `load_packed_u8_row(64)`.

## Build

```bash
# oneAPI SYCL env matching trellis-serve
source /opt/intel/oneapi/setvars.sh   # or image env
cd /home/herdr/work/coder/vllm-xpu-kernels
# follow Dockerfile.xpu / build_script for wheel
uv pip install --no-build-isolation -e .
# or wheel:
# python -m build --wheel  (with oneAPI + torch XPU env)
```

Host dequant smoke (no GPU):

```bash
g++ -std=c++17 -I. -o /tmp/test_int4_dequant tests/attn/test_int4_kv_dequant_host.cpp
/tmp/test_int4_dequant
```

## Runtime

| Env | Default | Effect |
|-----|---------|--------|
| `VLLM_XPU_FA_INT4=1` | (vLLM) | vLLM routes int4 FA (Python) |
| `VLLM_XPU_FA_INT4_M1_SYCL=1` | OFF | Force M1 scalar SYCL decode (oracle / A/B); splits forced to 1 |
| `VLLM_XPU_FA_INT4_TILE_FE` | **1** | `0`/`1` = scalar+hoist (KEEP). **`2` clamped→1**. **`3`** = R5A#2 Cute packed TiledCopy |
| `VLLM_XPU_FA_INT4_PACKED_FE` | **OFF** | Alias of TILE_FE=3 (`make_block_2d_copy_B` on packed_hs=64; not full-row memcpy) |
| `VLLM_XPU_FA_INT4_LSC_PREFETCH` | **OFF** | Cute `XE_PREFETCH_2D` / `%%null`. **STOP_LSC** — leave OFF this job |
| `VLLM_XPU_FA_INT4_SPLITK` | **OFF** | **STOP_SPLITK_KEY** — leave OFF this job |
| (default kernels) | | Cute/DPAS Int4KV dequant FE |

**XPU graph:** Int4KV launches use `local_accessor` SLM (`compat::local_mem_size`), not `work_group_scratch_memory`, so `VLLM_XPU_ENABLE_XPU_GRAPH=1` works on oneAPI < 2026.0. Enabling `SPLITK=1` still uses the graph-safe local_mem path.

`FA_INT4_AVAILABLE = True` when the wheel links int4 decode.
vLLM still needs `VLLM_XPU_FA_INT4=1`. Oracle A/B on B70 before prod.

### Spec-OFF (Phase D ops — no kernel change)

True e2e FA attribution on muse-glimmer:

```bash
python3 scripts/serve.py models/muse-glimmer-30b-exl3-3.00bpw \
  --gpu <B70> \
  --set vllm.speculative_config=null
```

Restore ngram k=4: restart without the `--set` override.

## Test image

`192.168.1.228:5000/hal/trellis-serve:fa2-int4-m1f` — prior M1 image; rebuild wheel for Cute path.
Notes: `DESIGN-fa2-impl.md`, `DESIGN-fa-int4-r4.md`, `DIAGNOSE-WS1.md`.
