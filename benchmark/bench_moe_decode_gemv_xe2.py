"""Reproducible B70 (Xe2) microbenchmark for MoE NVFP4/MXFP4 decode GEMV.

Reports warm L2, random experts per call, and L2-flushed (64 MiB scrub) medians
across both single-row (8x1) and stacked-row (2x4, 1x8) routing patterns.
"""
import argparse
import os
import time
import torch

import vllm_xpu_kernels._xpu_C  # noqa: F401
from vllm_xpu_kernels.fused_moe_interface import cutlass_grouped_gemm_xe2


def make_routing(E: int, pattern: list[int], rng: torch.Generator):
    rows = torch.zeros(E, dtype=torch.int32)
    idx = torch.randperm(E, generator=rng)[:len(pattern)]
    for e, c in zip(idx.tolist(), pattern):
        rows[e] = c
    return rows


def bench_one(fmt: str, E: int, N: int, K: int, pattern: list[int],
              mode: str, iters: int = 80, warmup: int = 20, repeats: int = 3):
    device = torch.device("xpu")
    total_rows = sum(pattern)
    A = (torch.randn((total_rows, K), dtype=torch.bfloat16, device=device) *
         0.25).contiguous()
    D = torch.empty((total_rows, N), dtype=torch.bfloat16, device=device)
    b_raw = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8,
                          device=device)
    if fmt == "nvfp4":
        B = b_raw
        S = (torch.rand((E, N, K // 16), device=device) * 1.5 + 0.125).to(
            torch.float8_e4m3fn)
    else:
        B = b_raw.view(torch.float4_e2m1fn_x2)
        S = torch.randint(123, 130, (E, N, K // 32), dtype=torch.uint8,
                          device=device)

    rng = torch.Generator().manual_seed(42)
    routes = [make_routing(E, pattern, rng).to(device) for _ in range(32)]
    # 64 MiB L2 flush buffer (B70 L2 is 24 MiB)
    flush_buf = (torch.empty(16 * 1024 * 1024, dtype=torch.int32,
                             device=device) if mode == "flushed" else None)

    def step(i: int):
        r = routes[0] if mode == "warm" else routes[i % len(routes)]
        cutlass_grouped_gemm_xe2(A, B, S, None, D, r, N, K, E)

    for i in range(warmup):
        step(i)
    torch.xpu.synchronize()

    samples = []
    for _ in range(repeats):
        if mode == "flushed":
            # Measure flush + kernel minus flush alone
            t_k = 0.0
            for i in range(iters):
                flush_buf.add_(1)
                torch.xpu.synchronize()
                t0 = time.perf_counter()
                step(i)
                torch.xpu.synchronize()
                t_k += time.perf_counter() - t0
            samples.append(t_k * 1e6 / iters)
        else:
            t0 = time.perf_counter()
            for i in range(iters):
                step(i)
            torch.xpu.synchronize()
            samples.append((time.perf_counter() - t0) * 1e6 / iters)
    samples.sort()
    return samples[len(samples) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", nargs="+", default=["mxfp4", "nvfp4"])
    ap.add_argument("--modes", nargs="+", default=["warm", "random", "flushed"])
    args = ap.parse_args()

    print(f"Device: {torch.xpu.get_device_name(0)}")
    wa = torch.randn((1024, 1024), dtype=torch.bfloat16, device="xpu")
    for _ in range(50):
        _ = wa @ wa
    torch.xpu.synchronize()
    del wa

    shapes = [(128, 2304, 2304, "w13"), (128, 2304, 1152, "w2")]
    patterns = [([1] * 8, "8x1"), ([4, 4], "2x4"), ([8], "1x8")]

    for fmt in args.formats:
        print(f"\n=== {fmt.upper()} ===")
        print(f"{'shape':<6} {'route':<5} {'mode':<8} {'GEMV us':>9} {'CUTLASS us':>11} {'speedup':>8}")
        for E, N, K, tag in shapes:
            for pat, ptag in patterns:
                for mode in args.modes:
                    os.environ["VLLM_XPU_MOE_DECODE_GEMV"] = "1"
                    t_gemv = bench_one(fmt, E, N, K, pat, mode)
                    os.environ["VLLM_XPU_MOE_DECODE_GEMV"] = "0"
                    t_cut = bench_one(fmt, E, N, K, pat, mode)
                    print(f"{tag:<6} {ptag:<5} {mode:<8} {t_gemv:9.1f} {t_cut:11.1f} {t_cut / t_gemv:7.2f}x")


if __name__ == "__main__":
    main()
