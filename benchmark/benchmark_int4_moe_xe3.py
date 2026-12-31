# SPDX-License-Identifier: Apache-2.0
"""Compare Xe3P INT4 MoE precision modes on identical inputs and routes.

Run with the installed wheel. Times include dispatch and synchronization
amortized across repetitions. The projection measurements exclude activation
quantization. The full MoE measurement includes routing, quantization, both
GEMMs, activation and gather. Weight prepacking is outside the timed region.
"""
import argparse
import csv
import os
import statistics
import sys
import time
from unittest.mock import patch

import torch

from vllm_xpu_kernels.fused_moe_interface import (
    INT4_USE_FP8_ENV, XpuFusedMoe, _quant_int4_fp8_activation)

# Hidden size, intermediate size and activation. All use 128 experts and top-8.
SHAPES = {
    "Gemma-4-26B-A4B": (2816, 704, "gelu_tanh"),
    "Qwen3-30B-A3B": (2048, 768, "silu"),
    "GLM-4.5-Air": (4096, 1408, "silu"),
}
EXPERTS, TOPK = 128, 8


def checkpoint(n, k):
    w = torch.randint(256, (EXPERTS, n, k // 2), dtype=torch.uint8,
                      device="xpu")
    s = torch.rand(EXPERTS, n, k // 32, dtype=torch.bfloat16, device="xpu")
    return w, s / 128


def layers(h, inter, activation):
    w, s = checkpoint(2 * inter, h)
    v, t = checkpoint(h, inter)
    result = {}
    for mode, flag in (("w4a16", "0"), ("w4a8", "1")):
        with patch.dict(os.environ, {INT4_USE_FP8_ENV: flag}):
            moe = XpuFusedMoe(w.clone(), s.clone(), None, v.clone(), t.clone(),
                              None, TOPK, activation, EXPERTS)
            moe.prepack_weights()
            assert moe.b_prepacked == (flag == "1")
            result[mode] = moe
    return result


def routes(tokens, skew):
    ids = torch.arange(tokens * TOPK).view(tokens, TOPK) % EXPERTS
    if skew:
        # Four hot experts in every request, four more from the remainder.
        ids[:, :4] = torch.arange(4)
        rest = torch.arange(tokens * 4).view(tokens, 4)
        ids[:, 4:] = 4 + rest % (EXPERTS - 4)
    counts = torch.bincount(ids.flatten(), minlength=EXPERTS)
    return ids.int().xpu(), counts.int().xpu()


def operations(moe, x, weights, ids, counts, a, act):
    tokens, h = x.shape
    out = torch.empty_like(x)
    first = x.new_empty(tokens * TOPK, 2 * moe.inter_size)
    second = x.new_empty(tokens * TOPK, h)
    sa = sb = None
    if moe.b_prepacked:
        a, sa = _quant_int4_fp8_activation(a)
        act, sb = _quant_int4_fp8_activation(act)
    return {
        "w13": lambda: moe.forward_gemm_l1(first, a, counts, tokens, sa),
        "w2": lambda: moe.forward_gemm_l2(second, act, counts, tokens, sb),
        "moe": lambda: moe.apply(out, x, weights, ids),
    }


def measure(ops, stage, tokens, samples):
    times = {mode: [] for mode in ops}
    reps = 10 if tokens <= 8 else 1
    for op in ops.values():
        for _ in range(3):
            op[stage]()
    torch.xpu.synchronize()
    for i in range(samples):
        # Alternate order to reduce bias from clock and temperature changes.
        for mode in (ops if i % 2 == 0 else reversed(ops)):
            run = ops[mode][stage]
            start = time.perf_counter()
            for _ in range(reps):
                run()
            torch.xpu.synchronize()
            times[mode].append((time.perf_counter() - start) * 1000 / reps)
    return times


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--tokens", type=int, nargs="+",
                        default=[1, 8, 32, 128, 512, 2048, 4096])
    parser.add_argument("--models", nargs="+", choices=SHAPES,
                        default=list(SHAPES))
    args = parser.parse_args()
    if args.samples < 1 or min(args.tokens) < 1:
        parser.error("samples and tokens must be positive")
    torch.manual_seed(92)
    writer = csv.writer(sys.stdout)
    writer.writerow(["model", "tokens", "routing", "stage", "w4a16_ms",
                     "w4a8_ms", "speedup", "w4a16_samples", "w4a8_samples"])
    for name in args.models:
        h, inter, activation = SHAPES[name]
        pair = layers(h, inter, activation)
        for tokens in args.tokens:
            x = torch.randn(tokens, h, dtype=torch.bfloat16, device="xpu")
            weights = torch.full((tokens, TOPK), 1 / TOPK, device="xpu")
            a = x.repeat_interleave(TOPK, dim=0)
            act = torch.randn(tokens * TOPK, inter, dtype=x.dtype, device="xpu")
            for routing in ("balanced", "skewed"):
                ids, counts = routes(tokens, routing == "skewed")
                ops = {
                    mode: operations(moe, x, weights, ids, counts, a, act)
                    for mode, moe in pair.items()
                }
                for stage in ("w13", "w2", "moe"):
                    times = measure(ops, stage, tokens, args.samples)
                    base = statistics.median(times["w4a16"])
                    fp8 = statistics.median(times["w4a8"])
                    writer.writerow([name, tokens, routing, stage, base, fp8,
                                     base / fp8, times["w4a16"], times["w4a8"]])
                    sys.stdout.flush()
                del ops
        del pair


if __name__ == "__main__":
    main()
