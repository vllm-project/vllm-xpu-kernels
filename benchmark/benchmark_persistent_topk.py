# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the ``_C::persistent_topk`` op.

``persistent_topk`` is a one-work-group-per-row, faithful SYCL port of NV's
persistent_topk, kept separate from ``top_k_per_row_decode`` so the two can be
compared apples-to-apples on the same decode shapes. The row length ``n``
selects the kernel path:

    top_k < n <= 8192    2048-bin (11-bit FP16) decode path
    8192 < n <= 32768    4096-bin (12-bit FP16) FilteredTopK path (top_k<=2048)
    n > 32768            256-bin (8-bit FP16) medium radix path

``--values`` sets the logit value distribution, which is what decides the
kernel's cost. The tie-at-threshold shapes (``dups`` / ``zerosP`` / ``equal``)
are the value-sensitive worst case this op exists to keep flat: a large group
of equal values competes for the last output slots.

Examples
--------
    python benchmark_persistent_topk.py
    python benchmark_persistent_topk.py --values all --check
    python benchmark_persistent_topk.py --filter repro --check
    python benchmark_persistent_topk.py --custom decode:64:102400:131072:2048
"""

import argparse
import csv
import dataclasses
import math
from typing import Optional

import torch

VALUES = ("wide", "bins256", "bins32", "bins4", "dups", "equal", "const",
          "zeros98", "zeros99.9")

BOOST = 20.0
ROW_LO, ROW_HI = -4.0, 24.0
BINS_PER_OCTAVE = 32


@dataclasses.dataclass
class Case:
    name: str
    top_k: int
    batch: int
    seq_len: int     # the clamped row length n (NV: min(lengths[row], width))
    width: int       # logits row stride (>= seq_len)

    def shape(self) -> str:
        return (f"B={self.batch} n={self.seq_len} width={self.width}")

    def path(self) -> str:
        n = self.seq_len
        if n <= self.top_k:
            return "trivial"
        if n <= 8192:
            return "decode2048"
        if n <= 32768 and self.top_k <= 2048:
            return "filtered4096"
        return "medium256"


def _d(name, top_k, batch, seq_len, width):
    return Case(name, top_k, batch, seq_len, width)


PRESETS: list[Case] = [
    # One case per kernel path, small and large batch.
    _d("decode2048-b1", 2048, 1, 6000, 8192),
    _d("decode2048-b64", 2048, 64, 6000, 8192),
    _d("filtered4096-b1", 2048, 1, 20000, 32768),
    _d("filtered4096-b64", 2048, 64, 20000, 32768),
    _d("medium-b1-50k", 2048, 1, 50000, 65536),
    _d("medium-b64-50k", 2048, 64, 50000, 65536),
    # The indexer_topk_repro worst-case shape: 102400-wide rows, b64.
    _d("repro-b64-102k", 2048, 64, 102400, 102400),
    _d("repro-b1-102k", 2048, 1, 102400, 102400),
]


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "xpu"
    device = torch.device(name)
    if device.type == "cuda":
        from vllm import _custom_ops  # noqa: F401
    elif device.type == "xpu":
        import vllm_xpu_kernels._C  # noqa: F401
    else:
        raise SystemExit(f"unsupported device: {name}")
    return device


def sync(device: torch.device) -> None:
    getattr(torch, device.type).synchronize()


def row_ends(case: Case, device: torch.device) -> torch.Tensor:
    # NV per-row window: n = min(lengths[row], width). One length per row.
    ends = torch.full((case.batch, ), case.seq_len, dtype=torch.int64,
                      device=device)
    return ends.clamp(min=0, max=case.width)


def build_logits(case: Case, values: str, ends: torch.Tensor, width: int,
                 concentration: float, device: torch.device,
                 seed: int) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    rows = ends.numel()
    logits = torch.randn(rows, width, dtype=torch.float32, device=device,
                         generator=gen)
    e = ends.to(device).unsqueeze(1)
    hot = torch.minimum(
        torch.clamp((e.to(torch.float32) * concentration).to(torch.int64),
                    min=case.top_k), e)
    pos = torch.arange(width, dtype=torch.int64, device=device).unsqueeze(0)
    prob = hot.to(torch.float32) / e.clamp(min=1).to(torch.float32)
    draw = torch.rand(rows, width, dtype=torch.float32, device=device,
                      generator=gen)
    mask = (draw < prob) & (pos < e)
    logits.add_(mask.to(logits.dtype), alpha=BOOST)
    del draw, mask

    if values.startswith("bins"):
        octaves = float(values[4:]) / BINS_PER_OCTAVE / (ROW_HI - ROW_LO)
        logits.sub_((ROW_LO + ROW_HI) / 2).mul_(octaves * math.log(2.0))
        logits.exp_().mul_(1.5)
    elif values == "dups":
        logits.mul_(2.0).round_().div_(2.0)
    elif values == "equal":
        logits.zero_()
    elif values == "const":
        logits.fill_(1.0)
    elif values.startswith("zeros"):
        keep = 1.0 - float(values[5:]) / 100.0
        draw = torch.rand(rows, width, dtype=torch.float32, device=device,
                          generator=gen)
        logits.uniform_(0.0, 1.0, generator=gen).mul_(draw < keep)
        del draw
    return logits


def make_runner(case: Case, values: str, args, device: torch.device):
    ends = row_ends(case, device)
    width = case.width
    logits = build_logits(case, values, ends, width, args.concentration,
                          device, args.seed)
    rows = logits.shape[0]
    indices = torch.empty((rows, case.top_k), dtype=torch.int32,
                          device=device)
    lengths = ends.to(torch.int32)
    # Cooperative-path scratch: numGroups * kStateInts int32, numGroups <=
    # device XeCores. A generous fixed buffer covers any device.
    workspace = torch.zeros(256 * (2 + 3 * 256), dtype=torch.int32,
                            device=device)
    max_seq_len = width

    def run() -> None:
        torch.ops._C.persistent_topk(logits, lengths, indices, workspace,
                                     case.top_k, max_seq_len)

    return run, logits, indices, ends


def check(case: Case, logits: torch.Tensor, indices: torch.Tensor,
          ends: torch.Tensor, max_rows: int) -> int:
    """Rows whose selected values differ from a CPU top-k. Tie tolerant.

    The reference runs on the CPU: torch.topk/sort on some XPU stacks returns
    a wrong set. Comparison is on the sorted *values*, not the indices: the
    output is an unordered set and exact ties may pick any equal element.

    A non-zero count on the tie-saturated shapes (``dups`` and the ``repro``
    presets, where thousands of near-equal or equal winners land in a single
    fp16 coarse bin) is expected, not a regression: these single-pass
    histogram paths buffer a fixed number of candidates per coarse bin
    (``MAX_BUFFERED_ITEMS`` = 4096), and a bin holding more than that drops the
    overflow, so a boundary element may be replaced by a slightly smaller one.
    This is the path's design boundary and matches NV's persistent_topk. The
    well-spread shapes (``wide`` with spread winners, ``binsN``, ``zerosP``)
    report zero.
    """
    rows = logits.shape[0]
    pick = torch.linspace(0, rows - 1, min(rows, max_rows)).long().unique()
    cpu_logits = logits[pick].cpu()
    cpu_idx = indices[pick].cpu().long()
    cpu_ends = ends.cpu()
    bad = 0
    for j, r in enumerate(pick.tolist()):
        n = int(cpu_ends[r])
        row = cpu_logits[j, :n]
        k = min(case.top_k, n)
        got_idx = cpu_idx[j, :k]
        if k > 0 and ((got_idx < 0).any() or (got_idx >= n).any()):
            bad += 1
            continue
        want = torch.topk(row, k).values.sort().values \
                if k else row.new_empty(0)
        got = row[got_idx].sort().values if k else row.new_empty(0)
        if got_idx.unique().numel() != k or not torch.equal(got, want):
            bad += 1
    return bad


def bench(run, device: torch.device, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        run()
    sync(device)
    event_type = getattr(torch, device.type).Event
    starts = [event_type(enable_timing=True) for _ in range(iters)]
    ends = [event_type(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        run()
        ends[i].record()
    sync(device)
    return sum(s.elapsed_time(e) for s, e in zip(starts, ends)) * 1e3 / iters


def parse_custom(spec: str) -> Case:
    parts = spec.split(":")
    if parts[0] == "decode" and len(parts) == 5:
        b, kv, w, k = map(int, parts[1:])
        return _d(f"custom-b{b}-{kv}-k{k}", k, b, kv, w)
    raise SystemExit(f"bad --custom spec: {spec}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter", action="append", default=[],
                    help="run presets whose name contains this substring; "
                    "repeatable")
    ap.add_argument("--custom", action="append", default=[],
                    help="decode:BATCH:S_KV:WIDTH:TOP_K; repeatable, "
                    "replaces the presets")
    ap.add_argument("--values", choices=VALUES + ("all", ), default="wide")
    ap.add_argument("--concentration", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup-iters", type=int, default=10)
    ap.add_argument("--num-iters", type=int, default=100)
    ap.add_argument("--check", action="store_true",
                    help="also verify sampled rows against a CPU top-k")
    ap.add_argument("--check-rows", type=int, default=64)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--device", default="auto",
                    choices=("auto", "xpu", "cuda"))
    return ap.parse_args()


def select(args) -> list[Case]:
    if args.custom:
        return [parse_custom(s) for s in args.custom]
    cases = PRESETS
    if args.filter:
        cases = [c for c in cases if any(f in c.name for f in args.filter)]
    return cases


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    cases = select(args)
    if args.list:
        for c in cases:
            print(f"{c.name:<22}k={c.top_k:<6}{c.shape():<40}{c.path()}")
        return
    device = resolve_device(args.device)
    values_list = VALUES if args.values == "all" else (args.values, )

    header = (f"{'case':<22}{'top_k':>6}  {'shape':<38}{'path':<13}"
              f"{'values':<11}{'us':>10}{'GB/s':>9}")
    if args.check:
        header += f"{'bad rows':>10}"
    print(f"device={device.type} concentration={args.concentration} "
          f"warmup={args.warmup_iters} iters={args.num_iters}")
    print(header)

    writer: Optional[csv.writer] = None
    fh = None
    if args.csv:
        fh = open(args.csv, "w", newline="")  # noqa: SIM115
        writer = csv.writer(fh)
        writer.writerow(["case", "top_k", "shape", "path", "values", "us",
                         "GBps", "bad_rows"])
    try:
        for case_idx, case in enumerate(cases):
            if case_idx:
                sync(device)
            for values in values_list:
                run, logits, indices, ends = make_runner(case, values, args,
                                                         device)
                us = bench(run, device, args.warmup_iters, args.num_iters)
                scanned = float(ends.clamp(min=0).sum())
                gbps = ((scanned + logits.shape[0] * case.top_k) * 4
                        / us / 1e3)
                line = (f"{case.name:<22}{case.top_k:>6}  "
                        f"{case.shape():<38}{case.path():<13}{values:<11}"
                        f"{us:>10.1f}{gbps:>9.1f}")
                bad = ""
                if args.check:
                    bad = check(case, logits, indices, ends, args.check_rows)
                    line += f"{bad:>10}"
                print(line, flush=True)
                if writer:
                    writer.writerow([case.name, case.top_k, case.shape(),
                                     case.path(), values, f"{us:.1f}",
                                     f"{gbps:.1f}", bad])
                del run, logits, indices
                getattr(torch, device.type).empty_cache()
    finally:
        if fh:
            fh.close()


if __name__ == "__main__":
    main()
