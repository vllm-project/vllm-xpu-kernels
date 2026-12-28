#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark the DSA top-k ops (``_C::dsa_topk_ragged/paged/sparse``) on XPU.

Commands (one kernel each):
  prefill : torch.ops._C.dsa_topk_ragged  fp32 logits, per --max-logits-mb row
            chunk, causal end-aligned row windows over the compressed pool
  decode  : torch.ops._C.dsa_topk_paged   fp32 logits [batch*q, pool]; with a
            page table (--page-size > 0) or raw indices (--page-size 0)
  cand    : torch.ops._C.dsa_topk_sparse  bf16 logits [batch*q, cand-blocks *
            cand-block-size] + block table (row width must be <= 16384)
  all     : run every built-in / JSON config

Without shape options the built-in config table (DeepSeek-V4.1-Flash CSA2, TP8)
filtered by the command is used; --config FILE replaces that table; giving any
of --batch/--q/--seq-len/--ratio/--pool runs a single config.

Examples:
    python benchmark_dsa_topk.py prefill
    python benchmark_dsa_topk.py decode --graph-repeat 10
    python benchmark_dsa_topk.py cand --batch 8 --q 4 --seq-len 131072 --ratio 1
    python benchmark_dsa_topk.py all --graph-repeat 10 --output topk.json
    python benchmark_dsa_topk.py all --config my_configs.json --check

Two timers (--timer):
  event    (default) XPU event elapsed time divided by the measured calls (loop,
           or loop * graph_repeat in Graph mode): includes graph replay
           overhead and gaps between kernels, i.e. what a model step sees.
  profiler eager calls under torch.profiler, XPU time only (no CPU time), read
           like the _C::dsa_topk_* row of prof.key_averages():
             xpu avg   = XPU total of the op / # of calls of the op (all device
                         kernels the op launches, e.g. capture + fallback)
             calls/req = op calls per benchmark call (prefill splits a request
                         batch into --max-logits-mb row chunks)
             per req   = xpu avg * calls/req
           The right timer to compare kernel changes: 5-15 us kernels are not
           diluted by the ~3 us replay / launch overhead. --breakdown lists
           XPU time per kernel name.

    python benchmark_dsa_topk.py prefill --timer profiler --breakdown
    python benchmark_dsa_topk.py all --timer profiler --output prof.json

Cold cache rotates input sets larger than the configured L2; warm reuses one
set.
Byte model: valid logits read (4 B fp32 / 2 B bf16 per element) + indices
written (4 B * top_k per row). No FLOP model.
"""

from __future__ import annotations  # `X | None` annotations on Python 3.9

import argparse
import contextlib
import json
import math
import os
import sys
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import torch

DEVICE = "xpu"
L2_CACHE_MIB = 40
MODES = ("prefill", "decode", "cand")
OP_NAME = {
    "prefill": "dsa_topk_ragged",
    "decode": "dsa_topk_paged",
    "cand": "dsa_topk_sparse",
}

# (mode, batch, q, seq_len, ratio); pool = ceil(seq_len / ratio)
BUILTIN = [
    ("prefill", 1, 2458, 16384, 2),
    ("prefill", 1, 19661, 131072, 2),
    ("prefill", 8, 2458, 16384, 2),
    ("prefill", 8, 19661, 131072, 2),
    ("decode", 1, 1, 16384, 2),
    ("decode", 1, 4, 16384, 2),
    ("decode", 8, 1, 16384, 2),
    ("decode", 8, 4, 16384, 2),
    ("decode", 1, 1, 16384, 1),
    ("cand", 1, 1, 16384, 1),
    ("decode", 1, 4, 16384, 1),
    ("cand", 1, 4, 16384, 1),
    ("decode", 8, 1, 16384, 1),
    ("cand", 8, 1, 16384, 1),
    ("decode", 8, 4, 16384, 1),
    ("cand", 8, 4, 16384, 1),
    ("decode", 1, 1, 131072, 2),
    ("decode", 1, 4, 131072, 2),
    ("decode", 8, 1, 131072, 2),
    ("decode", 8, 4, 131072, 2),
    ("decode", 1, 1, 131072, 1),
    ("cand", 1, 1, 131072, 1),
    ("decode", 1, 4, 131072, 1),
    ("cand", 1, 4, 131072, 1),
    ("decode", 8, 1, 131072, 1),
    ("cand", 8, 1, 131072, 1),
    ("decode", 8, 4, 131072, 1),
    ("cand", 8, 4, 131072, 1),
]

REQUIRED = ("mode", "batch", "q", "seq_len", "ratio")
OPTIONAL = (
    "warmup",
    "loop",
    "pool",
    "graph",
    "graph_repeat",
    "cache",
    "l2_cache_mib",
)
INT_FIELDS = (
    "batch",
    "q",
    "seq_len",
    "ratio",
    "warmup",
    "loop",
    "pool",
    "graph_repeat",
    "l2_cache_mib",
)
ZERO_OK = ("warmup", "pool")
SHAPE_ARGS = ("batch", "q", "seq_len", "ratio", "pool")


@dataclass(frozen=True)
class Config:
    mode: str
    batch: int
    q: int
    seq_len: int
    ratio: int
    warmup: int = 30
    loop: int = 30
    pool: int = 0
    graph: bool = True
    graph_repeat: int = 1
    cache: str = "cold"
    l2_cache_mib: int = L2_CACHE_MIB

    @property
    def pool_len(self) -> int:
        return self.pool or -(-self.seq_len // self.ratio)


@dataclass
class Workload:
    make: Callable[[], Callable[[], object]]  # builds one input set -> op call
    set_bytes: int
    bytes: float
    check: Callable[[], None] | None = None
    notes: list = field(default_factory=list)


# ----------------------------------------------------------------------------
# CLI / configs
# ----------------------------------------------------------------------------
def validate(values, source: str, defaults: dict) -> Config:
    if not isinstance(values, dict):
        raise ValueError(f"{source}: expected an object")
    missing = set(REQUIRED) - values.keys()
    extra = values.keys() - (set(REQUIRED) | set(OPTIONAL))
    if missing or extra:
        raise ValueError(
            f"{source}: missing {sorted(missing)}, unknown {sorted(extra)}"
        )
    r = {**defaults, **values}
    for name in INT_FIELDS:
        lo = 0 if name in ZERO_OK else 1
        if type(r[name]) is not int or r[name] < lo:
            raise ValueError(
                f"{source}: {name} must be an integer >= {lo}, got {r[name]!r}"
            )
    if r["mode"] not in MODES:
        raise ValueError(f"{source}: mode must be one of {list(MODES)}")
    if type(r["graph"]) is not bool:
        raise ValueError(f"{source}: graph must be a boolean")
    if r["cache"] not in ("cold", "warm"):
        raise ValueError(f"{source}: cache must be 'cold' or 'warm'")
    if r["q"] > r["seq_len"]:
        raise ValueError(f"{source}: q must be <= seq_len")
    return Config(**r)


def parse(argv=None):
    p = argparse.ArgumentParser(
        description="XPU DSA top-k (dsa_topk_*) benchmark",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "command",
        choices=(*MODES, "all"),
        help="prefill=dsa_topk_ragged, decode=dsa_topk_paged, "
        "cand=dsa_topk_sparse, all=every config",
    )
    w = p.add_argument_group("single workload (overrides the config table)")
    w.add_argument("--batch", type=int, help="requests B (default 1)")
    w.add_argument("--q", type=int, help="queries per request (default 1)")
    w.add_argument(
        "--seq-len", type=int, help="full KV length L (default 16384)"
    )
    w.add_argument("--ratio", type=int, help="KV compress ratio (default 2)")
    w.add_argument(
        "--pool", type=int, help="compressed pool length (0 = ceil(L/ratio))"
    )
    t = p.add_argument_group("timing")
    t.add_argument("--warmup", type=int, default=30)
    t.add_argument("--loop", type=int, default=30)
    t.add_argument(
        "--graph",
        "--xpu-graph",
        dest="graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="XPU Graph replay (--no-graph = eager)",
    )
    t.add_argument(
        "--graph-repeat",
        type=int,
        default=1,
        help="op calls captured per graph replay",
    )
    t.add_argument("--cache", choices=("cold", "warm"), default="cold")
    t.add_argument("--l2-cache-mib", type=int, default=L2_CACHE_MIB)
    t.add_argument(
        "--timer",
        choices=("event", "profiler"),
        default="event",
        help="event: XPU events (graph or eager); profiler: eager "
        "calls, XPU kernel time from torch.profiler",
    )
    t.add_argument(
        "--breakdown",
        action="store_true",
        help="profiler: XPU time per kernel name per op call",
    )
    t.add_argument(
        "--table",
        action="store_true",
        help="profiler: also print prof.key_averages()",
    )
    t.add_argument(
        "--show-profiler-log",
        action="store_true",
        help="profiler: do not mute the native profiler start/stop "
        "lines on stderr",
    )
    o = p.add_argument_group("op options")
    o.add_argument("--top-k", type=int, default=512)
    o.add_argument(
        "--max-logits-mb",
        type=int,
        default=512,
        help="prefill: logits row-chunk budget",
    )
    o.add_argument(
        "--page-size",
        type=int,
        default=64,
        help="decode: page size of the page table (power of 2; "
        "0 = raw indices)",
    )
    o.add_argument("--cand-blocks", type=int, default=2048)
    o.add_argument("--cand-block-size", type=int, default=8)
    p.add_argument(
        "--config",
        type=Path,
        help="JSON array of configs (filtered by command)",
    )
    p.add_argument("--output", type=Path, help="write results as JSON")
    p.add_argument(
        "--check",
        action="store_true",
        help="verify the first input set against a CPU top-k before timing",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    if args.timer == "profiler":
        args.graph = False  # the profiler needs eager calls
    defaults = {k: getattr(args, k) for k in OPTIONAL if k != "pool"}
    defaults["pool"] = 0
    try:
        if any(getattr(args, k) is not None for k in SHAPE_ARGS):
            if args.command == "all":
                raise ValueError(
                    "single-config shape options need prefill/decode/cand"
                )
            one = dict(
                mode=args.command,
                batch=args.batch or 1,
                q=args.q or 1,
                seq_len=args.seq_len or 16384,
                ratio=args.ratio or 2,
                pool=args.pool or 0,
            )
            configs = [validate(one, "CLI", defaults)]
        else:
            if args.config is not None:
                entries = json.loads(
                    args.config.read_text(encoding="utf-8-sig")
                )
                if not isinstance(entries, list) or not entries:
                    raise ValueError("config must be a nonempty JSON array")
            else:
                entries = [dict(zip(REQUIRED, row)) for row in BUILTIN]
            if args.timer == "profiler":  # eager only: drop graph fields
                entries = [
                    {
                        k: v
                        for k, v in e.items()
                        if k not in ("graph", "graph_repeat")
                    }
                    if isinstance(e, dict)
                    else e
                    for e in entries
                ]
            configs = [
                validate(e, f"config[{i}]", defaults)
                for i, e in enumerate(entries)
            ]
            if args.command != "all":
                configs = [c for c in configs if c.mode == args.command]
            if not configs:
                raise ValueError(f"no configs for command {args.command!r}")
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    return args, configs


# ----------------------------------------------------------------------------
# timing harness
# ----------------------------------------------------------------------------
def set_plan(c: Config, set_bytes: int) -> tuple[int, int]:
    """(input sets, graphs)."""
    if c.cache == "warm":
        return 1, 1 if c.graph else 0
    l2 = c.l2_cache_mib * 1024**2
    count = l2 // max(1, set_bytes) + 1
    if not c.graph:
        return count, 0
    aligned = -(-count // c.graph_repeat) * c.graph_repeat
    if aligned * set_bytes <= max(2 * l2, count * set_bytes):
        count = aligned
    return count, count // math.gcd(count, c.graph_repeat)


def time_calls(c: Config, fns: list, graph_count: int) -> float:
    """Mean ms per op call."""
    n = len(fns)
    start, end = (
        torch.xpu.Event(enable_timing=True),
        torch.xpu.Event(enable_timing=True),
    )
    start.record()
    end.record()
    graphs = []
    if c.graph:
        s = torch.xpu.Stream()
        s.wait_stream(torch.xpu.current_stream())
        with torch.xpu.stream(s):
            for _ in range(3):
                fns[0]()
        torch.xpu.current_stream().wait_stream(s)
        for phase in range(graph_count):
            g = torch.xpu.XPUGraph()
            with torch.xpu.graph(
                g, stream=s, pool=graphs[0].pool() if graphs else None
            ):
                for i in range(c.graph_repeat):
                    fns[(phase * c.graph_repeat + i) % n]()
            graphs.append(g)
        for g in graphs:
            g.replay()
        for i in range(c.warmup):
            graphs[i % graph_count].replay()
        seq = [
            graphs[(c.warmup + i) % graph_count].replay for i in range(c.loop)
        ]
    else:
        if c.cache == "cold":
            for fn in fns:
                fn()
        for i in range(c.warmup):
            fns[i % n]()
        seq = [fns[(c.warmup + i) % n] for i in range(c.loop)]
    torch.xpu.synchronize()
    start.record()
    for fn in seq:
        fn()
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end) / (c.loop * (c.graph_repeat if c.graph else 1))
    if not math.isfinite(ms) or ms <= 0:
        raise RuntimeError(f"invalid xpu event latency: {ms!r} ms")
    return ms


# ----------------------------------------------------------------------------
# profiler timer: eager calls, XPU kernel time only
# ----------------------------------------------------------------------------
@contextlib.contextmanager
def quiet_native_stderr(enabled: bool = True):
    """Mute native (C++) writes to fd 2 while active, e.g. the XPU profiler
    backend's 'USDT ... profiler_start/stop' lines (not controlled by
    KINETO_LOG_LEVEL). fd 2 is restored afterwards, so errors still show."""
    if not enabled:
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def profile_calls(
    c: Config, fns: list, op_key: str, table: bool, quiet: bool
) -> dict:
    """Eager warmup, then c.loop eager benchmark calls under the profiler.
    Returns XPU-only stats per op call from key_averages()."""
    from torch.profiler import ProfilerActivity, profile

    n = len(fns)
    if c.cache == "cold":
        for fn in fns:
            fn()
    for i in range(c.warmup):
        fns[i % n]()
    torch.xpu.synchronize()
    activities = [ProfilerActivity.CPU, ProfilerActivity.XPU]
    with quiet_native_stderr(quiet), profile(activities=activities) as prof:
        for i in range(c.loop):
            fns[(c.warmup + i) % n]()
        torch.xpu.synchronize()

    avgs = prof.key_averages()
    if table:
        print(avgs.table(sort_by="self_xpu_time_total", row_limit=12))
    op = next((a for a in avgs if a.key == op_key), None)
    if op is None or op.count == 0:
        raise RuntimeError(f"profiler recorded no {op_key} calls")
    xpu_total = op.device_time_total  # every kernel launched inside the op
    if xpu_total <= 0:
        raise RuntimeError(f"profiler recorded no XPU time under {op_key}")
    calls = op.count
    xpu = torch.autograd.DeviceType.XPU
    kernels = {a.key: a for a in avgs if a.device_type == xpu}
    return dict(
        xpu_avg_us=xpu_total / calls,
        op_calls=calls,
        op_calls_per_req=calls / c.loop,
        breakdown={
            k: dict(
                us_per_op=a.device_time_total / calls,
                count_per_op=a.count / calls,
                us_per_kernel=a.device_time_total / a.count,
            )
            for k, a in sorted(
                kernels.items(), key=lambda kv: -kv[1].device_time_total
            )
        },
    )


# ----------------------------------------------------------------------------
# correctness helper (CPU reference; XPU torch.topk is not trusted)
# ----------------------------------------------------------------------------
def check_rows(
    vals: torch.Tensor,
    lens: torch.Tensor,
    cols: torch.Tensor,
    k: int,
    max_rows: int = 16,
):
    """vals [R, W] float CPU, lens [R], cols [R, k] raw column indices
    (-1 = empty)."""
    rows = vals.shape[0]
    pick = sorted(
        set(torch.linspace(0, rows - 1, min(rows, max_rows)).long().tolist())
    )
    for r in pick:
        n = int(lens[r])
        cnt = min(k, n)
        idx = cols[r, :cnt]
        assert torch.all((idx >= 0) & (idx < n)), f"row {r}: index out of range"
        assert idx.unique().numel() == cnt, f"row {r}: duplicate index"
        assert torch.all(cols[r, cnt:] == -1), f"row {r}: tail not -1"
        if cnt:
            got = vals[r, :n][idx].sort(descending=True).values
            want = vals[r, :n].topk(cnt).values
            torch.testing.assert_close(got, want, rtol=0, atol=0)


# ----------------------------------------------------------------------------
# workloads
# ----------------------------------------------------------------------------
def row_lens(c: Config) -> torch.Tensor:
    """Causal end-aligned compressed length visible to each of the B*Q rows."""
    pos = torch.arange(c.q, dtype=torch.int64)
    lens = ((c.seq_len - c.q + 1 + pos) // c.ratio).clamp_(0, c.pool_len)
    return lens.repeat(c.batch).to(torch.int32)


def build_prefill(c: Config, args) -> Workload:
    K, pool, rows = args.top_k, c.pool_len, c.batch * c.q
    lens_cpu = row_lens(c)
    lens = lens_cpu.to(DEVICE)
    max_rows = max(1, (args.max_logits_mb * 2**20 // 4) // pool)
    chunks = [
        (b * c.q + s, b * c.q + min(c.q, s + max_rows))
        for b in range(c.batch)
        for s in range(0, c.q, max_rows)
    ]
    n_max = max(e - s for s, e in chunks)
    out = torch.full((rows, K), -1, dtype=torch.int32, device=DEVICE)
    zeros = torch.zeros(n_max, dtype=torch.int32, device=DEVICE)
    state = {}

    def make():
        lg = torch.rand((n_max, pool), device=DEVICE, dtype=torch.float32)
        state.setdefault("lg", lg)

        def call():
            for s, e in chunks:
                n = e - s
                # row_starts=None (window starts at col 0),
                # out_offsets=0 -> raw cols
                torch.ops._C.dsa_topk_ragged(
                    lg[:n], lens[s:e], out[s:e], zeros[:n], None
                )

        return call

    def check():
        lg = state[
            "lg"
        ].cpu()  # snapshot before the call (op may modify scores)
        s, e = chunks[0]
        torch.ops._C.dsa_topk_ragged(
            state["lg"][: e - s], lens[s:e], out[s:e], zeros[: e - s], None
        )
        torch.xpu.synchronize()
        check_rows(lg[: e - s], lens_cpu[s:e], out[s:e].cpu().long(), K)

    return Workload(
        make,
        n_max * pool * 4,
        int(lens_cpu.sum()) * 4 + rows * K * 4,
        check,
        notes=[f"{len(chunks)} dsa_topk_ragged calls per op call"],
    )


def build_decode(c: Config, args) -> Workload:
    K, pool, rows = args.top_k, c.pool_len, c.batch * c.q
    ps = args.page_size
    lens_cpu = row_lens(c)
    lens = lens_cpu.to(DEVICE)
    out = torch.full((rows, K), -1, dtype=torch.int32, device=DEVICE)
    pt = None
    if ps:
        n_pages = -(-pool // ps)
        pt_cpu = torch.stack(
            [torch.randperm(n_pages, dtype=torch.int32) for _ in range(c.batch)]
        ).repeat_interleave(c.q, 0)
        pt = pt_cpu.to(DEVICE)
    state = {}

    def make():
        lg = torch.rand((rows, pool), device=DEVICE, dtype=torch.float32)
        state.setdefault("lg", lg)
        return lambda: torch.ops._C.dsa_topk_paged(
            lg, lens, pt, out, max(ps, 1), None
        )

    def check():
        torch.ops._C.dsa_topk_paged(
            state["lg"], lens, pt, out, max(ps, 1), None
        )
        torch.xpu.synchronize()
        sel = out.cpu().long()
        if ps:  # slot = pt[r, col // ps] * ps + col % ps  ->  invert
            inv = torch.empty(n_pages, dtype=torch.long)
            for r in range(rows):
                inv[pt_cpu[r].long()] = torch.arange(n_pages)
                m = sel[r] >= 0
                v = sel[r][m]
                sel[r][m] = inv[v // ps] * ps + v % ps
        check_rows(state["lg"].cpu(), lens_cpu, sel, K)

    pt_bytes = rows * (-(-pool // ps)) * 4 if ps else 0
    return Workload(
        make,
        rows * pool * 4,
        int(lens_cpu.sum()) * 4 + rows * K * 4,
        check,
        notes=[
            f"page_size {ps}" if ps else "raw indices",
            f"page table {pt_bytes / 2**10:.0f} KiB (not in byte model)",
        ],
    )


def build_cand(c: Config, args) -> Workload:
    K, pool, rows = args.top_k, c.pool_len, c.batch * c.q
    bs, nblk = args.cand_block_size, args.cand_blocks
    width = nblk * bs
    valid = min(width, pool)
    vl_cpu = torch.full((rows,), valid, dtype=torch.int32)
    vl = vl_cpu.to(DEVICE)
    pool_blocks = -(-pool // bs)
    # each row picks nblk distinct cache blocks out of the full pool
    blk_cpu = torch.stack(
        [
            torch.randperm(pool_blocks, dtype=torch.int32)[:nblk]
            if pool_blocks >= nblk
            else torch.cat(
                [
                    torch.randperm(pool_blocks, dtype=torch.int32),
                    torch.zeros(nblk - pool_blocks, dtype=torch.int32),
                ]
            )
            for _ in range(rows)
        ]
    )
    blk = blk_cpu.to(DEVICE)
    out = torch.full((rows, K), -1, dtype=torch.int32, device=DEVICE)
    state = {}

    def make():
        lg = torch.rand((rows, width), device=DEVICE, dtype=torch.bfloat16)
        state.setdefault("lg", lg)
        return lambda: torch.ops._C.dsa_topk_sparse(lg, vl, blk, out, bs)

    def check():
        torch.ops._C.dsa_topk_sparse(state["lg"], vl, blk, out, bs)
        torch.xpu.synchronize()
        sel = out.cpu().long()
        for r in range(
            rows
        ):  # slot = blk[r, col // bs] * bs + col % bs  ->  invert
            m = sel[r] >= 0
            v = sel[r][m]
            lut = torch.full((pool_blocks,), -1, dtype=torch.long)
            lut[blk_cpu[r, : min(nblk, pool_blocks)].long()] = torch.arange(
                min(nblk, pool_blocks)
            )
            sel[r][m] = lut[v // bs] * bs + v % bs
        check_rows(state["lg"].float().cpu(), vl_cpu, sel, K)

    return Workload(
        make,
        # per-set bytes: only the logits rotate; the block table is shared by
        # every set, so counting it would shrink the cold-cache rotation
        rows * width * 2,
        rows * valid * 2 + rows * K * 4,
        check,
        notes=[f"width {width} bf16, block_size {bs}"],
    )


BUILDERS = {
    "prefill": build_prefill,
    "decode": build_decode,
    "cand": build_cand,
}


def run_one(c: Config, args) -> dict:
    work = BUILDERS[c.mode](c, args)
    count, graph_count = set_plan(c, work.set_bytes)
    fns = [work.make() for _ in range(count)]
    torch.xpu.synchronize()
    if args.check:
        work.check()
    common = dict(
        sets=count,
        set_mib=work.set_bytes / 2**20,
        notes=work.notes,
        checked=bool(args.check),
    )
    if args.timer == "event":
        sec = time_calls(c, fns, graph_count) / 1e3
        return dict(
            latency_us=sec * 1e6, effective_gbs=work.bytes / sec / 1e9, **common
        )
    # Very many kernels in one profiled window (e.g. 80 prefill chunks x 4
    # kernels x loop 50) can come back without XPU time on the op row
    # (profiler buffer limits): retry with a quarter of the loop.
    pc = c
    while True:
        try:
            res = profile_calls(
                pc,
                fns,
                f"_C::{OP_NAME[c.mode]}",
                args.table,
                quiet=not args.show_profiler_log,
            )
            break
        except RuntimeError as exc:
            if "no XPU time" not in str(exc) or pc.loop <= 1:
                raise
            pc = replace(pc, loop=max(1, pc.loop // 4), warmup=0)
    per_req = res["xpu_avg_us"] * res["op_calls_per_req"]
    res.update(
        per_req_us=per_req,
        loop_used=pc.loop,
        effective_gbs=work.bytes / (per_req * 1e-6) / 1e9,
        **common,
    )
    return res


def main(argv=None) -> int:
    args, configs = parse(argv)
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        print("error: XPU is unavailable", file=sys.stderr)
        return 1
    if any(c.graph for c in configs) and not hasattr(torch.xpu, "XPUGraph"):
        print(
            "error: graph mode requires torch.xpu.XPUGraph (use --no-graph)",
            file=sys.stderr,
        )
        return 1
    import vllm_xpu_kernels._C  # noqa: F401  registers torch.ops._C

    for m in {c.mode for c in configs}:
        if not hasattr(torch.ops._C, OP_NAME[m]):
            print(
                f"error: torch.ops._C.{OP_NAME[m]} not found; "
                "rebuild vllm-xpu-kernels",
                file=sys.stderr,
            )
            return 1
    torch.manual_seed(args.seed)
    print(
        f"PyTorch: {torch.__version__} | Device: {torch.xpu.get_device_name()}"
    )
    print(
        f"Ops: prefill={OP_NAME['prefill']} decode={OP_NAME['decode']} "
        f"cand={OP_NAME['cand']} | top_k={args.top_k} "
        f"page_size={args.page_size} "
        f"cand={args.cand_blocks}x{args.cand_block_size}"
    )
    head = (
        f"{'cfg':>3} {'mode':>7} {'B':>3} {'Q':>6} {'L':>7} {'ratio':>5} "
        f"{'pool':>7} "
    )
    if args.timer == "event":
        print(
            "Latency: XPU event average per op call (setup/capture/warmup "
            "excluded); GB/s is a modelled logical byte count"
        )
        print(
            head + f"{'latency(us)':>12} {'effective(GB/s)':>15} {'graph':>5} "
            f"{'repeat':>6} {'cache':>5} {'sets':>5} {'set(MiB)':>9} "
            f"{'check':>5}",
            flush=True,
        )
    else:
        print(
            "Profiler: eager calls, XPU time only (no CPU time). xpu avg = XPU "
            "total / # of calls of _C::<op>; per req = xpu avg * calls/req; "
            "GB/s uses per req"
        )
        print(
            head + f"{'xpu avg(us)':>12} {'op calls':>9} {'calls/req':>9} "
            f"{'per req(us)':>12} {'effective(GB/s)':>15} {'cache':>5} "
            f"{'sets':>5} {'check':>5}",
            flush=True,
        )
    results, status = [], 0
    for i, c in enumerate(configs):
        try:
            res = run_one(c, args)
        except Exception as exc:  # noqa: BLE001
            if args.verbose:
                traceback.print_exc()
            text = str(exc).strip()
            res = dict(
                latency_us=None,
                error=(
                    text.splitlines()[0][:200] if text else type(exc).__name__
                ),
                notes=[],
            )
            status = 1
        finally:
            torch.xpu.empty_cache()
        pre = (
            f"{i:3d} {c.mode:>7} {c.batch:3d} {c.q:6d} {c.seq_len:7d} "
            f"{c.ratio:5d} "
            f"{c.pool_len:7d}"
        )
        suf = f"{str(c.graph).lower():>5} {c.graph_repeat:6d} {c.cache:>5}"
        if res.get("latency_us", res.get("xpu_avg_us")) is None:
            print(f"{pre} {'ERR':>12}", flush=True)
            print(
                f"  config[{i}] error: {res['error']}",
                file=sys.stderr,
                flush=True,
            )
        elif args.timer == "profiler":
            print(
                f"{pre} {res['xpu_avg_us']:12.3f} {res['op_calls']:9d} "
                f"{res['op_calls_per_req']:9.2f} {res['per_req_us']:12.2f} "
                f"{res['effective_gbs']:15.2f} {c.cache:>5} {res['sets']:5d} "
                f"{'ok' if res['checked'] else '-':>5}",
                flush=True,
            )
            if res["loop_used"] != c.loop:
                print(
                    f"      (profiled with --loop {res['loop_used']}: "
                    "no XPU time "
                    f"was recorded with {c.loop})",
                    flush=True,
                )
            if args.breakdown:
                for name, b in res["breakdown"].items():
                    print(
                        f"      {b['us_per_op']:9.3f} us/op  "
                        f"x{b['count_per_op']:<5.2f} "
                        f"({b['us_per_kernel']:.3f} us/kernel)  {name}",
                        flush=True,
                    )
        else:
            print(
                f"{pre} {res['latency_us']:12.2f} "
                f"{res['effective_gbs']:15.2f} {suf} "
                f"{res['sets']:5d} {res['set_mib']:9.1f} "
                f"{'ok' if res['checked'] else '-':>5}",
                flush=True,
            )
        results.append(
            dict(
                config=asdict(c),
                pool_len=c.pool_len,
                op=OP_NAME[c.mode],
                timer=args.timer,
                **res,
            )
        )
    if args.output:
        args.output.write_text(
            json.dumps(
                dict(
                    device=torch.xpu.get_device_name(),
                    torch=torch.__version__,
                    args={
                        k: (str(v) if isinstance(v, Path) else v)
                        for k, v in vars(args).items()
                    },
                    results=results,
                ),
                indent=1,
            )
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
