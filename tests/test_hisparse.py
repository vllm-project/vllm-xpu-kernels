# SPDX-License-Identifier: Apache-2.0
"""HiSparse hot-buffer ops, checked against a scalar reference that follows
vLLM's csrc/hisparse_kernels.cu position by position."""
import random
import subprocess
import sys

import pytest
import torch

import vllm_xpu_kernels._C  # noqa: F401

DEVICE = "xpu"
OPS = torch.ops._C_cache_ops


# ---------------------------------------------------------------------------
# Scalar reference of hisparse_resolve_residency.
# ---------------------------------------------------------------------------
def _ref_translate(token, request_row, state_row, a):
    g, resident = token, -1
    sbt, rbt = a["sbt"], a["rbt"]
    if sbt is not None:
        sbs = a["sbs"]
        block = token // sbs if token >= 0 else -1
        if 0 <= request_row < len(sbt) and 0 <= block < len(sbt[0]):
            physical = sbt[request_row][block]
            g = physical * sbs + token % sbs if physical > 0 else -1
        else:
            g = -1
        if rbt is not None:
            rbs = a["rbs"]
            block = token // rbs if token >= 0 else -1
            if 0 <= state_row < len(rbt) and 0 <= block < len(rbt[0]):
                physical = rbt[state_row][block]
                if physical > 0:
                    resident = physical * rbs + token % rbs
    return (-1 if g >= a["host_rows"] else g), resident


def ref_resolve_residency(a):
    """Mutates a["dgi"], a["lru"], a["sh"], a["sd"]; returns the rest."""
    gi, hbt, dgi, lru = a["gi"], a["hbt"], a["dgi"], a["lru"]
    num_rows, top_k = len(gi), len(gi[0])
    hot_size, hbs = len(lru[0]), a["hbs"]
    rid, rsi, nvr = a["rid"], a["rsi"], a["nvr"]
    sh, sd = a["sh"], a["sd"]
    hot = [[None] * top_k for _ in range(num_rows)]
    valid = [None] * num_rows
    swap_counts = [None] * num_rows
    stats = [0, 0]
    valid_rows = min(nvr, num_rows) if nvr is not None else num_rows

    def request_of(row):
        if rid is None:
            return row
        return rid[row] if row < valid_rows else -1

    def physical(req, slot):
        return hbt[req][slot // hbs] * hbs + slot % hbs

    for first in range(num_rows):
        req = request_of(first)
        state = req
        if rsi is not None:
            state = rsi[req] if 0 <= req < len(rsi) else -1
        if state >= len(dgi):
            state = -1
        if state < 0:
            hot[first] = [-1] * top_k
            valid[first] = 0
            swap_counts[first] = 0
            continue
        if rid is not None and first > 0 and request_of(first - 1) == req:
            continue
        end = first + 1
        if rid is not None:
            while end < num_rows and request_of(end) == req:
                end += 1
        stash = {}
        for row in range(first, end):
            valid[row] = 0
        for pos in range((end - first) * top_k):
            row, i = first + pos // top_k, pos % top_k
            g, res = _ref_translate(gi[row][i], req, state, a)
            if res >= 0 or g >= 0:
                valid[row] += 1
            if res >= 0:
                hot[row][i] = res
            elif g < 0:
                hot[row][i] = -1
            else:
                stash[pos] = g
        if not stash:
            for row in range(first, end):
                swap_counts[row] = 0
            continue
        union = {}
        for pos in sorted(stash):
            union.setdefault(stash[pos], pos)
        assert len(union) <= a["max_union"]
        entry = {g: ("pos", pos) for g, pos in union.items()}
        done = [False] * hot_size
        for slot in range(hot_size):
            g = dgi[state][slot]
            if g >= 0 and g in union:
                entry[g] = ("hit", slot)
                done[slot] = True
        hits, evictable = [], []
        for slot in lru[state]:
            if 0 <= slot < hot_size and done[slot]:
                hits.append(slot)
            else:
                evictable.append(slot)
        out = hits + evictable[::-1]
        misses = 0
        for pos in sorted(stash):
            g = stash[pos]
            if entry[g] != ("pos", pos):
                continue
            evict = out[hot_size - 1 - misses]
            compact = first * top_k + misses
            if evict < 0 or evict >= hot_size:
                entry[g] = ("invalid", )
                sh[compact], sd[compact] = g, -1
            else:
                entry[g] = ("miss", evict, pos)
                sh[compact], sd[compact] = g, physical(req, evict)
                dgi[state][evict] = g
            misses += 1
        for pos in sorted(stash):
            row, i = first + pos // top_k, pos % top_k
            e = entry[stash[pos]]
            if e[0] == "invalid":
                hot[row][i] = -1
                continue
            hot[row][i] = physical(req, e[1])
            stats[1 if e[0] == "miss" and e[2] == pos else 0] += 1
        for row in range(first, end):
            left = misses - (row - first) * top_k
            swap_counts[row] = max(0, min(top_k, left))
        rem = hot_size - len(hits) - misses
        lru[state] = [
            out[hot_size - 1 - misses - i] if i < rem else
            out[hot_size - 1 - (i - rem)] if i < rem + misses else
            out[i - rem - misses] for i in range(hot_size)
        ]
    att = [[-1 if h < 0 else (h // hbs) * a["abs"] + h % hbs for h in row]
           for row in hot]
    return hot, att, valid, swap_counts, stats


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("use_requests", [True, False])
@pytest.mark.parametrize("corrupt_lru", [False, True])
def test_hisparse_resolve_residency(seed, use_requests, corrupt_lru):
    rng = random.Random(seed)
    top_k, hot_size, hbs, att_stride = 16, 64, 8, 16
    num_states, num_reqs, max_blocks = 6, 5, 12
    host_rows = 160 * hbs
    sbt = [[rng.choice([0] + list(range(1, 150))) for _ in range(max_blocks)]
           for _ in range(num_reqs)]
    rbt = [[rng.choice([0, 0, 0] + list(range(1, 40)))
            for _ in range(max_blocks)] for _ in range(num_states)]
    hbt = [[rng.randrange(1, 100) for _ in range(hot_size // hbs)]
           for _ in range(8)]
    dgi = [[-1] * hot_size for _ in range(num_states)]
    lru = [list(range(hot_size)) for _ in range(num_states)]
    rsi = list(range(num_states))
    rng.shuffle(rsi)
    rsi = rsi[:num_reqs]
    rsi[rng.randrange(num_reqs)] = -1
    if corrupt_lru:
        lru[0][3] = -5
        lru[1][10] = 999

    def t(x, dtype=torch.int32):
        return torch.tensor(x, dtype=dtype, device=DEVICE)

    dgi_t, lru_t = t(dgi), t(lru, torch.int16)
    stats_t = torch.zeros(2, dtype=torch.uint64, device=DEVICE)
    stats_ref = [0, 0]
    hot_cache = torch.zeros(100, hbs, 32, dtype=torch.bfloat16, device=DEVICE)
    host_cache = torch.zeros(host_rows, 32, dtype=torch.bfloat16)
    prev = None
    for step in range(8):
        if use_requests:
            rid = []
            for r in range(num_reqs):
                rid += [r] * rng.choice([1, 1, 2, 3])
            rid += [rng.randrange(num_reqs)] * 2  # graph padding rows
            num_rows, nvr = len(rid), len(rid) - 2
            gi = [rng.sample(range(-3, max_blocks * hbs + 4), top_k)
                  for _ in range(num_rows)]
        else:
            rid, nvr, num_rows = None, None, 5
            gi = [rng.sample(range(-3, host_rows + 20), top_k)
                  for _ in range(num_rows)]
            if prev is not None:  # reuse half of last step's rows: hits
                for r in range(num_rows):
                    gi[r][:top_k // 2] = prev[r][top_k // 2:]
        prev = gi
        a = dict(gi=gi, hbt=hbt, dgi=dgi, lru=lru, hbs=hbs, abs=att_stride,
                 rid=rid, rsi=rsi if use_requests else None, nvr=nvr,
                 sbt=sbt if use_requests else None,
                 rbt=rbt if use_requests else None, sbs=hbs, rbs=hbs,
                 host_rows=host_rows, max_union=hot_size,
                 sh=[-7] * (num_rows * top_k), sd=[-7] * (num_rows * top_k))
        hot, att, valid, swap_counts, stats = ref_resolve_residency(a)
        stats_ref = [stats_ref[0] + stats[0], stats_ref[1] + stats[1]]

        hot_t = t([[0] * top_k] * num_rows)
        att_t = t([[0] * top_k] * num_rows)
        valid_t = t([0] * num_rows)
        sh_t = t([[-7] * top_k] * num_rows)
        sd_t = t([[-7] * top_k] * num_rows)
        sc_t = t([0] * num_rows)
        OPS.hisparse_resolve_residency(
            host_cache, hot_cache, t(hbt), t(gi), hot_t, dgi_t, lru_t,
            t(rsi) if use_requests else None, hot_size, hot_size, stats_t,
            att_t, att_stride,
            t(rid) if use_requests else None,
            t(sbt) if use_requests else None, hbs if use_requests else 0,
            valid_t, sh_t, sd_t, sc_t,
            t(rbt) if use_requests else None, hbs if use_requests else 0,
            t([nvr]) if use_requests else None)
        assert hot_t.tolist() == hot, f"step {step}: hot_indices"
        assert att_t.tolist() == att, f"step {step}: attention_indices"
        assert valid_t.tolist() == valid, f"step {step}: valid_counts"
        assert sc_t.tolist() == swap_counts, f"step {step}: swap_counts"
        assert sh_t.flatten().tolist() == a["sh"], f"step {step}: swap host"
        assert sd_t.flatten().tolist() == a["sd"], f"step {step}: swap dev"
        assert dgi_t.tolist() == dgi, f"step {step}: device_global_indices"
        assert lru_t.tolist() == lru, f"step {step}: lru_slots"
        assert stats_t.view(torch.int64).tolist() == stats_ref, \
            f"step {step}: stats"


def test_hisparse_resolve_residency_state_out_of_range():
    # A request mapped past the allocated state rows has no hot-buffer region:
    # its rows resolve to nothing instead of indexing past
    # device_global_indices and lru_slots.
    top_k, hot_size, hbs, att_stride = 8, 16, 8, 8
    num_states, host_rows = 2, 64 * hbs
    sbt = [[1, 2], [3, 4], [5, 6]]
    rbt = [[0, 0] for _ in range(num_states)]
    hbt = [[1, 2], [3, 4], [5, 6]]
    rsi = [1, num_states, 0]  # request 1 maps past the state rows
    rid = [0, 1, 1, 2]
    gi = [list(range(top_k)) for _ in rid]
    dgi = [[-1] * hot_size for _ in range(num_states)]
    lru = [list(range(hot_size)) for _ in range(num_states)]
    num_rows = len(rid)
    a = dict(gi=gi, hbt=hbt, dgi=dgi, lru=lru, hbs=hbs, abs=att_stride,
             rid=rid, rsi=rsi, nvr=None, sbt=sbt, rbt=rbt, sbs=hbs, rbs=hbs,
             host_rows=host_rows, max_union=hot_size,
             sh=[-7] * (num_rows * top_k), sd=[-7] * (num_rows * top_k))
    hot, att, valid, swap_counts, _ = ref_resolve_residency(a)
    assert hot[1] == hot[2] == [-1] * top_k

    def t(x, dtype=torch.int32):
        return torch.tensor(x, dtype=dtype, device=DEVICE)

    # Over-allocate the state tables and pass views of the first rows, so an
    # out-of-bounds state row would land in the canary rows.
    dgi_full = t([[-1] * hot_size] * (num_states + 2))
    lru_full = torch.full((num_states + 2, hot_size), 1234, dtype=torch.int16,
                          device=DEVICE)
    dgi_t, lru_t = dgi_full[:num_states], lru_full[:num_states]
    lru_t.copy_(torch.arange(hot_size, dtype=torch.int16))
    hot_t = t([[0] * top_k] * num_rows)
    att_t = t([[0] * top_k] * num_rows)
    valid_t = t([0] * num_rows)
    sh_t = t([[-7] * top_k] * num_rows)
    sd_t = t([[-7] * top_k] * num_rows)
    sc_t = t([0] * num_rows)
    OPS.hisparse_resolve_residency(
        torch.zeros(host_rows, 32, dtype=torch.bfloat16),
        torch.zeros(8, hbs, 32, dtype=torch.bfloat16, device=DEVICE), t(hbt),
        t(gi), hot_t, dgi_t, lru_t, t(rsi), hot_size, hot_size, None, att_t,
        att_stride, t(rid), t(sbt), hbs, valid_t, sh_t, sd_t, sc_t, t(rbt),
        hbs, None)
    assert hot_t.tolist() == hot
    assert att_t.tolist() == att
    assert valid_t.tolist() == valid
    assert sc_t.tolist() == swap_counts
    assert sh_t.flatten().tolist() == a["sh"]
    assert sd_t.flatten().tolist() == a["sd"]
    assert dgi_t.tolist() == dgi
    assert lru_t.tolist() == lru
    assert dgi_full[num_states:].eq(-1).all()
    assert lru_full[num_states:].eq(1234).all()


_OVERFLOW_SCRIPT = """
import torch
import vllm_xpu_kernels._C
t = lambda x: torch.tensor(x, dtype=torch.int32, device="xpu")
hot_size, hbs, top_k = 64, 8, 16
torch.ops._C_cache_ops.hisparse_resolve_residency(
    torch.zeros(1024, 32, dtype=torch.bfloat16),
    torch.zeros(8, hbs, 32, dtype=torch.bfloat16, device="xpu"),
    t([list(range(1, 9))]), t([list(range(top_k))]), t([[0] * top_k]),
    t([[-1] * hot_size]),
    torch.arange(hot_size, dtype=torch.int16, device="xpu")[None],
    None, hot_size, top_k // 2)
torch.xpu.synchronize()
"""


def test_hisparse_resolve_residency_union_overflow_aborts(tmp_path):
    # A union above max_union_rows aborts the process, as CUDA traps.
    # Run outside the checkout: `python -c` puts the working directory first
    # on sys.path, which would shadow the installed package that conftest.py
    # selects with the unbuilt one in the checkout.
    proc = subprocess.run([sys.executable, "-c", _OVERFLOW_SCRIPT],
                          capture_output=True,
                          text=True,
                          cwd=tmp_path,
                          timeout=300)
    assert proc.returncode != 0
    assert "more host rows than max_union_rows" in proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# Gathers and invalidation.
# ---------------------------------------------------------------------------
ROW_WIDTH, BLOCK_SIZE, NUM_BLOCKS, HOST_ROWS = 48, 8, 20, 300


def _ref_load(hot, host, g, dst):
    if g < 0 or not 0 <= dst < NUM_BLOCKS * BLOCK_SIZE:
        return
    block, offset = divmod(dst, BLOCK_SIZE)
    hot[block, offset] = host[g] if g < HOST_ROWS else 0


def _host_cache():
    return torch.randn(HOST_ROWS, ROW_WIDTH, dtype=torch.bfloat16).pin_memory()


def test_hisparse_gather_compact():
    torch.manual_seed(0)
    host = _host_cache()
    hot = torch.randn(NUM_BLOCKS, BLOCK_SIZE, ROW_WIDTH,
                      dtype=torch.bfloat16, device=DEVICE)
    rows, top_k = 4, 24
    g = torch.randint(-2, HOST_ROWS + 10, (rows, top_k), dtype=torch.int32)
    # Unique destinations: the order of duplicate writes is undefined.
    dst = (torch.randperm(NUM_BLOCKS * BLOCK_SIZE + 8)[:rows * top_k] - 2)
    dst = dst.view(rows, top_k).to(torch.int32)
    counts = torch.tensor([0, 5, 24, 40], dtype=torch.int32)
    want = hot.cpu()
    for r in range(rows):
        for c in range(min(max(int(counts[r]), 0), top_k)):
            _ref_load(want, host, int(g[r, c]), int(dst[r, c]))
    OPS.hisparse_gather_compact(host, hot, g.to(DEVICE), dst.to(DEVICE),
                                counts.to(DEVICE))
    assert torch.equal(hot.cpu(), want)


@pytest.mark.parametrize("num_rows", [1, 3])
def test_hisparse_gather_plan(num_rows):
    torch.manual_seed(num_rows)
    host = _host_cache()
    # Strided blocks, like a staging cache sliced from a larger allocation.
    backing = torch.randn(NUM_BLOCKS, BLOCK_SIZE + 3, ROW_WIDTH,
                          dtype=torch.bfloat16, device=DEVICE)
    hot = backing[:, :BLOCK_SIZE]
    top_k = 50
    g = torch.randint(-2, HOST_ROWS + 10, (num_rows, top_k), dtype=torch.int32)
    dst = torch.randperm(NUM_BLOCKS * BLOCK_SIZE + 10)[:num_rows * top_k]
    dst = dst.view(num_rows, top_k).to(torch.int32)
    mask = (torch.rand(num_rows, top_k) < 0.6).to(torch.int32)
    want_backing = backing.cpu()
    want = want_backing[:, :BLOCK_SIZE]
    for r in range(num_rows):
        for c in range(top_k):
            if mask[r, c]:
                _ref_load(want, host, int(g[r, c]), int(dst[r, c]))
    OPS.hisparse_gather_plan(host, hot, g.to(DEVICE), dst.to(DEVICE),
                             mask.to(DEVICE))
    assert torch.equal(backing.cpu(), want_backing)


def _as_int64_bits(address):
    return address - (1 << 64) if address >= (1 << 63) else address


def test_hisparse_invalidate_written_slots():
    rng = random.Random(3)
    num_states, region = 6, 64
    tables = [
        torch.randint(-1, 50, (num_states, region), dtype=torch.int32,
                      device=DEVICE) for _ in range(3)
    ]
    rsi = [2, -1, 0, 5, 9]
    num_tokens = 30
    req = [rng.randrange(-1, 6) for _ in range(num_tokens)]
    slots = [rng.randrange(-1, 50) for _ in range(num_tokens)]
    want = [tb.tolist() for tb in tables]
    for r, slot in zip(req, slots):
        if not 0 <= r < len(rsi):
            continue
        state = rsi[r]
        if not 0 <= state < num_states or slot < 0:
            continue
        for w in want:
            w[state] = [-1 if v == slot else v for v in w[state]]
    ptrs = torch.tensor([_as_int64_bits(tb.data_ptr()) for tb in tables],
                        dtype=torch.int64, device=DEVICE)
    OPS.hisparse_invalidate_written_slots(
        ptrs, torch.tensor(rsi, dtype=torch.int32, device=DEVICE),
        torch.tensor(req, dtype=torch.int32, device=DEVICE),
        torch.tensor(slots, dtype=torch.int64, device=DEVICE), num_states,
        region)
    for tb, w in zip(tables, want):
        assert tb.tolist() == w


@pytest.mark.parametrize("op", ["compact", "plan"])
def test_hisparse_gather_keeps_host_cache_alive(op):
    # The gathers read host_cache after returning. Until they finish, the
    # caching host allocator must not hand its block to a new allocation.
    torch.manual_seed(0)
    host = _host_cache()
    old_ptr = host.data_ptr()
    hot = torch.zeros(NUM_BLOCKS, BLOCK_SIZE, ROW_WIDTH, dtype=torch.bfloat16,
                      device=DEVICE)
    rows = NUM_BLOCKS * BLOCK_SIZE
    g = torch.arange(rows, dtype=torch.int32, device=DEVICE)[None]
    last = (torch.tensor([rows], dtype=torch.int32, device=DEVICE)
            if op == "compact" else torch.ones_like(g))
    want = torch.zeros_like(hot, device="cpu")
    want.view(-1, ROW_WIDTH)[:] = host[:rows]
    busy = torch.randn(4096, 4096, device=DEVICE)
    out = torch.empty_like(busy)
    torch.xpu.synchronize()
    # Keep the stream busy so the gather is still pending below. Nothing
    # from here to the check may wait for the stream.
    for _ in range(8):
        torch.mm(busy, busy, out=out)
    if op == "compact":
        OPS.hisparse_gather_compact(host, hot, g, g, last)
    else:
        OPS.hisparse_gather_plan(host, hot, g, g, last)
    del host
    again = _host_cache()
    reused = again.data_ptr() == old_ptr
    torch.xpu.synchronize()
    assert not reused, "host_cache block was reused while the gather ran"
    assert torch.equal(hot.cpu(), want)
