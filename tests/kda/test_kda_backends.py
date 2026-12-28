# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-check the two ``kda_prefill`` backends.

``VLLM_XPU_KDA_PREFILL_BACKEND`` is read once and cached inside the extension,
so each backend runs in its own process: the tests re-invoke this module as
``python <this file> <out.pt>``. The token-serial backend is pinned against a
PyTorch reference in test_kda.py; here it is the golden the chunked XMX
pipeline has to reproduce, including the sequences the pipeline hands back
when its decay clamp engages.
"""

import os
import subprocess
import sys

import pytest
import torch

DEVICE = "xpu"
NUM_HEADS = 4
GATE_LOWER_BOUND = -5.0
# Trained sigmoid-gate models sit in the retention regime: strongly negative
# logits. Without the shift the bounded gate saturates the chunked pipeline's
# clamp, which the `_sat` cases do on purpose.
RETENTION_SHIFT = -2.5

# name: (sequence lengths, head_dim, final state dtype, gate lower bound,
#        gate shift per sequence, checkpoint offsets)
CASES = {
    "b1_d128": ((256, ), 128, "float32", None, (0.0, ), (128, )),
    "b3_d64_mixed": ((1, 192, 333), 64, "float32", None, (0.0, ) * 3,
                     (0, 64, 320)),
    "b2_d256": ((130, 200), 256, "float32", None, (0.0, ) * 2, (64, 0)),
    "b2_d128_bf16_state": ((160, 160), 128, "bfloat16", None, (0.0, ) * 2,
                           (128, 64)),
    "b2_d128_lb": ((192, 256), 128, "float32", GATE_LOWER_BOUND,
                   (RETENTION_SHIFT, ) * 2, (64, 128)),
    "b4_d64_empty": ((0, 300, 1, 211), 64, "float32", None, (0.0, ) * 4,
                     (0, 256, 0, 64)),
    # Every sequence saturates the clamp and is recomputed token by token.
    "b2_d128_lb_sat": ((192, 160), 128, "float32", GATE_LOWER_BOUND,
                       (0.0, 0.0), (64, 128)),
    # Only the second sequence saturates: the hand-off is per sequence.
    "b3_d64_lb_onesat": ((256, 192, 130), 64, "float32", GATE_LOWER_BOUND,
                         (RETENTION_SHIFT, 8.0, RETENTION_SHIFT),
                         (128, 64, 64)),
    "b2_d128_softplus_sat": ((200, 256), 128, "float32", None, (0.0, 6.0),
                             (128, 192)),
    # Too shallow to reach the clamp within a chunk.
    "b2_d128_lb_shallow": ((192, 256), 128, "float32", -0.9, (0.0, 0.0),
                           (64, 128)),
    # Steeper than FlashKDA's factorized [-5, 0) range: FlashKDA checks its
    # tiles on BMG.
    "b2_d128_lb_steep": ((192, 256), 128, "float32", -5.5, (0.0, 0.0),
                         (64, 128)),
    # head_dim 256 keeps the 64-token pipeline even on BMG: a steep bound
    # (skipped by auto) and a saturating softplus gate (handed back to the
    # token-serial kernel).
    "b2_d256_lb_steep": ((192, 256), 256, "float32", -5.5, (0.0, 0.0),
                         (64, 128)),
    "b2_d256_softplus_sat": ((200, 256), 256, "float32", None, (0.0, 6.0),
                             (128, 192)),
}
# The chunked pipeline's chunk size and per-chunk log-decay floor.
CHUNK_SIZE = 64
G_FLOOR = -60.0


def _build(case, seed):
    lens, head_dim, state_dtype, lower_bound, shifts, offsets = case
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(DEVICE)

    T, N, H, D = sum(lens), len(lens), NUM_HEADS, head_dim
    cu = torch.zeros(N + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lens).cumsum(0)
    raw_g = rand(1, T, H, D, scale=0.5)
    for n, shift in enumerate(shifts):
        raw_g[:, cu[n]:cu[n + 1]] += shift
    # q/k/v are row-strided slices of one projection, like vLLM's mixed_qkv.
    packed = rand(T, 3 * H * D + 64, scale=0.5).to(torch.bfloat16)
    q, k, v = (packed[:, i * H * D:(i + 1) * H * D].view(1, T, H, D)
               for i in range(3))
    return dict(
        out=torch.zeros(1, T, H, D, dtype=torch.bfloat16, device=DEVICE),
        q=q,
        k=k,
        v=v,
        raw_g=raw_g.to(torch.bfloat16),
        raw_beta=rand(T, H + 3).to(torch.bfloat16)[:, :H].unsqueeze(0),
        A_log=rand(H, scale=0.1),
        dt_bias=rand(H * D, scale=0.1),
        lower_bound=lower_bound,
        cu=cu.to(DEVICE),
        initial=rand(N, H, D, D, scale=0.1),
        final=torch.zeros(N, H, D, D, dtype=getattr(torch, state_dtype),
                          device=DEVICE),
        ckpt=torch.full((N, H, D, D), 7.0, device=DEVICE),
        offsets=torch.tensor(offsets, dtype=torch.int32, device=DEVICE),
    )


def _build_large_value(per_token_logit, value):
    """One 128-token sequence of unit keys with beta ~ 1 and one large value.

    With the bounded gate at -5 and `A_log = 0`, a gate logit of -1.1 decays
    by ~-1.25 per token, i.e. ~-80 over a 64-token chunk, past the pipeline's
    clamp; -1.49 stays just inside it at ~-59. A state update that multiplies
    the values by exp(-G) before applying the decay overflows fp32 on these
    inputs.
    """
    T, H, D = 128, NUM_HEADS, 128
    gen = torch.Generator(device="cpu").manual_seed(5)
    unit = torch.zeros(1, T, H, D)
    unit[..., 0] = 1.0
    v = torch.randn(1, T, H, D, generator=gen) * 0.1
    v[0, 0, :, 3] = value
    return dict(
        out=torch.zeros(1, T, H, D, dtype=torch.bfloat16, device=DEVICE),
        q=unit.to(DEVICE, torch.bfloat16),
        k=unit.to(DEVICE, torch.bfloat16),
        v=v.to(DEVICE, torch.bfloat16),
        raw_g=torch.full((1, T, H, D), per_token_logit, dtype=torch.bfloat16,
                         device=DEVICE),
        raw_beta=torch.full((1, T, H), 10.0, dtype=torch.bfloat16,
                            device=DEVICE),
        A_log=torch.zeros(H, device=DEVICE),
        dt_bias=None,
        lower_bound=GATE_LOWER_BOUND,
        cu=torch.tensor([0, T], dtype=torch.int32, device=DEVICE),
        initial=(torch.randn(1, H, D, D, generator=gen) * 0.1).to(DEVICE),
        final=torch.zeros(1, H, D, D, device=DEVICE),
        ckpt=torch.zeros(1, H, D, D, device=DEVICE),
        offsets=torch.tensor([64], dtype=torch.int32, device=DEVICE),
    )


LARGE_VALUE_CASES = {
    "large_value_at_clamp": (-1.1, 2.0**17),
    "large_value_inside_clamp": (-1.49, 2.0**45),
}


def _run(t):
    from torch.profiler import ProfilerActivity, profile

    D = t["q"].shape[-1]
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        torch.ops._xpu_C.kda_prefill(t["out"], t["q"], t["k"], t["v"],
                                     t["raw_g"], t["raw_beta"], t["A_log"],
                                     t["dt_bias"], D**-0.5, t["lower_bound"],
                                     True, t["cu"], t["initial"], t["final"],
                                     t["ckpt"], t["offsets"])
        torch.xpu.synchronize()
    result = {name: t[name].float().cpu() for name in ("out", "final", "ckpt")}
    # Which backend actually ran, so a forced backend cannot silently fall
    # back to the other one. head_dim 64 and 128 take the 16-token FlashKDA
    # pipeline (test_kda_flash.py) on BMG.
    result["flash_ran"] = any("FlashKdaXe2K2" in event.name
                              for event in prof.events())
    result["chunk_ran"] = result["flash_ran"] or any(
        "ChunkKdaFwdO" in event.name for event in prof.events())
    result["lower_bound"] = t["lower_bound"]
    result["head_dim"] = D
    return result


def _worker(out_path):
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    results = {
        name: _run(_build(case, seed))
        for seed, (name, case) in enumerate(sorted(CASES.items()))
    }
    for name, (logit, value) in LARGE_VALUE_CASES.items():
        results[name] = _run(_build_large_value(logit, value))
    # A dense fp32 final state whose base is not 64-byte aligned.
    t = _build(CASES["b2_d128_lb"], len(CASES))
    buf = torch.zeros(t["final"].numel() + 1, device=DEVICE)
    t["final"] = buf[1:].view_as(t["final"])
    results["unaligned_final"] = _run(t)
    torch.save(results, out_path)


def _unsupported_worker():
    """Forces the chunked backend on fp16 activations it cannot run, with a
    `final_state` the prefill would otherwise use as its working buffer."""
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    t = _build(CASES["b1_d128"], 0)
    t = {
        name: value.half() if name in ("q", "k", "v", "raw_g", "out") else value
        for name, value in t.items()
    }
    before = {name: t[name].clone() for name in ("out", "final", "ckpt")}
    try:
        _run(t)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
    else:
        sys.exit("the forced chunked backend accepted fp16 activations")
    for name, value in before.items():
        assert torch.equal(t[name], value), f"{name} was written"


def _collect(backend, tmp_path):
    out_path = str(tmp_path / f"{backend}.pt")
    if os.path.exists(out_path):
        return torch.load(out_path)
    env = dict(os.environ)
    env["VLLM_XPU_KDA_PREFILL_BACKEND"] = backend
    env.setdefault("PYTHONPATH", os.getcwd())
    done = subprocess.run([sys.executable,
                           os.path.abspath(__file__), out_path],
                          env=env,
                          capture_output=True,
                          text=True)
    if done.returncode != 0 and "has no chunked KDA prefill" in done.stderr:
        pytest.skip("this build has no chunked KDA prefill")
    assert done.returncode == 0, done.stderr
    return torch.load(out_path)


def _chunk_device_supported():
    if not torch.xpu.is_available():
        return False
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    index = torch.xpu.current_device()
    return torch.ops._xpu_C.is_bmg(index) or torch.ops._xpu_C.is_pvc(index)


# Elsewhere the forced chunked backend fails on purpose.
@pytest.mark.skipif(not _chunk_device_supported(),
                    reason="the chunked KDA prefill only runs on BMG or PVC")
def test_chunk_matches_the_serial_backend(results_dir):
    reference = _collect("serial", results_dir)
    actual = _collect("chunk", results_dir)
    assert reference.keys() == actual.keys()
    for case in reference:
        assert actual[case]["chunk_ran"], case
        assert not reference[case]["chunk_ran"], case
        if case in LARGE_VALUE_CASES:
            # Errors scale with the 2^17 value, so compare relative to the
            # largest magnitude.
            for name in ("out", "final", "ckpt"):
                act, ref = actual[case][name], reference[case][name]
                assert torch.isfinite(act).all(), f"{case}/{name}"
                err = (act - ref).abs().max() / ref.abs().max()
                assert err < 2e-2, f"{case}/{name}: relative error {err}"
            continue
        for name in ("out", "final", "ckpt"):
            torch.testing.assert_close(
                actual[case][name],
                reference[case][name],
                atol=6e-2,
                rtol=6e-2,
                msg=lambda m, c=case, n=name: f"{c}/{n} mismatch\n{m}")


@pytest.fixture(scope="module")
def results_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("kda_backends")


@pytest.mark.skipif(not _chunk_device_supported(),
                    reason="the chunked KDA prefill only runs on BMG or PVC")
def test_auto_skips_chunk_for_steep_bounded_gates(results_dir):
    """`auto` runs a bounded gate that can reach the decay clamp within one
    chunk on the token-serial kernel (same results as `serial`), and keeps the
    chunked pipeline for shallower bounds and the softplus gate (same results
    as `chunk`). On BMG, every gate at head_dim 64 or 128 takes the 16-token
    FlashKDA pipeline instead, which has no clamp."""
    auto = _collect("auto", results_dir)
    serial = _collect("serial", results_dir)
    chunk = _collect("chunk", results_dir)
    assert auto.keys() == serial.keys()
    bmg = torch.ops._xpu_C.is_bmg(torch.xpu.current_device())
    for case, result in auto.items():
        lb = result["lower_bound"]
        flash = bmg and result["head_dim"] in (64, 128)
        assert result["flash_ran"] == flash, case
        steep = (not flash and lb is not None
                 and CHUNK_SIZE * -lb > -G_FLOOR)
        assert result["chunk_ran"] != steep, case
        expected = serial[case] if steep else chunk[case]
        for name in ("out", "final", "ckpt"):
            assert torch.equal(result[name], expected[name]), f"{case}/{name}"
    assert any(not r["flash_ran"] and r["lower_bound"] is not None
               and CHUNK_SIZE * -r["lower_bound"] > -G_FLOOR
               for r in auto.values())
    assert any(r["lower_bound"] == -0.9 and r["chunk_ran"]
               for r in auto.values())


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
def test_unknown_backend_is_rejected(tmp_path):
    env = dict(os.environ)
    env["VLLM_XPU_KDA_PREFILL_BACKEND"] = "recurrent"
    env.setdefault("PYTHONPATH", os.getcwd())
    done = subprocess.run(
        [sys.executable,
         os.path.abspath(__file__),
         str(tmp_path / "rejected.pt")],
        env=env,
        capture_output=True,
        text=True)
    assert done.returncode != 0
    assert "auto, chunk or serial" in done.stderr


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
def test_forced_chunk_rejects_before_writing():
    env = dict(os.environ)
    env["VLLM_XPU_KDA_PREFILL_BACKEND"] = "chunk"
    env.setdefault("PYTHONPATH", os.getcwd())
    done = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--unsupported"],
        env=env,
        capture_output=True,
        text=True)
    assert done.returncode == 0, done.stderr
    assert "VLLM_XPU_KDA_PREFILL_BACKEND=chunk" in done.stderr


if __name__ == "__main__":
    if sys.argv[1] == "--unsupported":
        _unsupported_worker()
    else:
        _worker(sys.argv[1])
