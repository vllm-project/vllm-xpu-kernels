# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FlashKDA (16-token tile) ``kda_prefill`` pipeline.

On Xe2 (BMG) bf16 prefills with head_dim 64 or 128 take this pipeline under
both ``auto`` and the forced ``flash`` backend, for every gate: bounds in
[-5, 0) always fit its factorized intra-tile products, the softplus gate and
steeper bounds go through its exact kernel wherever a tile's decay does not.
It is checked against the PyTorch reference of test_kda.py and, since
``VLLM_XPU_KDA_PREFILL_BACKEND`` is read once per process, against the
token-serial backend in a second process (``python <this file> <out.pt>``).
"""

import os
import subprocess
import sys

import pytest
import torch

DEVICE = "xpu"
LOWER_BOUND = -5.0
FLASH_KERNEL = "FlashKdaXe2K2"

# name: dict(lens, D, state dtype or None, checkpoint offsets, ...). Offsets
# cover none (0), unaligned or equal to the length (not stored) and aligned
# ones strictly inside a sequence, including in a sequence's last tile.
CASES = {
    "mixed_d128": dict(lens=(1, 15, 16, 17, 64, 65, 2049, 0),
                       offsets=(0, 0, 0, 64, 64, 64, 2048, 0)),
    "bf16_state_d128": dict(lens=(300, 129, 0, 70), state="bfloat16",
                            offsets=(256, 64, 0, 100)),
    "d64": dict(lens=(100, 333, 16), D=64, offsets=(64, 320, 0)),
    "d64_no_checkpoints": dict(lens=(77, 200), D=64),
    "no_state_no_dt_bias": dict(lens=(200, 37), scale=0.3, dt_bias=False,
                                state=None, qk_scale=0.2),
    # Every channel decays by exactly lower_bound per token, so a tile's
    # cumulative decay reaches 16 * -5 nats (2^-115).
    "saturated": dict(lens=(2049, 77), gate_shift=20.0, offsets=(1024, 64)),
    "saturated_large_a": dict(lens=(512, ), gate_shift=4.0, a_log=3.0,
                              value_scale=64.0, offsets=(256, )),
    "out_is_v": dict(lens=(96, 160), out_is_v=True, offsets=(64, 128)),
    "final_is_initial": dict(lens=(160, 1, 96), final_is_initial=True,
                             offsets=(128, 0, 64)),
    "odd_pitch": dict(lens=(130, 70), layout="odd", offsets=(128, 64)),
    # Many sequences over two workspace segments (512 MiB, 404 tiles at 96
    # heads): the round-robin tile order splits the long ones between them.
    "many_sequences": dict(lens=tuple((37 * i * i + 11 * i) % 311
                                      for i in range(60)),
                           offsets=tuple(64 * (i % 4) for i in range(60)),
                           H=96),
    # Checkpoint rows that are not 16-byte aligned, in bf16.
    "unaligned_checkpoints": dict(lens=(160, 96), offsets=(128, 64),
                                  ckpt_dtype="bfloat16", ckpt_skew=1),
    # Broadcast input (stride(1) == 0) must be cloned instead of building an
    # invalid pitch=0 block-2D surface.
    "broadcast_input": dict(lens=(64, 32), broadcast_q=True, offsets=(0, 0)),
    # 16-byte aligned (not 64B aligned) with stride(1) == D == 64:
    # pitch_bytes=128 < skew(16) + 128 = 144, so block-2D needs a dense copy.
    "narrow_skewed_pitch": dict(lens=(48, 32), H=1, D=64, layout="dense_skew16",
                                offsets=(0, 0)),
    # The softplus gate (lb=None). Mild decays keep every tile factorized.
    "softplus_mild": dict(lens=(1, 15, 16, 17, 64, 65, 1000, 0), lb=None,
                          offsets=(0, 0, 0, 64, 64, 64, 960, 0)),
    "softplus_d64": dict(lens=(100, 333, 16), D=64, lb=None, gate_shift=0.0,
                         a_log=2.0, offsets=(64, 320, 0)),
    # Kimi-Linear-like: exp(A_log) from ~1 to ~150 across heads, so some
    # (tile, head) pairs stay factorized and the others take the exact kernel.
    "softplus_mixed_heads": dict(lens=(700, 129, 64), H=8, lb=None,
                                 gate_shift=-1.5, head_a_log=(
                                     0.0, 5.0, 1.0, 3.0, 0.0, 2.0, 4.0, 0.5),
                                 offsets=(640, 64, 0)),
    # Single tokens decaying half the channels by ~50, 100 and 1000 nats, at
    # tile and 64-token boundaries; the other tokens decay mildly.
    "softplus_spikes": dict(lens=(300, 90), lb=None, a_log=0.0,
                            dt_bias=False, spikes=((0, 50.0), (15, 100.0),
                                                   (16, 1000.0), (63, 100.0),
                                                   (64, 50.0), (200, 1000.0),
                                                   (305, 100.0)),
                            offsets=(256, 64)),
    # Every token decays every channel by ~100 nats: the state is forgotten
    # at each token.
    "softplus_saturated": dict(lens=(160, 33), lb=None, a_log=0.0,
                               gate_shift=100.0, offsets=(128, 0)),
    # Bounds below -5 take the same checks as softplus.
    "steep_bound": dict(lens=(300, 77), lb=-5.5, gate_shift=20.0,
                        offsets=(256, 64)),
    "steep_bound_mild": dict(lens=(200, 37), lb=-40.0, offsets=(128, 0)),
    # A vLLM step mixing a prompt with decodes: one call, 1-token decodes.
    "prompt_and_decodes": dict(lens=(1, ) * 40 + (800, ) + (1, ) * 40,
                               offsets=(0, ) * 40 + (768, ) + (0, ) * 40),
    "softplus_prompt_and_decodes": dict(
        lens=(1, ) * 40 + (800, ) + (1, ) * 40, lb=None,
        offsets=(0, ) * 40 + (768, ) + (0, ) * 40),
}

# Long enough to span two workspace segments (512 MiB, 808 tiles at 48 heads
# of 128), with checkpoints in the second one.
SEGMENTED = dict(lens=(12000, 9000, 33), offsets=(11968, 8960, 0), H=48)
# The same with the softplus gate and alternating mild and steep heads, so
# both segments mix factorized and exact tiles and the second one reuses the
# exact-tile flags at tile_begin > 0.
SEGMENTED_SOFTPLUS = dict(lens=(12000, 9000, 33), offsets=(11968, 8960, 0),
                          H=48, lb=None, gate_shift=-1.5,
                          head_a_log=(0.0, 4.0) * 24)
LONG_CASES = {"segmented": SEGMENTED, "segmented_softplus": SEGMENTED_SOFTPLUS}


def _build(case, seed):
    lens = case["lens"]
    D = case.get("D", 128)
    H = case.get("H", 4)
    T, N = sum(lens), len(lens)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, generator=gen) * scale).to(DEVICE)

    hidden = H * D
    layout = case.get("layout", "packed")
    if layout == "dense_skew16":
        buf = rand(T * hidden + 8, scale=0.5).to(torch.bfloat16)
        q = buf[8:].view(1, T, H, D)
        assert q.data_ptr() % 64 != 0 and q.data_ptr() % 16 == 0
        k = rand(1, T, H, D, scale=0.5).to(torch.bfloat16)
        v = rand(1, T, H, D, scale=0.5).to(torch.bfloat16)
    else:
        pitch = 3 * hidden + 3 if layout == "odd" else 3 * hidden + 24
        packed = rand(T, pitch, scale=0.5)
        packed[:, 2 * hidden:3 * hidden] *= case.get("value_scale", 1.0)
        packed[:, :2 * hidden] *= case.get("qk_scale", 1.0)
        packed = packed.to(torch.bfloat16)
        q, k, v = (packed[:, i * hidden:(i + 1) * hidden].view(1, T, H, D)
                   for i in range(3))
    if case.get("broadcast_q"):
        q = q[:, :1].expand(1, T, H, D)
    raw_g = rand(1, T, H, D, scale=0.5) + case.get("gate_shift", -2.5)
    for token, value in case.get("spikes", ()):
        raw_g[0, token, :, ::2] = value
    state_dtype = case.get("state", "float32")
    initial = final = None
    if state_dtype is not None:
        dtype = getattr(torch, state_dtype)
        initial = rand(N, H, D, D, scale=0.1).to(dtype)
        final = (initial if case.get("final_is_initial") else torch.full(
            (N, H, D, D), 7.0, dtype=dtype, device=DEVICE))
    offsets = case.get("offsets")
    ckpt = None
    if offsets is not None:
        skew = case.get("ckpt_skew", 0)
        ckpt = torch.full((N * H * D * D + skew, ),
                          7.0,
                          dtype=getattr(torch,
                                        case.get("ckpt_dtype", "float32")),
                          device=DEVICE)[skew:].view(N, H, D, D)
    return dict(
        out=(v if case.get("out_is_v") else torch.full(
            (1, T, H, D), 5.0, dtype=torch.bfloat16, device=DEVICE)),
        q=q,
        k=k,
        v=v,
        raw_g=raw_g.to(torch.bfloat16),
        raw_beta=rand(T, H + 3).to(torch.bfloat16)[:, 1:1 + H].unsqueeze(0),
        A_log=rand(H, scale=0.1) + (torch.tensor(
            case["head_a_log"], device=DEVICE)
                                    if "head_a_log" in case else case.get(
                                        "a_log", 0.0)),
        dt_bias=rand(H * D, scale=0.1) if case.get("dt_bias", True) else None,
        scale=case.get("scale", D**-0.5),
        l2norm=case.get("l2norm", True),
        cu=torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()],
                        dtype=torch.int32,
                        device=DEVICE),
        initial=initial,
        final=final,
        ckpt=ckpt,
        offsets=(torch.tensor(offsets, dtype=torch.int32, device=DEVICE)
                 if offsets is not None else None),
        lb=case.get("lb", LOWER_BOUND),
    )


_CASE_BOUND = object()


def _call(t, lower_bound=_CASE_BOUND):
    if lower_bound is _CASE_BOUND:
        lower_bound = t["lb"]
    torch.ops._xpu_C.kda_prefill(t["out"], t["q"], t["k"], t["v"], t["raw_g"],
                                 t["raw_beta"], t["A_log"], t["dt_bias"],
                                 t["scale"], lower_bound, t["l2norm"], t["cu"],
                                 t["initial"], t["final"], t["ckpt"],
                                 t["offsets"])


def _kernels(fn):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        fn()
        torch.xpu.synchronize()
    return {event.name for event in prof.events()}


def _run(t):
    names = _kernels(lambda: _call(t))
    result = {
        name: t[name].float().cpu()
        for name in ("out", "final", "ckpt") if t[name] is not None
    }
    result["flash_ran"] = any(FLASH_KERNEL in n for n in names)
    return result


def _worker(out_path):
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    cases = dict(CASES, **LONG_CASES)
    results = {
        name: _run(_build(case, seed))
        for seed, (name, case) in enumerate(sorted(cases.items()))
    }
    torch.save(results, out_path)


def _collect(backend, tmp_path):
    out_path = str(tmp_path / f"{backend}.pt")
    env = dict(os.environ)
    env["VLLM_XPU_KDA_PREFILL_BACKEND"] = backend
    env.setdefault("PYTHONPATH", os.getcwd())
    done = subprocess.run([sys.executable,
                           os.path.abspath(__file__), out_path],
                          env=env,
                          capture_output=True,
                          text=True)
    if done.returncode != 0 and "has no FlashKDA prefill" in done.stderr:
        pytest.skip("this build has no FlashKDA prefill")
    assert done.returncode == 0, done.stderr
    return torch.load(out_path)


def _flash_device():
    if not torch.xpu.is_available():
        return False
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    return torch.ops._xpu_C.is_bmg(torch.xpu.current_device())


requires_flash = pytest.mark.skipif(
    not _flash_device(), reason="the FlashKDA pipeline runs on BMG only")


def _assert_case(name, actual, expected, tol=2e-2):
    for key in ("out", "final", "ckpt"):
        if key in expected:
            assert torch.isfinite(actual[key]).all(), f"{name}/{key}"
            torch.testing.assert_close(
                actual[key],
                expected[key],
                atol=tol,
                rtol=tol,
                msg=lambda m, n=name, k=key: f"{n}/{k} mismatch\n{m}")


@pytest.fixture(scope="module")
def flash_results(tmp_path_factory):
    return _collect("flash", tmp_path_factory.mktemp("flash"))


@requires_flash
@pytest.mark.parametrize("name", sorted(CASES))
@torch.inference_mode()
def test_flash_matches_reference(name, flash_results):
    from tests.kda.test_kda import ref_prefill
    seed = sorted(dict(CASES, **LONG_CASES)).index(name)
    t = _build(CASES[name], seed)
    actual = flash_results[name]
    assert actual["flash_ran"], name
    ref_out, ref_final, ref_ckpt = ref_prefill(
        t["q"], t["k"], t["v"], t["raw_g"], t["raw_beta"], t["A_log"],
        t["dt_bias"], t["scale"], t["lb"], t["l2norm"], t["cu"],
        t["initial"], t["offsets"])
    # The output rows of `v` itself were overwritten by the kernel; the
    # reference ran on the original values rebuilt from the seed.
    expected = {"out": ref_out.unsqueeze(0).cpu()}
    if t["final"] is not None:
        expected["final"] = ref_final.cpu()
    if t["ckpt"] is not None:
        ckpt = torch.full(t["ckpt"].shape, 7.0, device=DEVICE)
        for n, state in ref_ckpt.items():
            ckpt[n] = state
        expected["ckpt"] = ckpt.cpu()
    scale = max(1.0, CASES[name].get("value_scale", 1.0))
    actual = {k: v / scale for k, v in actual.items() if k != "flash_ran"}
    expected = {k: v / scale for k, v in expected.items()}
    _assert_case(name, actual, expected)


@requires_flash
def test_flash_matches_the_serial_backend(flash_results, tmp_path):
    serial = _collect("serial", tmp_path)
    assert serial.keys() == flash_results.keys()
    for name, expected in serial.items():
        assert flash_results[name]["flash_ran"], name
        assert not expected["flash_ran"], name
        scale = max(1.0, dict(CASES, **LONG_CASES)[name].get(
            "value_scale", 1.0))
        _assert_case(name,
                     {k: v / scale
                      for k, v in flash_results[name].items()
                      if k != "flash_ran"},
                     {k: v / scale
                      for k, v in expected.items() if k != "flash_ran"})


def _auto_backend():
    return os.environ.get("VLLM_XPU_KDA_PREFILL_BACKEND", "auto") == "auto"


@pytest.fixture(scope="module")
def _require_flash_build():
    env = dict(os.environ)
    env["VLLM_XPU_KDA_PREFILL_BACKEND"] = "flash"
    env.setdefault("PYTHONPATH", os.getcwd())
    code = (
        "import torch, vllm_xpu_kernels._xpu_C\n"
        "t = torch.zeros(1, 1, 1, 64, dtype=torch.bfloat16, device='xpu')\n"
        "o = torch.empty_like(t)\n"
        "try:\n"
        "    torch.ops._xpu_C.kda_prefill(o, t, t, t, t,\n"
        "        torch.zeros(1, 1, 1, dtype=torch.bfloat16, device='xpu'),\n"
        "        torch.zeros(1, device='xpu'), None, 1.0, None, True,\n"
        "        torch.tensor([0, 1], dtype=torch.int32, device='xpu'),\n"
        "        None, None)\n"
        "except RuntimeError as e:\n"
        "    if 'has no FlashKDA prefill' in str(e):\n"
        "        raise SystemExit(2)\n"
        "    raise\n"
    )
    done = subprocess.run([sys.executable, "-c", code],
                          env=env,
                          capture_output=True,
                          text=True)
    if done.returncode == 2:
        pytest.skip("this build has no FlashKDA prefill")
    assert done.returncode == 0, done.stderr


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@pytest.mark.parametrize("lower_bound", [-5.0, -1.0, -5.5, None])
@torch.inference_mode()
def test_auto_backend_selection(_require_flash_build, lower_bound):
    """Every gate takes FlashKDA, including steeper bounds and softplus."""
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    from tests.kda.test_kda import ref_prefill
    t = _build(dict(lens=(300, 200), offsets=(256, 64)), 0)
    names = _kernels(lambda: _call(t, lower_bound))
    assert any(FLASH_KERNEL in n for n in names)
    ref_out, ref_final, _ = ref_prefill(t["q"], t["k"], t["v"], t["raw_g"],
                                        t["raw_beta"], t["A_log"],
                                        t["dt_bias"], t["scale"], lower_bound,
                                        True, t["cu"], t["initial"], None)
    torch.testing.assert_close(t["out"][0].float(), ref_out, atol=6e-2,
                               rtol=6e-2)
    torch.testing.assert_close(t["final"].float(), ref_final, atol=6e-2,
                               rtol=6e-2)


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@pytest.mark.parametrize("lower_bound", [-5.0, None])
@pytest.mark.parametrize(
    "lens, flash",
    [
        # A prompt among decodes averages below the thresholds.
        ((1, ) * 40 + (800, ) + (1, ) * 40, True),
        # Fewer than 64 tokens beyond one per sequence.
        ((1, ) * 64 + (60, ), False),
        # Mostly decodes: below 3 tokens per sequence.
        ((1, ) * 200 + (300, ), False),
        ((2, ) * 64, False),
        # The boundaries of the mixed-step clause, where the average rule
        # alone runs serially: exactly 64 tokens beyond one per sequence at
        # 3 tokens per sequence, one token fewer, 3 tokens per sequence with
        # a long prompt, and 4 per sequence with only 39 beyond one.
        ((1, ) * 31 + (65, ), True),
        ((1, ) * 30 + (64, ), False),
        ((1, ) * 80 + (400, ) + (1, ) * 80, True),
        ((1, ) * 10 + (40, ), False),
    ])
@torch.inference_mode()
def test_auto_backend_selection_mixed(_require_flash_build, lens, flash,
                                      lower_bound):
    """Steps mixing prompts with decodes take FlashKDA from 64 tokens beyond
    one per sequence and 3 tokens per sequence on average."""
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    from tests.kda.test_kda import ref_prefill
    t = _build(dict(lens=lens), 0)
    names = _kernels(lambda: _call(t, lower_bound))
    assert any(FLASH_KERNEL in n for n in names) == flash
    ref_out, ref_final, _ = ref_prefill(t["q"], t["k"], t["v"], t["raw_g"],
                                        t["raw_beta"], t["A_log"],
                                        t["dt_bias"], t["scale"], lower_bound,
                                        True, t["cu"], t["initial"], None)
    torch.testing.assert_close(t["out"][0].float(), ref_out, atol=6e-2,
                               rtol=6e-2)
    torch.testing.assert_close(t["final"].float(), ref_final, atol=6e-2,
                               rtol=6e-2)


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@torch.inference_mode()
def test_flash_runs_in_a_graph():
    """No host synchronization: the replay of a captured call (captured on
    zeroed inputs, including `cu_seqlens`) matches the reference."""
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    from tests.kda.test_kda import ref_prefill
    from tests.utils import run_with_xpu_graph
    t = _build(dict(lens=(130, 200, 0, 77)), 0)
    T, H, D = t["q"].shape[1:]

    def run(q, k, v, raw_g, raw_beta, cu, initial):
        out = torch.empty(1, T, H, D, dtype=torch.bfloat16, device=DEVICE)
        final = torch.empty_like(initial)
        torch.ops._xpu_C.kda_prefill(out, q, k, v, raw_g, raw_beta,
                                     t["A_log"], t["dt_bias"], t["scale"],
                                     LOWER_BOUND, True, cu, initial, final)
        return out, final

    out, final = run_with_xpu_graph(
        run, [t[n] for n in ("q", "k", "v", "raw_g", "raw_beta", "cu")] +
        [t["initial"]])
    ref_out, ref_final, _ = ref_prefill(t["q"], t["k"], t["v"], t["raw_g"],
                                        t["raw_beta"], t["A_log"],
                                        t["dt_bias"], t["scale"], LOWER_BOUND,
                                        True, t["cu"], t["initial"], None)
    torch.testing.assert_close(out[0].float(), ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(final, ref_final, atol=2e-2, rtol=2e-2)


def _build_large_value(per_token_logit, value):
    """One 128-token sequence of unit keys with beta ~ 1 and one large value.

    With the bounded gate at -5 and `A_log = 0`, a gate logit of -1.1 decays
    by ~-1.25 per token (~-20 over a tile, ~-80 over 64 tokens) and -1.49 by
    ~-0.92. A state update that multiplies the values by exp(-G) before
    applying the decay overflows fp32 on these inputs.
    """
    T, H, D = 128, 4, 128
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
        scale=D**-0.5,
        l2norm=True,
        cu=torch.tensor([0, T], dtype=torch.int32, device=DEVICE),
        initial=(torch.randn(1, H, D, D, generator=gen) * 0.1).to(DEVICE),
        final=torch.zeros(1, H, D, D, device=DEVICE),
        ckpt=torch.zeros(1, H, D, D, device=DEVICE),
        offsets=torch.tensor([64], dtype=torch.int32, device=DEVICE),
        lb=LOWER_BOUND,
    )


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@pytest.mark.parametrize("logit,value", [(-1.1, 2.0**17), (-1.49, 2.0**45)])
@torch.inference_mode()
def test_flash_large_value(_require_flash_build, logit, value):
    """Errors scale with the large value, so they are compared relative to the
    largest magnitude of the reference."""
    from tests.kda.test_kda import ref_prefill
    t = _build_large_value(logit, value)
    names = _kernels(lambda: _call(t))
    assert any(FLASH_KERNEL in n for n in names)
    ref_out, ref_final, ref_ckpt = ref_prefill(
        t["q"], t["k"], t["v"], t["raw_g"], t["raw_beta"], t["A_log"],
        t["dt_bias"], t["scale"], LOWER_BOUND, True, t["cu"], t["initial"],
        t["offsets"])
    for name, act, ref in (("out", t["out"][0].float(), ref_out),
                           ("final", t["final"], ref_final),
                           ("ckpt", t["ckpt"][0], ref_ckpt[0])):
        assert torch.isfinite(act).all(), name
        err = (act - ref).abs().max() / ref.abs().max()
        assert err < 2e-2, f"{name}: relative error {err}"


def _edge_inputs(T, H, D, *, k=None, q=None, v=None, raw_g=0.0, raw_beta=0.0,
                 a_log=0.0, initial=None, l2norm=True):
    """One sequence of constant (or given) inputs for the edge-case tests."""

    def full(value, *shape, dtype=torch.bfloat16):
        if isinstance(value, torch.Tensor):
            return value.to(DEVICE, dtype)
        return torch.full(shape, value, dtype=dtype, device=DEVICE)

    return dict(
        out=torch.full((1, T, H, D), 5.0, dtype=torch.bfloat16,
                       device=DEVICE),
        q=full(0.1 if q is None else q, 1, T, H, D),
        k=full(0.1 if k is None else k, 1, T, H, D),
        v=full(0.1 if v is None else v, 1, T, H, D),
        raw_g=full(raw_g, 1, T, H, D),
        raw_beta=full(raw_beta, 1, T, H),
        A_log=torch.full((H, ), a_log, device=DEVICE),
        dt_bias=None,
        scale=D**-0.5,
        l2norm=l2norm,
        cu=torch.tensor([0, T], dtype=torch.int32, device=DEVICE),
        initial=(torch.zeros(1, H, D, D, device=DEVICE)
                 if initial is None else initial),
        final=torch.full((1, H, D, D), 7.0, device=DEVICE),
        ckpt=None,
        offsets=None,
        lb=None,
    )


def _ref(t):
    from tests.kda.test_kda import ref_prefill
    out, final, _ = ref_prefill(t["q"], t["k"], t["v"], t["raw_g"],
                                t["raw_beta"], t["A_log"], t["dt_bias"],
                                t["scale"], t["lb"], t["l2norm"], t["cu"],
                                t["initial"], None)
    return out, final


def _assert_rel(name, act, ref, tol=2e-2):
    assert torch.isfinite(act).all(), name
    err = (act.float() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)
    assert err < tol, f"{name}: relative error {err}"


def _large_key_inputs(lb):
    """Unnormalized keys of 16384 in one channel with a decay of ~80 nats per
    16-token tile (softplus logit 4.97, or the saturated bound of -5), inside
    the factorized range: k * 2^-G would overflow bf16. A tiny beta keeps the
    recurrence itself finite."""
    T, H, D = 64, 2, 128
    k = torch.zeros(1, T, H, D)
    k[..., 0] = 16384.0
    t = _edge_inputs(T, H, D, k=k, raw_g=4.97 if lb is None else 20.0,
                     raw_beta=-30.0, l2norm=False)
    t["lb"] = lb
    return t


def _flat_key_inputs(lb):
    """Unnormalized keys of 4 in every channel, a nearly flat gate (logit -10)
    and beta 0.5: beta |k|^2 = 1024, so (I + L)^-1 grows like 1024^15 over a
    tile. v and the state are zero, so the exact result is zero."""
    T, H, D = 32, 2, 128
    t = _edge_inputs(T, H, D, k=4.0, v=0.0, raw_g=-10.0, l2norm=False)
    t["lb"] = lb
    return t


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@pytest.mark.parametrize("lower_bound", [None, LOWER_BOUND])
@pytest.mark.parametrize("build", [_large_key_inputs, _flat_key_inputs])
@torch.inference_mode()
def test_without_l2norm_runs_serially(_require_flash_build, build,
                                      lower_bound):
    """Without L2-normalized keys FlashKDA can overflow for every gate (the
    factorized operand k * 2^-G, or the tile's inverse), so `auto` keeps
    those prefills token-serial."""
    t = build(lower_bound)
    names = _kernels(lambda: _call(t))
    assert not any(FLASH_KERNEL in n for n in names)
    ref_out, ref_final = _ref(t)
    out = t["out"][0].float()
    assert torch.isfinite(out).all() and torch.isfinite(t["final"]).all()
    if ref_out.abs().max() == 0:
        assert (out == 0).all() and (t["final"] == 0).all()
    else:
        _assert_rel("out", out, ref_out)
        _assert_rel("final", t["final"], ref_final)


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@torch.inference_mode()
def test_flash_softplus_with_huge_a_log(_require_flash_build):
    """exp(A_log) close to the fp32 maximum and a very negative gate logit:
    the true decay is ~4.5 nats per token, but exp(A_log) * log2(e) alone
    overflows, so the gate has to be formed in nats. With zero keys the
    output only reads the decaying initial state, which flooring the
    overflowed gate would erase."""
    T, H, D = 16, 2, 128
    t = _edge_inputs(T, H, D, k=0.0, raw_g=-87.0, a_log=88.5)
    t["q"] = torch.randn(1, T, H, D, device=DEVICE).to(torch.bfloat16)
    t["initial"] = torch.randn(1, H, D, D, device=DEVICE)
    names = _kernels(lambda: _call(t))
    assert any(FLASH_KERNEL in n for n in names)
    ref_out, ref_final = _ref(t)
    assert ref_out.abs().max() > 0 and ref_final.abs().max() > 0
    _assert_rel("out", t["out"][0], ref_out)
    _assert_rel("final", t["final"], ref_final)


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@torch.inference_mode()
def test_flash_bounded_gate_with_huge_a_log(_require_flash_build):
    """exp(A_log) close to the fp32 maximum with a zero gate logit under the
    bound -5: the gate is -5 * sigmoid(0) = -2.5 nats per token, but
    exp(A_log) * log2(e) alone overflows and would make the scaled logit
    inf * 0 = NaN."""
    T, H, D = 16, 2, 128
    t = _edge_inputs(T, H, D, raw_g=0.0, a_log=88.5)
    t["lb"] = LOWER_BOUND
    t["q"] = torch.randn(1, T, H, D, device=DEVICE).to(torch.bfloat16)
    t["k"] = torch.randn(1, T, H, D, device=DEVICE).to(torch.bfloat16)
    t["initial"] = torch.randn(1, H, D, D, device=DEVICE)
    names = _kernels(lambda: _call(t))
    assert any(FLASH_KERNEL in n for n in names)
    ref_out, ref_final = _ref(t)
    assert torch.isfinite(ref_out).all() and ref_final.abs().max() > 0
    _assert_rel("out", t["out"][0], ref_out)
    _assert_rel("final", t["final"], ref_final)


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@torch.inference_mode()
def test_flash_bounded_gate_with_huge_a_log_and_tiny_logit(
        _require_flash_build):
    """The same exp(A_log) with a logit of -1.5e-38 (a tiny dt_bias): the
    logit a * x = -4.08 leaves the sigmoid unsaturated, so the gate is
    -5 * sigmoid(-4.08) = -0.083 nats per token (decay 0.9206), which a
    clamped log2-domain coefficient would get wrong. Zero keys and a state
    of ones make the final state the decay itself (0.9206^16 = 0.266)."""
    T, H, D = 16, 2, 128
    t = _edge_inputs(T, H, D, k=0.0, raw_g=0.0, a_log=88.5,
                     initial=torch.ones(1, H, D, D, device=DEVICE))
    t["lb"] = LOWER_BOUND
    t["dt_bias"] = torch.full((H * D, ), -1.5e-38, device=DEVICE)
    names = _kernels(lambda: _call(t))
    assert any(FLASH_KERNEL in n for n in names)
    ref_out, ref_final = _ref(t)
    torch.testing.assert_close(ref_final,
                               torch.full_like(ref_final, 0.2661),
                               atol=1e-3, rtol=0)
    _assert_rel("out", t["out"][0], ref_out)
    _assert_rel("final", t["final"], ref_final)


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@torch.inference_mode()
def test_flash_softplus_propagates_nan_gates(_require_flash_build):
    """A NaN gate poisons its head from its tile on, as in the token-serial
    kernel, instead of being floored to a finite decay."""
    from tests.kda.test_kda import ref_prefill
    t = _build(dict(lens=(100, 64), lb=None, offsets=None), 3)
    t["raw_g"][0, 40, 1] = float("nan")
    names = _kernels(lambda: _call(t))
    assert any(FLASH_KERNEL in n for n in names)
    ref_out, ref_final, _ = ref_prefill(t["q"], t["k"], t["v"], t["raw_g"],
                                        t["raw_beta"], t["A_log"],
                                        t["dt_bias"], t["scale"], None, True,
                                        t["cu"], t["initial"], None)
    out = t["out"][0].float()
    ref_nan = torch.isnan(ref_out)
    assert ref_nan.any()
    assert torch.isnan(out[ref_nan]).all()
    assert torch.isnan(t["final"][0, 1]).all()
    # Tiles before the NaN one, the other heads and the other sequence are
    # unaffected.
    clean = torch.ones_like(ref_nan)
    clean[32:100, 1] = False
    torch.testing.assert_close(out[clean], ref_out[clean], atol=2e-2,
                               rtol=2e-2)
    torch.testing.assert_close(t["final"][1], ref_final[1], atol=2e-2,
                               rtol=2e-2)
    torch.testing.assert_close(t["final"][0, 0], ref_final[0, 0], atol=2e-2,
                               rtol=2e-2)


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@torch.inference_mode()
def test_flash_softplus_near_max_state(_require_flash_build):
    """An fp32 state above the largest finite bf16 must not become inf - inf
    in the precise hi/lo products: with zero q and k the output is exactly 0
    and the state only decays."""
    T, H, D = 48, 2, 128
    initial = torch.full((1, H, D, D), 3.4e38, device=DEVICE)
    t = _edge_inputs(T, H, D, q=0.0, k=0.0, v=0.5, raw_g=0.0,
                     initial=initial)
    names = _kernels(lambda: _call(t))
    assert any(FLASH_KERNEL in n for n in names)
    _, ref_final = _ref(t)
    assert (t["out"] == 0).all()
    _assert_rel("final", t["final"], ref_final)


@requires_flash
@pytest.mark.skipif(not _auto_backend(), reason="needs the auto backend")
@torch.inference_mode()
def test_flash_scratch_budget_at_many_heads(_require_flash_build):
    """At 640 heads a 64-tile segment would need ~540 MiB of scratch; the
    512 MiB budget is a hard cap, so segments shrink below 64 tiles (60
    here) and the call stays within it."""
    from tests.kda.test_kda import ref_prefill
    t = _build(dict(lens=(1024, ), H=640, offsets=None), 0)
    torch.xpu.synchronize()
    torch.xpu.reset_peak_memory_stats()
    base = torch.xpu.memory_allocated()
    names = _kernels(lambda: _call(t))
    peak = torch.xpu.max_memory_allocated() - base
    assert any(FLASH_KERNEL in n for n in names)
    assert peak <= (512 + 8) << 20, f"scratch peak {peak >> 20} MiB"
    ref_out, ref_final, _ = ref_prefill(t["q"], t["k"], t["v"], t["raw_g"],
                                        t["raw_beta"], t["A_log"],
                                        t["dt_bias"], t["scale"], t["lb"],
                                        True, t["cu"], t["initial"], None)
    _assert_case("many_heads", {
        "out": t["out"].float().cpu(),
        "final": t["final"].cpu()
    }, {
        "out": ref_out.unsqueeze(0).cpu(),
        "final": ref_final.cpu()
    })


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
def test_unknown_backend_is_rejected(tmp_path):
    env = dict(os.environ)
    env["VLLM_XPU_KDA_PREFILL_BACKEND"] = "chunk"
    env.setdefault("PYTHONPATH", os.getcwd())
    done = subprocess.run(
        [sys.executable,
         os.path.abspath(__file__),
         str(tmp_path / "rejected.pt")],
        env=env,
        capture_output=True,
        text=True)
    assert done.returncode != 0
    assert "auto, flash or serial" in done.stderr


def _unsupported_worker():
    """Forces the FlashKDA backend on fp16 activations it cannot run, with a
    `final_state` the prefill would otherwise use as its working buffer."""
    import vllm_xpu_kernels._xpu_C  # noqa: F401
    t = _build(dict(lens=(256, ), offsets=(128, )), 0)
    t = {
        name: value.half() if name in ("q", "k", "v", "raw_g", "out") else value
        for name, value in t.items()
    }
    before = {name: t[name].clone() for name in ("out", "final", "ckpt")}
    try:
        _call(t)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
    else:
        sys.exit("the forced FlashKDA backend accepted fp16 activations")
    for name, value in before.items():
        assert torch.equal(t[name], value), f"{name} was written"


@pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU")
def test_forced_flash_rejects_before_writing():
    env = dict(os.environ)
    env["VLLM_XPU_KDA_PREFILL_BACKEND"] = "flash"
    env.setdefault("PYTHONPATH", os.getcwd())
    done = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--unsupported"],
        env=env,
        capture_output=True,
        text=True)
    if "has no FlashKDA prefill" in done.stderr:
        pytest.skip("this build has no FlashKDA prefill")
    assert done.returncode == 0, done.stderr
    assert "VLLM_XPU_KDA_PREFILL_BACKEND=flash" in done.stderr


if __name__ == "__main__":
    if sys.argv[1] == "--unsupported":
        _unsupported_worker()
    else:
        _worker(sys.argv[1])
