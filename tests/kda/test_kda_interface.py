# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``vllm_xpu_kernels.kda_interface``: availability probing, the inputs it
rejects before launching anything, and the three entry points against the
references in test_kda.py.

The probing and rejection tests mock ``torch.ops._xpu_C`` and run without an
XPU or a KDA-enabled build.
"""

import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_xpu_kernels import kda_interface as kda
from vllm_xpu_kernels.kda_interface import KDAUnsupportedError


@pytest.fixture(autouse=True)
def _fresh_probe():
    kda._op_unavailable_reason.cache_clear()
    yield
    kda._op_unavailable_reason.cache_clear()


def _fake_op(name, calls, args=None):
    args = kda._SCHEMAS[name] if args is None else args
    schema = SimpleNamespace(
        arguments=[
            SimpleNamespace(
                name=n,
                type=t,
                alias_info=SimpleNamespace(is_write=True) if w else None)
            for n, t, w in args
        ],
        returns=[],
    )

    def op(*args):
        calls.append(name)

    op.default = SimpleNamespace(_schema=schema)
    return op


def _mock_ops(monkeypatch, **ops):
    monkeypatch.setattr(kda, "_XPU_C_MISSING", None)
    monkeypatch.setattr(torch.ops, "_xpu_C", SimpleNamespace(**ops))


@pytest.fixture
def launches(monkeypatch):
    """Both ops registered with the expected schemas; records launches."""
    calls = []
    _mock_ops(monkeypatch,
              kda_prefill=_fake_op("kda_prefill", calls),
              kda_recurrent=_fake_op("kda_recurrent", calls))
    return calls


# ---------------------------------------------------------------------------
# Inputs (CPU unless a device is given)
# ---------------------------------------------------------------------------

H, D = 2, 32
SENTINEL = 7.0


def _prefill_args(T=3, K=D, V=D, dtype=torch.bfloat16, device="cpu"):
    act = dict(dtype=dtype, device=device)
    return dict(
        q=torch.randn(1, T, H, K, **act),
        k=torch.randn(1, T, H, K, **act),
        v=torch.randn(1, T, H, V, **act),
        raw_g=torch.randn(1, T, H, K, **act),
        raw_beta=torch.randn(1, T, H, **act),
        A_log=torch.rand(H, device=device),
        g_bias=torch.randn(H * K, device=device),
        initial_state=torch.zeros(1, H, V, K, device=device),
        output_final_state=True,
        cu_seqlens=torch.tensor([0, T], dtype=torch.int32, device=device),
        out=torch.full((1, T, H, V), SENTINEL, **act),
    )


def _recurrent_args(T=3, K=D, V=D, dtype=torch.bfloat16, device="cpu"):
    args = _prefill_args(T, K, V, dtype, device)
    for name in ("initial_state", "output_final_state"):
        del args[name]
    args["dt_bias"] = args.pop("g_bias")
    args.update(
        lower_bound=None,
        initial_state=torch.full((4, H, V, K), SENTINEL, device=device),
        cu_seqlens=torch.arange(T + 1, dtype=torch.int32, device=device),
        ssm_state_indices=torch.arange(T, dtype=torch.int32, device=device),
    )
    return args


def _packed_args(B=3, K=D, V=D, dtype=torch.bfloat16, device="cpu"):
    args = _recurrent_args(B, K, V, dtype, device)
    q, k, v = (args.pop(n) for n in ("q", "k", "v"))
    for name in ("cu_seqlens", "ssm_state_indices"):
        del args[name]
    args.update(
        mixed_qkv=torch.cat([x.flatten(2)[0] for x in (q, k, v)], dim=-1),
        state_indices=torch.arange(B, dtype=torch.int32, device=device),
    )
    return args


ENTRIES = {
    "chunk_kda_with_fused_gate": _prefill_args,
    "fused_recurrent_kda": _recurrent_args,
    "fused_recurrent_kda_packed_decode": _packed_args,
}


def _assert_untouched(args):
    assert (args["out"] == SENTINEL).all()
    if "ssm_state_indices" in args or "state_indices" in args:
        assert (args["initial_state"] == SENTINEL).all()


# ---------------------------------------------------------------------------
# Import and availability
# ---------------------------------------------------------------------------


def test_import_is_standalone():
    """Importable on its own, without vLLM or Triton."""
    code = ("import sys\n"
            "import vllm_xpu_kernels.kda_interface as m\n"
            "assert callable(m.chunk_kda_with_fused_gate)\n"
            "bad = sorted(n for n in sys.modules\n"
            "             if n.split('.')[0] in ('vllm', 'triton'))\n"
            "assert not bad, bad\n")
    subprocess.run([sys.executable, "-c", code], check=True)


def _import_interface(setup):
    code = (f"{setup}\n"
            "import vllm_xpu_kernels.kda_interface as m\n"
            "print(m.prefill_unavailable_reason())\n")
    return subprocess.run([sys.executable, "-c", code],
                          capture_output=True,
                          text=True)


def test_import_without_extension():
    """A build without _xpu_C imports and reports the ops unavailable."""
    result = _import_interface(
        "import sys; sys.modules['vllm_xpu_kernels._xpu_C'] = None")
    assert result.returncode == 0, result.stderr
    assert "_xpu_C is not built" in result.stdout


def test_import_with_broken_extension():
    """An extension that fails to load is not mistaken for a missing one."""
    result = _import_interface(
        "import sys\n"
        "class Broken:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'vllm_xpu_kernels._xpu_C':\n"
        "            raise ImportError('undefined symbol: kda')\n"
        "sys.meta_path.insert(0, Broken())")
    assert result.returncode != 0
    assert "undefined symbol: kda" in result.stderr


def test_extension_registration():
    """Importing the interface registers the ops it probes."""
    if kda._XPU_C_MISSING is not None:
        pytest.skip("built without _xpu_C")
    registered = hasattr(torch.ops._xpu_C, "kda_prefill")
    assert hasattr(torch.ops._xpu_C, "kda_recurrent") == registered
    assert kda.is_prefill_available() == registered
    assert kda.is_recurrent_available() == registered
    if not registered:
        assert "KDA_KERNELS_ENABLED" in kda.prefill_unavailable_reason()


def _assert_all_rejected(match):
    for name, make in ENTRIES.items():
        args = make()
        with pytest.raises(KDAUnsupportedError, match=match):
            getattr(kda, name)(**args)
        _assert_untouched(args)


def test_missing_extension(monkeypatch):
    monkeypatch.setattr(kda, "_XPU_C_MISSING",
                        "No module named 'vllm_xpu_kernels._xpu_C'")
    assert not kda.is_prefill_available()
    assert not kda.is_recurrent_available()
    _assert_all_rejected("_xpu_C is not built")


def test_kda_disabled_build(monkeypatch):
    """A KDA_KERNELS_ENABLED=OFF build registers neither op."""
    _mock_ops(monkeypatch)
    assert not kda.is_prefill_available()
    assert not kda.is_recurrent_available()
    _assert_all_rejected("KDA_KERNELS_ENABLED")


def test_missing_prefill_op(monkeypatch):
    calls = []
    _mock_ops(monkeypatch, kda_recurrent=_fake_op("kda_recurrent", calls))
    assert not kda.is_prefill_available()
    assert kda.is_recurrent_available()
    with pytest.raises(KDAUnsupportedError, match="kda_prefill"):
        kda.chunk_kda_with_fused_gate(**_prefill_args())
    assert not calls


@pytest.mark.parametrize("change", ["old", "extra", "renamed", "not_written"])
@pytest.mark.parametrize("name", ["kda_prefill", "kda_recurrent"])
def test_incompatible_schema(monkeypatch, name, change):
    """Any difference from the expected schema, not only a missing trailing
    argument, makes the op unavailable."""
    args = list(kda._SCHEMAS[name])
    if change == "old":
        args = args[:-1]
    elif change == "extra":
        args.append(("workspace", "Optional[Tensor]", True))
    elif change == "renamed":
        args[3] = ("value", *args[3][1:])
    else:
        args[0] = (args[0][0], args[0][1], False)
    calls = []
    _mock_ops(monkeypatch, **{name: _fake_op(name, calls, args)})
    reason = kda._op_unavailable_reason(name)
    assert reason is not None and "incompatible schema" in reason


# ---------------------------------------------------------------------------
# Rejections, all before any launch or write
# ---------------------------------------------------------------------------


def _strided_state(t):
    """``t``'s shape with rows that are not dense (padded channels)."""
    return torch.full((*t.shape[:-1], t.shape[-1] + 8),
                      SENTINEL,
                      dtype=t.dtype,
                      device=t.device)[..., :t.shape[-1]]


UNSUPPORTED = {
    "extra_kwargs": ("chunk_kda_with_fused_gate", "unsupported arguments",
                     lambda a: a.update(chunk_size=64)),
    "no_cu_seqlens": ("chunk_kda_with_fused_gate", "cu_seqlens",
                      lambda a: a.update(cu_seqlens=None)),
    "fuse_gate_false":
    ("fused_recurrent_kda", "fuse_gate", lambda a: a.update(fuse_gate=False)),
    "head_dim": ("fused_recurrent_kda", "head dim 48",
                 lambda a: a.update(_recurrent_args(K=48, V=48))),
    "batch": ("chunk_kda_with_fused_gate", "batch 2",
              lambda a: a.update({
                  n: torch.cat([a[n]] * 2)
                  for n in ("q", "k", "v", "raw_g", "raw_beta", "out")
              })),
    "mixed_dtype": ("fused_recurrent_kda", "mixed activation dtypes",
                    lambda a: a.update(k=a["k"].half())),
    "activation_dtype":
    ("chunk_kda_with_fused_gate", "activation dtype", lambda a: a.update(
        {n: a[n].double()
         for n in ("q", "k", "v", "raw_g", "out")})),
    "positive_lower_bound": ("fused_recurrent_kda", "lower_bound",
                             lambda a: a.update(lower_bound=1.0)),
    "underflow_lower_bound": ("fused_recurrent_kda", "lower_bound",
                              lambda a: a.update(lower_bound=-1e-50)),
    "neg_inf_lower_bound": ("chunk_kda_with_fused_gate", "lower_bound",
                            lambda a: a.update(lower_bound=float("-inf"))),
    "nan_lower_bound": ("fused_recurrent_kda", "lower_bound",
                        lambda a: a.update(lower_bound=float("nan"))),
    "out_dtype": ("chunk_kda_with_fused_gate", "out must have dtype",
                  lambda a: a.update(out=a["out"].float())),
    "recurrent_state_dtype":
    ("fused_recurrent_kda", "initial_state dtype",
     lambda a: a.update(initial_state=a["initial_state"].half())),
    "recurrent_state_layout":
    ("fused_recurrent_kda", "not dense",
     lambda a: a.update(initial_state=_strided_state(a["initial_state"]))),
    "recurrent_state_overlap":
    ("fused_recurrent_kda", "not dense", lambda a: a.update(initial_state=a[
        "initial_state"][:1].expand(4, -1, -1, -1))),
    "checkpoint_layout":
    ("chunk_kda_with_fused_gate", "checkpoint_state",
     lambda a: a.update(checkpoint_state=_strided_state(a["initial_state"]),
                        checkpoint_offsets=torch.zeros(1, dtype=torch.int32))),
    # The Triton function ignores a checkpoint_state without offsets.
    "checkpoint_without_offsets":
    ("chunk_kda_with_fused_gate", "without checkpoint_offsets",
     lambda a: a.update(checkpoint_state=torch.full((1, H, D, D), SENTINEL))),
    "cpu": ("chunk_kda_with_fused_gate", "not XPU", lambda a: None),
}


def _non_square(name):
    make = ENTRIES[name]
    return (name, "non-square heads", lambda a: a.update(make(K=D, V=D // 2)))


for _name in ENTRIES:
    UNSUPPORTED[f"non_square_{_name}"] = _non_square(_name)


@pytest.mark.parametrize("case", list(UNSUPPORTED))
def test_unsupported_inputs(launches, case):
    name, match, edit = UNSUPPORTED[case]
    args = ENTRIES[name]()
    edit(args)
    with pytest.raises(KDAUnsupportedError, match=match):
        getattr(kda, name)(**args)
    _assert_untouched(args)
    assert not launches


# Malformed arguments the cheap Python guards catch.
INVALID = {
    "q_3d":
    ("fused_recurrent_kda", ValueError, lambda a: a.update(q=a["q"][0])),
    "out_3d": ("chunk_kda_with_fused_gate", ValueError,
               lambda a: a.update(out=a["out"][0])),
    "out_bad_shape": ("chunk_kda_with_fused_gate", ValueError,
                      lambda a: a.update(out=torch.full(
                          (1, 3, H, 16), SENTINEL, dtype=a["out"].dtype))),
    "v_0d": ("chunk_kda_with_fused_gate", ValueError,
             lambda a: a.update(v=torch.tensor(1.0, dtype=a["v"].dtype))),
    "cu_seqlens_0d": ("chunk_kda_with_fused_gate", ValueError,
                      lambda a: a.update(cu_seqlens=torch.tensor(
                          0, dtype=torch.int32))),
    "cu_seqlens_empty": ("chunk_kda_with_fused_gate", ValueError,
                         lambda a: a.update(cu_seqlens=torch.empty(
                             0, dtype=torch.int32))),
    "cu_seqlens_2d_prefill":
    ("chunk_kda_with_fused_gate", ValueError,
     lambda a: a.update(cu_seqlens=a["cu_seqlens"][None])),
    "state_3d": ("fused_recurrent_kda", ValueError,
                 lambda a: a.update(initial_state=a["initial_state"][0])),
    "state_shape": ("fused_recurrent_kda", ValueError,
                    lambda a: a.update(initial_state=torch.full(
                        (4, H, D, 16), SENTINEL))),
    "not_a_tensor": ("chunk_kda_with_fused_gate", TypeError,
                     lambda a: a.update(raw_beta=[0.0])),
    "cu_seqlens_not_a_tensor": ("fused_recurrent_kda", TypeError,
                                lambda a: a.update(cu_seqlens=[0, 1, 2, 3])),
    "A_log_not_a_tensor": ("chunk_kda_with_fused_gate", TypeError,
                           lambda a: a.update(A_log=[0.0, 0.0])),
    "mixed_qkv_width": ("fused_recurrent_kda_packed_decode", ValueError,
                        lambda a: a.update(mixed_qkv=a["mixed_qkv"][:, 1:])),
    "packed_indices":
    ("fused_recurrent_kda_packed_decode", ValueError,
     lambda a: a.update(state_indices=a["state_indices"][:2])),
    "offsets_without_checkpoint":
    ("chunk_kda_with_fused_gate", ValueError, lambda a: a.update(
        checkpoint_offsets=torch.zeros(1, dtype=torch.int32))),
}


@pytest.mark.parametrize("case", list(INVALID))
def test_invalid_inputs(launches, case):
    name, error, edit = INVALID[case]
    args = ENTRIES[name]()
    edit(args)
    with pytest.raises(error):
        getattr(kda, name)(**args)
    _assert_untouched(args)
    assert not launches


def test_packed_cu_seqlens_cache(monkeypatch):
    """The packed decode reads ``arange(n)`` as a view of one shared buffer
    per stream and power-of-two capacity, never replaced once made, and
    keeps no buffer made while a graph is captured (it is only filled on
    replay)."""
    stream = ["a"]
    monkeypatch.setattr(kda, "_ARANGES", {})
    monkeypatch.setattr(kda, "_ARANGE_BUFFERS", {})
    monkeypatch.setattr(kda, "_is_capturing", lambda: False)
    monkeypatch.setattr(kda, "_current_stream", lambda index: stream[0])
    cpu = torch.device("cpu")
    first = kda._arange_int32(5, cpu)
    assert kda._arange_int32(5, cpu) is first
    assert first.tolist() == list(range(5))
    # Every size up to 64 shares one buffer; 65..128 the next one.
    shared = kda._arange_int32(64, cpu)
    assert shared.data_ptr() == first.data_ptr()
    assert shared.tolist() == list(range(64))
    larger = kda._arange_int32(100, cpu)
    assert larger.tolist() == list(range(100))
    assert larger.data_ptr() != first.data_ptr()
    assert kda._arange_int32(65, cpu).data_ptr() == larger.data_ptr()
    stream[0] = "b"
    other = kda._arange_int32(5, cpu)
    assert other.data_ptr() != first.data_ptr()
    assert other.tolist() == list(range(5))
    monkeypatch.setattr(kda, "_is_capturing", lambda: True)
    captured = kda._arange_int32(300, cpu)
    assert captured.tolist() == list(range(300))
    assert kda._arange_int32(300, cpu).data_ptr() != captured.data_ptr()
    assert sorted(kda._ARANGE_BUFFERS) == [("a", 64), ("a", 128), ("b", 64)]
    # The buffers in use were not replaced.
    assert kda._ARANGE_BUFFERS[("a", 64)].data_ptr() == first.data_ptr()


# Malformed arguments only the ops reject: they validate everything before
# writing, so nothing changes.
REJECTED_BY_OP = {
    "k_shape":
    ("chunk_kda_with_fused_gate", lambda a: a.update(k=a["k"][:, :2])),
    "beta_shape": ("fused_recurrent_kda",
                   lambda a: a.update(raw_beta=a["raw_beta"][..., :1])),
    "A_log_size": ("chunk_kda_with_fused_gate",
                   lambda a: a.update(A_log=a["A_log"].new_zeros(H + 1))),
    "out_shape":
    ("fused_recurrent_kda", lambda a: a.update(out=a["out"][:, :1])),
    "initial_rows":
    ("chunk_kda_with_fused_gate",
     lambda a: a.update(initial_state=a["initial_state"].new_zeros(2, H, D, D))
     ),
    "cu_seqlens_2d": ("fused_recurrent_kda",
                      lambda a: a.update(cu_seqlens=a["cu_seqlens"][None])),
    "accepted_with_1d_indices":
    ("fused_recurrent_kda",
     lambda a: a.update(num_accepted_tokens=a["cu_seqlens"].new_ones(3))),
    "indices_3d": ("fused_recurrent_kda", lambda a: a.update(
        ssm_state_indices=a["ssm_state_indices"][:, None, None])),
    "A_log_device": ("fused_recurrent_kda",
                     lambda a: a.update(A_log=a["A_log"].cpu())),
    "packed_beta_shape": ("fused_recurrent_kda_packed_decode",
                          lambda a: a.update(raw_beta=a["raw_beta"][..., :1])),
}


@pytest.mark.parametrize("case", list(REJECTED_BY_OP))
def test_ops_reject_invalid_inputs(ref, case):
    name, edit = REJECTED_BY_OP[case]
    args = ENTRIES[name](device="xpu")
    edit(args)
    with pytest.raises(RuntimeError) as e:
        getattr(kda, name)(**args)
    assert not isinstance(e.value, KDAUnsupportedError)
    _assert_untouched(args)


def test_index_dtype_is_checked(ref):
    args = _prefill_args(device="xpu")
    args["cu_seqlens"] = args["cu_seqlens"].float()
    with pytest.raises(TypeError, match="cu_seqlens"):
        kda.chunk_kda_with_fused_gate(**args)
    _assert_untouched(args)


def _non_dense_q_in_out(a):
    """q with transposed heads (densified by the wrapper) inside out."""
    T = a["out"].shape[1]
    a["q"] = a["out"].view(1, T, D, H).transpose(2, 3)


def _initial_in_checkpoint(a):
    """A transposed (densified) initial state inside checkpoint_state."""
    a["checkpoint_state"] = torch.full((1, H, D, D), SENTINEL, device="xpu")
    a["checkpoint_offsets"] = torch.zeros(1, dtype=torch.int32, device="xpu")
    a["initial_state"] = a["checkpoint_state"].transpose(-1, -2)


def _int64_cu_seqlens_in_out(a):
    """int64 cu_seqlens (narrowed to int32 by the wrapper) inside out."""
    cu = a["out"].view(-1)[:8].view(torch.int64)
    cu.copy_(a["cu_seqlens"])
    a["cu_seqlens"] = cu


def _mixed_qkv_in_out(a):
    """Packed rows with an element stride of 2 (densified) around out."""
    B, width = a["mixed_qkv"].shape
    buf = torch.full((B * width * 2, ), SENTINEL, dtype=a["out"].dtype,
                     device="xpu")
    a["mixed_qkv"] = buf.view(B, width * 2)[:, ::2]
    a["out"] = buf[:a["out"].numel()].view(a["out"].shape)


# Inputs the wrapper converts (dtype or layout) that overlap a written
# tensor: the copy would hide the overlap from the op, so the wrapper rejects
# them with the op's error before converting or writing anything.
HIDDEN_ALIASES = {
    "g_bias_in_out": ("chunk_kda_with_fused_gate", "out must not overlap "
                      "dt_bias", lambda a: a.update(
                          g_bias=a["out"].view(-1)[:H * D])),
    "q_in_out": ("chunk_kda_with_fused_gate", "out must not overlap q",
                 _non_dense_q_in_out),
    "cu_seqlens_in_out": ("chunk_kda_with_fused_gate", "out must not overlap "
                          "cu_seqlens", _int64_cu_seqlens_in_out),
    "initial_in_checkpoint": ("chunk_kda_with_fused_gate",
                              "checkpoint_state must not overlap "
                              "initial_state", _initial_in_checkpoint),
    "A_log_in_state": ("fused_recurrent_kda", "state must not overlap A_log",
                       lambda a: a.update(A_log=a["initial_state"].view(-1)
                                          [:2 * H:2])),
    "indices_in_state": ("fused_recurrent_kda", "state must not overlap "
                         "ssm_state_indices", lambda a: a.update(
                             ssm_state_indices=a["initial_state"].view(-1)
                             [:6].view(torch.int64))),
    "beta_in_out": ("fused_recurrent_kda", "out must not overlap q",
                    lambda a: a.update(raw_beta=a["out"][..., 0])),
    "mixed_qkv_in_out": ("fused_recurrent_kda_packed_decode",
                         "out must not overlap q", _mixed_qkv_in_out),
}


@pytest.mark.parametrize("case", list(HIDDEN_ALIASES))
def test_converted_inputs_keep_overlap_checks(ref, case):
    name, message, edit = HIDDEN_ALIASES[case]
    args = ENTRIES[name](device="xpu")
    edit(args)
    before = {n: t.clone() for n, t in args.items()
              if isinstance(t, torch.Tensor)}
    with pytest.raises(RuntimeError, match=message) as e:
        getattr(kda, name)(**args)
    assert not isinstance(e.value, KDAUnsupportedError)
    for n, t in before.items():
        assert torch.equal(args[n], t), f"{n} was written"


# ---------------------------------------------------------------------------
# Numerics and in-place updates on the device
# ---------------------------------------------------------------------------


@pytest.fixture
def ref():
    if not torch.xpu.is_available():
        pytest.skip("requires XPU")
    if not (kda.is_prefill_available() and kda.is_recurrent_available()):
        pytest.skip(kda.prefill_unavailable_reason()
                    or kda.recurrent_unavailable_reason())
    from tests.kda import test_kda
    return test_kda


PREFILL_CASES = {
    "short": ((5, 0, 37, 1), (0, 0, 0, 0)),
    "long": ((256, 1, 0, 320, 128), (128, 0, 0, 192, 128)),
}


@pytest.mark.parametrize("case", list(PREFILL_CASES))
@pytest.mark.parametrize("lower_bound", [None, -5.0])
# Prefill states may use any float dtype, independent of the activations.
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("strided_state", [False, True])
@torch.inference_mode()
def test_chunk_kda_with_fused_gate(ref, case, lower_bound, state_dtype,
                                   strided_state):
    lens, offsets = PREFILL_CASES[case]
    H, D, dtype = 4, 64, torch.bfloat16
    T, N = sum(lens), len(lens)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = ref._make(
        T, H, D, dtype, layout="packed", gate_shift=-2.5 if lower_bound else 0)
    cu = ref._cu(lens)
    initial = (torch.randn(N, H, D, D, device="xpu") * 0.1).to(state_dtype)
    if strided_state:
        initial = _strided_state(initial).copy_(initial)
    initial_before = initial.clone()
    checkpoint_offsets = torch.tensor(offsets, device="xpu")
    checkpoint_state = torch.full((N, H, D, D), SENTINEL, device="xpu")
    v_in = v.clone()

    out, final = kda.chunk_kda_with_fused_gate(
        q, k, v, raw_g, raw_beta, A_log, dt_bias,
        initial_state=initial,
        output_final_state=True,
        lower_bound=lower_bound,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
    )  # yapf: disable

    ref_out, ref_final, ref_ckpt = ref.ref_prefill(q, k, v_in, raw_g,
                                                   raw_beta, A_log, dt_bias,
                                                   D**-0.5, lower_bound, True,
                                                   cu, initial,
                                                   checkpoint_offsets)
    tol = max(ref._tol(dtype), ref._tol(state_dtype))
    # Without `out`, the output goes into `v` (a token-strided view of the
    # packed projection here), as in Triton.
    assert out is v
    assert final.dtype == torch.float32 and final.shape == (N, H, D, D)
    torch.testing.assert_close(out[0].float(), ref_out, atol=tol, rtol=tol)
    torch.testing.assert_close(final, ref_final, atol=tol, rtol=tol)
    for n in range(N):
        if n in ref_ckpt:
            torch.testing.assert_close(checkpoint_state[n],
                                       ref_ckpt[n],
                                       atol=tol,
                                       rtol=tol)
        else:
            assert (checkpoint_state[n] == SENTINEL).all(), n
    torch.testing.assert_close(initial, initial_before, atol=0, rtol=0)


@torch.inference_mode()
def test_chunk_kda_optional_arguments(ref):
    """No states, no bias, no L2 norm, a custom scale and a caller `out`."""
    H, D, dtype = 2, 128, torch.bfloat16
    lens = (3, 9)
    T = sum(lens)
    q, k, v, raw_g, raw_beta, A_log, _ = ref._make(T, H, D, dtype)
    q, k = q * 0.2, k * 0.2
    cu = ref._cu(lens)
    out = torch.empty_like(v)
    result, final = kda.chunk_kda_with_fused_gate(q,
                                                  k,
                                                  v,
                                                  raw_g,
                                                  raw_beta,
                                                  A_log,
                                                  None,
                                                  scale=0.3,
                                                  cu_seqlens=cu,
                                                  out=out)
    assert result is out and final is None
    ref_out, _, _ = ref.ref_prefill(q, k, v, raw_g, raw_beta, A_log, None, 0.3,
                                    None, False, cu, None, None)
    torch.testing.assert_close(out[0].float(), ref_out, atol=6e-2, rtol=6e-2)


@torch.inference_mode()
def test_chunk_kda_without_out_writes_v(ref):
    """Without `out` the output is written into a dense-headed `v`, which is
    returned (Triton's `o = v`); a broadcast `v` gets a new output tensor."""
    H, D, dtype = 2, 64, torch.bfloat16
    lens = (40, 25)
    T = sum(lens)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = ref._make(T, H, D, dtype)
    cu = ref._cu(lens)
    v_in = v.clone()
    expected = torch.empty_like(v)
    kda.chunk_kda_with_fused_gate(q, k, v_in.clone(), raw_g, raw_beta,
                                  A_log, dt_bias, cu_seqlens=cu,
                                  use_qk_l2norm_in_kernel=True, out=expected)
    out, _ = kda.chunk_kda_with_fused_gate(q, k, v, raw_g, raw_beta, A_log,
                                           dt_bias, cu_seqlens=cu,
                                           use_qk_l2norm_in_kernel=True)
    assert out is v
    torch.testing.assert_close(v, expected, atol=0, rtol=0)

    broadcast = v_in[:, :1].expand(1, T, H, D)
    out, _ = kda.chunk_kda_with_fused_gate(q, k, broadcast, raw_g, raw_beta,
                                           A_log, dt_bias, cu_seqlens=cu,
                                           use_qk_l2norm_in_kernel=True)
    assert out is not broadcast and out.data_ptr() != v_in.data_ptr()
    assert torch.equal(v_in[:, :1], broadcast[:, :1])


@pytest.mark.parametrize("mode", ["decode", "spec"])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_fused_recurrent_kda(ref, mode, state_dtype, lower_bound, index_dtype):
    H, D, dtype = 4, 128, torch.bfloat16
    if mode == "decode":
        lens = (1, 1, 1, 1)
        indices = torch.tensor([3, 0, 7, -1], device="xpu")
        accepted = None
    else:
        lens = (3, 3, 3)
        indices = torch.tensor([[1, 2, 3], [4, 0, 6], [8, 9, 10]],
                               device="xpu")
        accepted = torch.tensor([3, 1, 2], device="xpu")
    T = sum(lens)
    q, k, v, raw_g, raw_beta, A_log, dt_bias = ref._make(
        T, H, D, dtype, layout="packed", beta_dtype=torch.float32)
    cu = ref._cu(lens)
    state = (torch.randn(16, H, D, D, device="xpu") * 0.1).to(state_dtype)
    ref_state = state.clone()
    ref_out = torch.empty(1, T, H, D, dtype=dtype, device="xpu")
    storage = state.data_ptr()

    out, returned = kda.fused_recurrent_kda(
        q, k, v, raw_g, raw_beta, A_log, dt_bias, lower_bound, state,
        cu.to(index_dtype), indices.to(index_dtype),
        None if accepted is None else accepted.to(index_dtype))

    assert returned is state and state.data_ptr() == storage
    ref.ref_recurrent(ref_out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                      D**-0.5, lower_bound, True, ref_state, cu, indices,
                      accepted)
    tol = max(ref._tol(dtype), ref._tol(state_dtype))
    torch.testing.assert_close(out, ref_out, atol=tol, rtol=tol)
    torch.testing.assert_close(state, ref_state, atol=tol, rtol=tol)


@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("scale", [None, 0.05])
@pytest.mark.parametrize("non_contiguous_qkv", [False, True])
@torch.inference_mode()
def test_fused_recurrent_kda_packed_decode(ref, lower_bound, scale,
                                           non_contiguous_qkv):
    H, D, B, dtype = 8, 128, 5, torch.bfloat16
    gen = torch.Generator(device="cpu").manual_seed(3)
    # Post-conv QKV is a row-strided view of a wider buffer.
    mixed = (torch.randn(B, 4 * H * D, generator=gen) * 0.5).to("xpu", dtype)
    mixed_qkv = mixed[:, :3 * H * D]
    q, k, v = (mixed[:, i * H * D:(i + 1) * H * D].view(1, B, H, D)
               for i in range(3))
    if non_contiguous_qkv:
        mixed_qkv = mixed_qkv.t().contiguous().t()
        assert mixed_qkv.stride(-1) != 1
    _, _, _, raw_g, raw_beta, A_log, dt_bias = ref._make(B, H, D, dtype)
    state = torch.randn(9, H, D, D, device="xpu") * 0.1
    indices = torch.tensor([2, 4, 0, 6, 8], dtype=torch.int32, device="xpu")
    ref_state = state.clone()
    ref_out = torch.empty(1, B, H, D, dtype=dtype, device="xpu")
    out = torch.empty_like(ref_out)

    result, returned = kda.fused_recurrent_kda_packed_decode(mixed_qkv,
                                                             raw_g,
                                                             raw_beta,
                                                             A_log,
                                                             dt_bias,
                                                             lower_bound,
                                                             state,
                                                             indices,
                                                             scale=scale,
                                                             out=out)

    assert result is out and returned is state
    cu = torch.arange(B + 1, dtype=torch.int32, device="xpu")
    ref.ref_recurrent(ref_out, q, k, v, raw_g, raw_beta, A_log, dt_bias, scale
                      or D**-0.5, lower_bound, True, ref_state, cu, indices,
                      None)
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(state, ref_state, atol=6e-2, rtol=6e-2)


# int64 values that wrap to valid int32 slots, columns or bounds.
WRAPS_TO_1 = 2**32 + 1
WRAPS_TO_3 = -(2**32) + 3


def _recurrent_inputs(ref, T, num_slots, seed=0):
    H, D = 2, 64
    q, k, v, raw_g, raw_beta, A_log, dt_bias = ref._make(T,
                                                         H,
                                                         D,
                                                         torch.bfloat16,
                                                         seed=seed)
    state = torch.randn(num_slots, H, D, D, device="xpu") * 0.1
    out = torch.full((1, T, H, D), SENTINEL, dtype=torch.bfloat16,
                     device="xpu")
    return (q, k, v, raw_g, raw_beta, A_log, dt_bias), state, out


@pytest.mark.parametrize("case", ["decode", "spec", "accepted", "cu_seqlens"])
@torch.inference_mode()
def test_int64_metadata_saturates(ref, case):
    """int64 metadata past the int32 range is saturated, not wrapped: an
    out-of-range slot stays padding (no other slot changes), an out-of-range
    accepted count reads a missing column and an out-of-range bound clamps to
    the activations."""
    i64 = dict(dtype=torch.int64, device="xpu")
    if case == "decode":
        cu = torch.arange(4, **i64)
        indices = torch.tensor([WRAPS_TO_1, WRAPS_TO_3, 5], **i64)
        accepted = None
        # What the ops see: the first two sequences are padding.
        ref_args = (cu, torch.tensor([0, 0, 5], **i64), None)
    elif case == "spec":
        cu = torch.tensor([0, 2, 4], **i64)
        indices = torch.tensor([[WRAPS_TO_1, 2**32 + 2], [3, 4]], **i64)
        accepted = torch.ones(2, **i64)
        ref_args = (cu, torch.tensor([[0, 0], [3, 4]], **i64), accepted)
    elif case == "accepted":
        cu = torch.tensor([0, 2, 4], **i64)
        indices = torch.tensor([[1, 2], [3, 4]], **i64)
        # Wraps to 2 (column 1); saturated it names a column past the row.
        accepted = torch.tensor([2**32 + 2, 1], **i64)
        ref_args = (cu, torch.tensor([[0, 0], [3, 4]], **i64),
                    torch.tensor([1, 1], **i64))
    else:
        # Wraps to [0, 1, 3]; saturated the first sequence takes every token.
        cu = torch.tensor([0, WRAPS_TO_1, 3], **i64)
        indices = torch.tensor([2, 4], **i64)
        accepted = None
        ref_args = (torch.tensor([0, 3, 3], **i64), indices, None)
    T = 4 if case in ("spec", "accepted") else 3
    acts, state, out = _recurrent_inputs(ref, T, 8)
    ref_state, ref_out = state.clone(), out.clone()
    kda.fused_recurrent_kda(*acts, -5.0, state, cu, indices, accepted, out=out)
    ref.ref_recurrent(ref_out, *acts[:7], 64**-0.5, -5.0, True, ref_state,
                      *ref_args)
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(state, ref_state, atol=6e-2, rtol=6e-2)


@torch.inference_mode()
def test_int64_packed_state_indices_saturate(ref):
    H, D, B = 2, 64, 3
    _, _, _, raw_g, raw_beta, A_log, dt_bias = ref._make(B, H, D,
                                                         torch.bfloat16)
    mixed_qkv = torch.randn(B, 3 * H * D, device="xpu").to(torch.bfloat16)
    state = torch.randn(8, H, D, D, device="xpu") * 0.1
    before = state.clone()
    indices = torch.tensor([WRAPS_TO_1, WRAPS_TO_3, -(2**40)],
                           dtype=torch.int64,
                           device="xpu")
    out, _ = kda.fused_recurrent_kda_packed_decode(mixed_qkv, raw_g, raw_beta,
                                                   A_log, dt_bias, -5.0, state,
                                                   indices)
    assert torch.equal(state, before)
    assert (out == 0).all()


@pytest.mark.parametrize("offset", [2**32 + 64, -(2**32) + 64])
@torch.inference_mode()
def test_int64_checkpoint_offsets_saturate(ref, offset):
    """An offset that would wrap onto a chunk boundary stores nothing."""
    H, D, T = 2, 64, 128
    q, k, v, raw_g, raw_beta, A_log, dt_bias = ref._make(T, H, D,
                                                         torch.bfloat16)
    ckpt = torch.full((1, H, D, D), SENTINEL, device="xpu")
    kda.chunk_kda_with_fused_gate(
        q, k, v, raw_g, raw_beta, A_log, dt_bias,
        cu_seqlens=torch.tensor([0, T], dtype=torch.int64, device="xpu"),
        checkpoint_state=ckpt,
        checkpoint_offsets=torch.tensor([offset], dtype=torch.int64,
                                        device="xpu"))  # yapf: disable
    assert (ckpt == SENTINEL).all()


def _packed_decode_case(ref, B, seed=0):
    H, D = 2, 64
    _, _, _, raw_g, raw_beta, A_log, dt_bias = ref._make(B,
                                                         H,
                                                         D,
                                                         torch.bfloat16,
                                                         seed=seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mixed_qkv = (torch.randn(B, 3 * H * D, generator=gen) * 0.5).to(
        "xpu", torch.bfloat16)
    indices = torch.arange(1, B + 1, dtype=torch.int32, device="xpu")
    state = torch.randn(B + 1, H, D, D, device="xpu") * 0.1
    args = (mixed_qkv, raw_g, raw_beta, A_log, dt_bias, -5.0, state, indices)
    ref_state = state.clone()
    ref_out = torch.empty(1, B, H, D, dtype=torch.bfloat16, device="xpu")
    q, k, v = (mixed_qkv[:, i * H * D:(i + 1) * H * D].view(1, B, H, D)
               for i in range(3))
    ref.ref_recurrent(ref_out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                      D**-0.5, -5.0, True, ref_state,
                      torch.arange(B + 1), indices, None)
    return args, ref_out, ref_state


@torch.inference_mode()
def test_packed_decode_on_two_streams(ref, monkeypatch):
    """A packed decode on stream B right after one of the same batch size on
    a busy stream A must not read sequence bounds A has not filled yet."""
    monkeypatch.setattr(kda, "_ARANGES", {})
    B = 37
    args_a, _, _ = _packed_decode_case(ref, B, seed=1)
    args_b, ref_out, ref_state = _packed_decode_case(ref, B, seed=2)
    busy = torch.randn(4096, 4096, device="xpu", dtype=torch.bfloat16)
    product = torch.empty_like(busy)
    stream_a, stream_b = torch.xpu.Stream(), torch.xpu.Stream()
    torch.xpu.synchronize()
    with torch.xpu.stream(stream_a):
        # Delays stream A's fill of the bounds.
        for _ in range(40):
            torch.mm(busy, busy, out=product)
        kda.fused_recurrent_kda_packed_decode(*args_a)
    with torch.xpu.stream(stream_b):
        out, _ = kda.fused_recurrent_kda_packed_decode(*args_b)
    torch.xpu.synchronize()
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(args_b[6], ref_state, atol=6e-2, rtol=6e-2)
    # Devices that run the two streams one after the other hide the race, so
    # also check that each stream got its own bounds.
    assert len(kda._ARANGES) == 2


@pytest.mark.parametrize("cached", [False, True])
@torch.inference_mode()
def test_packed_decode_in_a_graph(ref, monkeypatch, cached):
    """Captured with bounds made during the capture or cached before it."""
    from tests.utils import run_with_xpu_graph
    monkeypatch.setattr(kda, "_ARANGES", {})
    monkeypatch.setattr(kda, "_ARANGE_BUFFERS", {})
    B = 5
    args, ref_out, ref_state = _packed_decode_case(ref, B, seed=3)

    def run(mixed_qkv, raw_g, raw_beta, indices):
        if not cached and torch.xpu.is_current_stream_capturing():
            kda._ARANGES.clear()
            kda._ARANGE_BUFFERS.clear()
        return kda.fused_recurrent_kda_packed_decode(mixed_qkv, raw_g,
                                                     raw_beta, *args[3:6],
                                                     state, indices)[0]

    state = args[6]
    out = run_with_xpu_graph(run, [args[0], args[1], args[2], args[7]],
                             restore=[state])
    assert bool(kda._ARANGES) == cached
    assert bool(kda._ARANGE_BUFFERS) == cached
    torch.testing.assert_close(out, ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(state, ref_state, atol=6e-2, rtol=6e-2)


@torch.inference_mode()
def test_single_head_non_canonical_stride(ref):
    """Contiguous H=1 tensors can have any head stride."""
    H, D, T = 1, 64, 5
    q, k, v, raw_g, raw_beta, A_log, dt_bias = ref._make(T, H, D,
                                                         torch.bfloat16)
    raw_beta = raw_beta.contiguous().view(1, 1, T).transpose(1, 2)
    assert raw_beta.is_contiguous() and raw_beta.stride(-1) == T

    def act_view(x):
        y = x.view(1, T, D, 1).transpose(2, 3)
        assert y.is_contiguous() and y.stride(2) == 1
        return y

    def state_view(x):
        y = x.view(x.shape[0], D, D, 1).permute(0, 3, 1, 2)
        assert y.is_contiguous() and y.stride(1) == 1
        return y

    q_v, k_v, v_v, g_v = (act_view(x) for x in (q, k, v, raw_g))
    cu = torch.tensor([0, T], dtype=torch.int32, device="xpu")

    prefill_init = state_view(torch.randn(1, H, D, D, device="xpu") * 0.1)
    prefill_out = act_view(torch.empty_like(v))
    out, final = kda.chunk_kda_with_fused_gate(
        q_v,
        k_v,
        v_v,
        g_v,
        raw_beta,
        A_log,
        dt_bias,
        initial_state=prefill_init,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        out=prefill_out,
    )
    ref_out, ref_final, _ = ref.ref_prefill(q, k, v, raw_g, raw_beta, A_log,
                                            dt_bias, D**-0.5, None, True, cu,
                                            prefill_init, None)
    torch.testing.assert_close(out[0].float(), ref_out, atol=6e-2, rtol=6e-2)
    torch.testing.assert_close(final, ref_final, atol=6e-2, rtol=6e-2)

    rec_state = state_view(torch.randn(2, H, D, D, device="xpu") * 0.1)
    ref_state = rec_state.clone()
    rec_out = act_view(torch.empty_like(v))
    ref_rec_out = torch.empty_like(v)
    indices = torch.tensor([1], dtype=torch.int32, device="xpu")
    out, state = kda.fused_recurrent_kda(
        q_v,
        k_v,
        v_v,
        g_v,
        raw_beta,
        A_log,
        dt_bias,
        None,
        rec_state,
        cu,
        indices,
        out=rec_out,
    )
    ref.ref_recurrent(ref_rec_out, q, k, v, raw_g, raw_beta, A_log, dt_bias,
                      D**-0.5, None, True, ref_state, cu, indices, None)
    torch.testing.assert_close(out.float(),
                               ref_rec_out.float(),
                               atol=6e-2,
                               rtol=6e-2)
    torch.testing.assert_close(state, ref_state, atol=6e-2, rtol=6e-2)
