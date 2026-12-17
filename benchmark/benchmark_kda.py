# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""
Benchmark the Kimi Delta Attention ops, `torch.ops._xpu_C.kda_prefill` and
`torch.ops._xpu_C.kda_recurrent`.

Workloads are shared with benchmark_gdn_attn.py and dispatched the way vLLM's
Kimi-Linear layer does it:
    - prefill, mix : one `kda_prefill` over every sequence (decodes included)
    - decode       : `kda_recurrent` with one state slot per sequence
    - spec         : `kda_recurrent` with per-draft state slots

Output format matches the other GDN benchmarks
(triton.testing.perf_report -> nightly picks up the generated CSV).
"""
# isort: off
import gc
import random
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.testing

from utils import bootstrap_benchmark_env, ensure_save_path_exists

bootstrap_benchmark_env(__file__)

import vllm_xpu_kernels._xpu_C  # noqa: F401
from benchmark.presets import get_hardware_preset
from tests.utils import parse_args, seed_everything
from benchmark_gdn_attn import WORKLOADS, Workload, _simple_random_distribute
# isort: on

DEVICE = "xpu"
WARMUP = 50


def clear_xpu_cache():
    torch.xpu.empty_cache()
    torch.xpu.synchronize()
    gc.collect()


# Many short sequences per prefill call, where the per-call handling of
# `cu_seqlens` weighs more than the attention itself.
KDA_WORKLOADS = WORKLOADS + [
    Workload("prefill_b1024_8", "prefill", 1024, 8),
    Workload("mix_b1024_32_d075", "mix", 1024, 32, decode_frac=0.75),
]


@dataclass(frozen=True)
class KdaShape:
    name: str
    num_heads: int
    head_dim: int
    tp_size: int = 1
    lower_bound: Optional[float] = None


MODEL_SHAPES = [
    KdaShape("Kimi-Linear_tp1", 32, 128, tp_size=1),
    KdaShape("Kimi-Linear_tp2", 32, 128, tp_size=2),
    KdaShape("Kimi-Linear_tp4", 32, 128, tp_size=4),
    KdaShape("Kimi-Linear_tp8", 32, 128, tp_size=8),
    KdaShape("Bounded-gate_tp8", 32, 128, tp_size=8, lower_bound=-5.0),
    KdaShape("Synthetic_8x32", 8, 32),
    KdaShape("Synthetic_8x64", 8, 64),
    KdaShape("Synthetic_8x256", 8, 256),
]


def _lengths(workload):
    if workload.mode == "decode":
        return [1] * workload.batch_size
    if workload.mode == "spec":
        return [workload.num_spec_tokens + 1] * workload.batch_size
    if workload.mode == "prefill":
        return [workload.seqlen] * workload.batch_size
    num_decodes = max(1, int(workload.batch_size * workload.decode_frac))
    num_prefills = workload.batch_size - num_decodes
    prefill_tokens = workload.seqlen * num_prefills
    return [1] * num_decodes + _simple_random_distribute(
        prefill_tokens, num_prefills).tolist()


def make_inputs(shape, workload, dtype):
    if shape.num_heads % shape.tp_size != 0:
        raise ValueError(f"num_heads={shape.num_heads} is not divisible by "
                         f"tp_size={shape.tp_size}")
    H = shape.num_heads // shape.tp_size
    D = shape.head_dim
    rng_state = random.getstate()
    random.seed(f"{shape.name}:{workload.name}")
    try:
        lens = _lengths(workload)
    finally:
        random.setstate(rng_state)
    T, N = sum(lens), len(lens)
    cu = torch.zeros(N + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(lens).cumsum(0)
    # q/k/v as views of one packed projection, like vLLM's mixed_qkv.
    packed = torch.randn(T, 3 * H * D, device=DEVICE).to(dtype) * 0.5
    q, k, v = (packed[:, i * H * D:(i + 1) * H * D].view(1, T, H, D)
               for i in range(3))
    gate_shift = -2.5 if shape.lower_bound is not None else 0.0
    kwargs = dict(
        out=torch.empty(1, T, H, D, dtype=dtype, device=DEVICE),
        q=q,
        k=k,
        v=v,
        raw_g=(torch.randn(1, T, H, D, device=DEVICE) * 0.5 +
               gate_shift).to(dtype),
        raw_beta=torch.randn(1, T, H, device=DEVICE).to(dtype),
        A_log=torch.randn(H, device=DEVICE) * 0.1,
        dt_bias=torch.randn(H * D, device=DEVICE) * 0.1,
        scale=D**-0.5,
        lower_bound=shape.lower_bound,
        use_qk_l2norm=True,
    )
    cu = cu.to(DEVICE)
    if workload.mode in ("decode", "spec"):
        cols = 1 if workload.mode == "decode" else lens[0]
        slots = torch.randperm(4 * N * cols, device=DEVICE)[:N * cols] + 1
        indices = slots.to(torch.int32)
        if workload.mode == "spec":
            indices = indices.view(N, cols)
        kwargs.update(
            state=torch.randn(4 * N * cols + 1, H, D, D, device=DEVICE) * 0.1,
            cu_seqlens=cu,
            ssm_state_indices=indices,
            num_accepted_tokens=(torch.randint(
                1, cols + 1, (N, ), dtype=torch.int32, device=DEVICE)
                                 if workload.mode == "spec" else None),
        )
        return "recurrent", kwargs
    kwargs.update(
        cu_seqlens=cu,
        initial_state=torch.randn(N, H, D, D, device=DEVICE) * 0.1,
        final_state=torch.empty(N, H, D, D, device=DEVICE),
    )
    return "prefill", kwargs


def _run(op, kwargs):
    if op == "recurrent":
        torch.ops._xpu_C.kda_recurrent(**kwargs)
    else:
        torch.ops._xpu_C.kda_prefill(**kwargs)


def estimate_bytes_moved(op, kwargs):
    q = kwargs["q"]
    _, T, H, D = q.shape
    bpe = q.element_size()
    # q, k, v, raw_g, out activations plus raw_beta.
    activations = T * H * (5 * D * bpe + kwargs["raw_beta"].element_size())
    if op == "recurrent":
        reads = kwargs["cu_seqlens"].numel() - 1
        writes = kwargs["ssm_state_indices"].numel()
        state = (reads + writes) * H * D * D * kwargs["state"].element_size()
    else:
        state = 2 * kwargs["final_state"].numel() * 4
    return activations + state


def benchmark_kda(shape_name, workload_name, dtype_str, provider, iterations):
    shape = next(s for s in MODEL_SHAPES if s.name == shape_name)
    workload = next(w for w in KDA_WORKLOADS if w.name == workload_name)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype_str]

    print(f"Running config: shape={shape.name}, workload={workload.name}, "
          f"dtype={dtype_str}, Provider: {provider}",
          flush=True)
    assert iterations > WARMUP, (
        "Number of iterations should be greater than WARMUP to account "
        "for warmup")

    op, kwargs = make_inputs(shape, workload, dtype)

    for _ in range(WARMUP):
        _run(op, kwargs)
    torch.xpu.synchronize()

    start_event = torch.xpu.Event(enable_timing=True)
    end_event = torch.xpu.Event(enable_timing=True)
    start_event.record()
    for _ in range(WARMUP, iterations):
        _run(op, kwargs)
    end_event.record()
    torch.xpu.synchronize()
    ms = start_event.elapsed_time(end_event) / (iterations - WARMUP)

    if provider == "kda":
        del kwargs
        clear_xpu_cache()
        return 1000 * ms
    if provider == "kda_memBandwidth":
        bytes_moved = estimate_bytes_moved(op, kwargs)
        del kwargs
        clear_xpu_cache()
        return (bytes_moved / 1e9) / (ms / 1000)
    if provider == "kda_MBU":
        hardware_presets = get_hardware_preset(torch.xpu.get_device_name())
        if hardware_presets is None:
            del kwargs
            clear_xpu_cache()
            return float("nan")
        peak_bw = hardware_presets["memory_bandwidth_GBs"]
        bytes_moved = estimate_bytes_moved(op, kwargs)
        bandwidth = (bytes_moved / 1e9) / (ms / 1000)
        del kwargs
        clear_xpu_cache()
        return (bandwidth / peak_bw) * 100
    raise ValueError(f"Unknown provider {provider}")


def get_benchmark(configs, iterations=200):

    @triton.testing.perf_report(
        triton.testing.Benchmark(
            x_names=["shape_name", "workload_name", "dtype_str"],
            x_vals=[tuple(c) for c in configs],
            line_arg="provider",
            line_vals=["kda", "kda_memBandwidth", "kda_MBU"],
            line_names=["KDA(us)", "KDA_memBandwidth(GB/s)", "KDA_MBU (%)"],
            styles=[("blue", "-"), ("purple", "-"), ("red", "-")],
            ylabel="Latency (us)",
            plot_name="kda-attn",
            args={},
        ))
    def benchmark(shape_name, workload_name, dtype_str, provider):
        return benchmark_kda(shape_name=shape_name,
                             workload_name=workload_name,
                             dtype_str=dtype_str,
                             provider=provider,
                             iterations=iterations)

    return benchmark


def gen_perf_configs(dtype_str="bf16"):
    return [(shape.name, workload.name, dtype_str)
            for shape in MODEL_SHAPES for workload in KDA_WORKLOADS]


if __name__ == "__main__":
    args = parse_args()
    seed_everything(1234)
    torch.xpu.set_device("xpu:0")
    iterations = 200
    configs = gen_perf_configs("bf16")
    benchmark = get_benchmark(configs, iterations=iterations)
    save_path = ensure_save_path_exists(args.save_path)
    benchmark.run(print_data=True, save_path=save_path)
