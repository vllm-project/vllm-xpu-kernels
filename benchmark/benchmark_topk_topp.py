#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
"""
Benchmark comparing Sycl vs PyTorch sort-based top-k/top-p implementations.

Compares:
- forward_xpu (Sycl binary search)
- forward_native (PyTorch sort-based)

Scenarios:
- top_k only (whole batch, partial batch)
- top_p only (whole batch, partial batch)
- mix of top_k and top_p

Use --mode filter --filter-baseline triton or --mode filter --filter-baseline
torch to compare filtering without sampling, one baseline per run. Put a vLLM
checkout at e87f2af7a56295e0ada7df45ca9ef681f033bc83 (the parent of #66792) on
PYTHONPATH, with its XPU runtime dependencies and the filter extension built.
For the published sampler shapes, pass --vocab-sizes 131072 to both runs.
"""

import argparse
import gc
import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from utils import bootstrap_benchmark_env

bootstrap_benchmark_env(__file__)

from tests.ops.topk_topp_sampler_op import TopKTopPSampler


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    name: str
    batch_size: int
    vocab_size: int
    # k and p can be tensors or None
    k_values: torch.Tensor | None  # [batch_size] or None
    p_values: torch.Tensor | None  # [batch_size] or None
    description: str
    ops_pct: float = 0.0  # Percentage of ops relative to batch size


def calculate_ops_pct(
    k_values: torch.Tensor | None,
    p_values: torch.Tensor | None,
    vocab_size: int,
    batch_size: int,
) -> float:
    """
    Calculate the percentage of active top-k and top-p operations.

    Returns percentage where 100% = batch_size ops.
    E.g., if all rows have both top-k and top-p active, returns 200%.
    """
    active_ops = 0

    if k_values is not None:
        # Count rows where k < vocab_size (active top-k filtering)
        active_ops += (k_values < vocab_size).sum().item()

    if p_values is not None:
        # Count rows where p < 1.0 (active top-p filtering)
        active_ops += (p_values < 1.0).sum().item()

    return (active_ops / batch_size) * 100 if batch_size > 0 else 0.0


def create_logits(batch_size: int,
                  vocab_size: int,
                  device: str = "xpu") -> torch.Tensor:
    """Create random logits mimicking a realistic LLM distribution.

    Uses a Zipf-like probability distribution (rank^-1.1) converted to logits
    via log, then randomly permuted per row. This produces a peaked distribution
    where a small number of tokens capture most probability mass, similar to
    real model outputs.
    """
    # Create Zipf-like probabilities: p(rank) ~ rank^(-alpha)
    ranks = torch.arange(1, vocab_size + 1, dtype=torch.float32, device=device)
    probs = ranks.pow(-1.1)
    probs = probs / probs.sum()

    # Convert to logits (log-probabilities, unnormalized is fine)
    base_logits = probs.log()

    # Broadcast to batch and randomly permute each row
    logits = base_logits.unsqueeze(0).expand(batch_size, -1).clone()
    for i in range(batch_size):
        logits[i] = logits[i, torch.randperm(vocab_size, device=device)]

    return logits


def measure_memory() -> tuple[int, int]:
    """Return (allocated, reserved) memory in bytes."""
    torch.xpu.synchronize()
    return torch.xpu.memory_allocated(), torch.xpu.max_memory_allocated()


def reset_memory_stats():
    """Reset peak memory statistics."""
    torch.xpu.reset_peak_memory_stats()
    torch.xpu.empty_cache()
    gc.collect()


def benchmark_function(
    func: str,
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    warmup_iters: int = 5,
    benchmark_iters: int = 20,
) -> tuple[float, int]:
    """
    Benchmark a function and return (avg_time_ms, peak_memory_bytes).

    Returns average time in milliseconds and peak memory usage.
    """
    topk_topp_sampler = TopKTopPSampler()

    # Warmup
    for _ in range(warmup_iters):
        logits_copy = logits.clone()
        if func == "sycl":
            topk_topp_sampler.forward_xpu(logits_copy, {}, k, p)
        elif func == "pytorch":
            topk_topp_sampler.forward_native(logits_copy, {}, k, p)
    torch.xpu.synchronize()

    # Reset memory stats before benchmark
    reset_memory_stats()

    # Benchmark
    start_events = [
        torch.xpu.Event(enable_timing=True) for _ in range(benchmark_iters)
    ]
    end_events = [
        torch.xpu.Event(enable_timing=True) for _ in range(benchmark_iters)
    ]

    for i in range(benchmark_iters):
        logits_copy = logits.clone()
        start_events[i].record()
        if func == "sycl":
            topk_topp_sampler.forward_xpu(logits_copy, {}, k, p)
        elif func == "pytorch":
            topk_topp_sampler.forward_native(logits_copy, {}, k, p)
        end_events[i].record()

    torch.xpu.synchronize()

    # Calculate timing
    times = [
        start_events[i].elapsed_time(end_events[i])
        for i in range(benchmark_iters)
    ]
    avg_time = sum(times) / len(times)

    # Get peak memory
    _, peak_memory = measure_memory()

    return avg_time, peak_memory


def create_benchmark_configs(
    batch_sizes: list[int],
    vocab_sizes: list[int],
    device: str = "xpu",
) -> list[BenchmarkConfig]:
    """Create all benchmark configurations."""
    configs = []

    for vocab_size in vocab_sizes:
        for batch_size in batch_sizes:
            # 1. Top-k only - whole batch (all rows have k < vocab_size)
            k_all = torch.full((batch_size, ),
                               50,
                               dtype=torch.int64,
                               device=device)
            configs.append(
                BenchmarkConfig(
                    name=f"topk_whole_b{batch_size}_v{vocab_size // 1000}k",
                    batch_size=batch_size,
                    vocab_size=vocab_size,
                    k_values=k_all,
                    p_values=None,
                    description=f"Top-k only (whole batch, k=50), "
                    f"batch={batch_size}, vocab={vocab_size}",
                    ops_pct=calculate_ops_pct(k_all, None, vocab_size,
                                              batch_size),
                ))

            # 2. Top-k only - partial batch
            # (half have k=50, half have k=vocab_size)
            k_partial = torch.full((batch_size, ),
                                   50,
                                   dtype=torch.int64,
                                   device=device)
            k_partial[batch_size //
                      2:] = vocab_size  # No filtering for second half
            configs.append(
                BenchmarkConfig(
                    name=f"topk_partial_b{batch_size}_v{vocab_size // 1000}k",
                    batch_size=batch_size,
                    vocab_size=vocab_size,
                    k_values=k_partial,
                    p_values=None,
                    description=
                    f"Top-k only (partial batch, 50% k=50, 50% k=vocab), "
                    f"batch={batch_size}, vocab={vocab_size}",
                    ops_pct=calculate_ops_pct(k_partial, None, vocab_size,
                                              batch_size),
                ))

            # 3. Top-p only - whole batch (all rows have p < 1.0)
            p_all = torch.full((batch_size, ),
                               0.9,
                               dtype=torch.float32,
                               device=device)
            configs.append(
                BenchmarkConfig(
                    name=f"topp_whole_b{batch_size}_v{vocab_size // 1000}k",
                    batch_size=batch_size,
                    vocab_size=vocab_size,
                    k_values=None,
                    p_values=p_all,
                    description=f"Top-p only (whole batch, p=0.9), "
                    f"batch={batch_size}, vocab={vocab_size}",
                    ops_pct=calculate_ops_pct(None, p_all, vocab_size,
                                              batch_size),
                ))

            # 4. Top-p only - partial batch (half have p=0.9, half have p=1.0)
            p_partial = torch.full((batch_size, ),
                                   0.9,
                                   dtype=torch.float32,
                                   device=device)
            p_partial[batch_size // 2:] = 1.0  # No filtering for second half
            configs.append(
                BenchmarkConfig(
                    name=f"topp_partial_b{batch_size}_v{vocab_size // 1000}k",
                    batch_size=batch_size,
                    vocab_size=vocab_size,
                    k_values=None,
                    p_values=p_partial,
                    description=
                    f"Top-p only (partial batch, 50% p=0.9, 50% p=1.0), "
                    f"batch={batch_size}, vocab={vocab_size}",
                    ops_pct=calculate_ops_pct(None, p_partial, vocab_size,
                                              batch_size),
                ))

            # 5. Mix of top-k and top-p (both applied to whole batch)
            k_mix = torch.full((batch_size, ),
                               100,
                               dtype=torch.int64,
                               device=device)
            p_mix = torch.full((batch_size, ),
                               0.9,
                               dtype=torch.float32,
                               device=device)
            configs.append(
                BenchmarkConfig(
                    name=
                    f"topk_topp_whole_b{batch_size}_v{vocab_size // 1000}k",
                    batch_size=batch_size,
                    vocab_size=vocab_size,
                    k_values=k_mix,
                    p_values=p_mix,
                    description=f"Top-k + Top-p (whole batch, k=100, p=0.9), "
                    f"batch={batch_size}, vocab={vocab_size}",
                    ops_pct=calculate_ops_pct(k_mix, p_mix, vocab_size,
                                              batch_size),
                ))

            # 6. Mix with partial application
            # (some rows k only, some p only, some both)
            k_mixed = torch.full((batch_size, ),
                                 vocab_size,
                                 dtype=torch.int64,
                                 device=device)
            p_mixed = torch.full((batch_size, ),
                                 1.0,
                                 dtype=torch.float32,
                                 device=device)
            # First third: k only
            third = batch_size // 3
            k_mixed[:third] = 50
            # Second third: p only
            p_mixed[third:2 * third] = 0.5
            # Last third: both k and p
            k_mixed[2 * third:] = 100
            p_mixed[2 * third:] = 0.9
            configs.append(
                BenchmarkConfig(
                    name=f"mixed_partial_b{batch_size}_v{vocab_size // 1000}k",
                    batch_size=batch_size,
                    vocab_size=vocab_size,
                    k_values=k_mixed,
                    p_values=p_mixed,
                    description=
                    f"Mixed partial (1/3 k=50, 1/3 p=0.9, 1/3 both), "
                    f"batch={batch_size}, vocab={vocab_size}",
                    ops_pct=calculate_ops_pct(k_mixed, p_mixed, vocab_size,
                                              batch_size),
                ))

    return configs


def format_memory(bytes_val: int) -> str:
    """Format memory in human-readable form."""
    if bytes_val >= 1024**3:
        return f"{bytes_val / (1024**3):.2f} GB"
    elif bytes_val >= 1024**2:
        return f"{bytes_val / (1024**2):.2f} MB"
    elif bytes_val >= 1024:
        return f"{bytes_val / 1024:.2f} KB"
    return f"{bytes_val} B"


def run_benchmark(
    configs: list[BenchmarkConfig],
    warmup_iters: int = 5,
    benchmark_iters: int = 20,
    verbose: bool = True,
):
    """Run all benchmarks and print results."""
    results = []

    print("=" * 100)
    print("Top-k/Top-p Benchmark: Sycl vs PyTorch Sort-based")
    print("=" * 100)
    print()

    for config in configs:
        if verbose:
            print(f"Running: {config.description}")

        # Create fresh logits for this config
        logits = create_logits(config.batch_size, config.vocab_size)

        # Benchmark Sycl
        reset_memory_stats()
        sycl_time, sycl_mem = benchmark_function(
            "sycl",
            logits,
            config.k_values,
            config.p_values,
            warmup_iters,
            benchmark_iters,
        )

        # Benchmark PyTorch
        reset_memory_stats()
        pytorch_time, pytorch_mem = benchmark_function(
            "pytorch",
            logits,
            config.k_values,
            config.p_values,
            warmup_iters,
            benchmark_iters,
        )

        speedup = pytorch_time / sycl_time if sycl_time > 0 else float("inf")
        mem_ratio = pytorch_mem / sycl_mem if sycl_mem > 0 else float("inf")

        result = {
            "config": config,
            "sycl_time_ms": sycl_time,
            "pytorch_time_ms": pytorch_time,
            "sycl_mem": sycl_mem,
            "pytorch_mem": pytorch_mem,
            "speedup": speedup,
            "mem_ratio": mem_ratio,
        }
        results.append(result)

        if verbose:
            print(f"  Sycl:  {sycl_time:.3f} ms, {format_memory(sycl_mem)}")
            print(
                f"  PyT: {pytorch_time:.3f} ms, {format_memory(pytorch_mem)}")
            print(f"  Speedup: {speedup:.2f}x, Memory ratio: {mem_ratio:.2f}x")
            print()

        # Clean up
        del logits
        reset_memory_stats()

    return results


def print_summary_table(results: list[dict]):
    """Print a summary table of results."""
    print()
    print("=" * 130)
    print("SUMMARY TABLE")
    print("=" * 130)
    print()

    # Header
    header = (f"{'Scenario':<40} {'Batch':>6} {'Vocab':>7} {'Ops%':>6} "
              f"{'Sycl (ms)':>12} {'PyTorch (ms)':>13} {'Speedup':>8} "
              f"{'Sycl Mem':>10} {'Pyt Mem':>10}")
    print(header)
    print("-" * 130)

    # Group by scenario type
    current_vocab = None
    for result in results:
        config = result["config"]

        # Add separator between vocab sizes
        if current_vocab != config.vocab_size:
            if current_vocab is not None:
                print("-" * 130)
            current_vocab = config.vocab_size

        scenario = config.name.split("_b")[0]  # Extract scenario name
        print(f"{scenario:<40} {config.batch_size:>6} {config.vocab_size:>7} "
              f"{config.ops_pct:>5.0f}% "
              f"{result['sycl_time_ms']:>12.3f} \
                {result['pytorch_time_ms']:>13.3f} "
              f"{result['speedup']:>7.2f}x "
              f"{format_memory(result['sycl_mem']):>10} "
              f"{format_memory(result['pytorch_mem']):>10}")

    print("=" * 130)


FILTER_BASELINE_COMMIT = "e87f2af7a56295e0ada7df45ca9ef681f033bc83"
Filter = Callable[
    [torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    torch.Tensor | None,
]


def verify_filter_baseline(source: Path, expected_sha: str) -> None:
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha:
        raise RuntimeError(
            f"Unexpected filter baseline: {source}. Put vLLM "
            f"{FILTER_BASELINE_COMMIT} on PYTHONPATH."
        )
    print(f"vLLM baseline verified: {source}")


def load_filter_baseline(
    baseline: str,
) -> tuple[Filter, Callable[[], None] | None]:
    if baseline == "triton":
        from vllm.platforms import current_platform
        from vllm.v1.sample.ops import topk_topp_triton

        verify_filter_baseline(
            Path(topk_topp_triton.__file__),
            "0a0976c21b48626f6fb53a1de9b425c9f7a89c21de3c30af7aa42edf2724db98",
        )
        if not current_platform.is_xpu():
            raise RuntimeError("Triton requires the vLLM XPU platform.")
        current_platform.register_triton_kernel_overrides()
        return (
            topk_topp_triton.apply_top_k_top_p_triton,
            topk_topp_triton.reset_buffer_cache,
        )

    from vllm.v1.sample.ops import topk_topp_sampler

    verify_filter_baseline(
        Path(topk_topp_sampler.__file__),
        "11b95fe299ff5b23a05e19e3cc81593a7a2f5aed5f74259f343d40d9e633b5d4",
    )
    return (
        partial(
            topk_topp_sampler.apply_top_k_top_p_pytorch, allow_cpu_sync=False
        ),
        None,
    )


def filter_cases(batch_size: int, vocab_size: int):
    k = torch.full((batch_size,), 50, device="xpu", dtype=torch.int32)
    p = torch.full((batch_size,), 0.9, device="xpu", dtype=torch.float32)
    half, third = batch_size // 2, batch_size // 3
    k_partial, p_partial = k.clone(), p.clone()
    k_partial[half:], p_partial[half:] = vocab_size, 1.0
    k_both = torch.full_like(k, 100)
    k_mixed, p_mixed = k_both.clone(), p.clone()
    k_mixed[:third], p_mixed[:third] = 50, 1.0
    k_mixed[third : 2 * third], p_mixed[third : 2 * third] = vocab_size, 0.5
    return (
        ("topk_whole", k, None),
        ("topk_partial", k_partial, None),
        ("topp_whole", None, p),
        ("topp_partial", None, p_partial),
        ("topk_topp_whole", k_both, p),
        ("mixed_partial", k_mixed, p_mixed),
    )


def measure_filter(
    apply_filter: Filter,
    source: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    warmups: int,
    iterations: int,
) -> tuple[float, int]:
    for _ in range(warmups):
        logits_copy = source.clone()
        apply_filter(logits_copy, k, p)
    torch.xpu.synchronize()
    reset_memory_stats()

    events = [
        (
            torch.xpu.Event(enable_timing=True),
            torch.xpu.Event(enable_timing=True),
        )
        for _ in range(iterations)
    ]
    for start, end in events:
        logits_copy = source.clone()
        start.record()
        apply_filter(logits_copy, k, p)
        end.record()
    torch.xpu.synchronize()
    times = [start.elapsed_time(end) for start, end in events]
    _, peak_memory = measure_memory()
    return sum(times) / len(times), peak_memory


@torch.inference_mode()
def run_filter_benchmark(args: argparse.Namespace) -> None:
    if not torch.xpu.is_available():
        raise RuntimeError("The filter benchmark requires an XPU.")
    baseline = args.filter_baseline
    baseline_filter, reset_workspace = load_filter_baseline(baseline)
    sycl_filter = torch.ops._xpu_C.topk_topp_filter_

    baseline_name = "Triton" if baseline == "triton" else "PyTorch"
    backends = (("SYCL", sycl_filter), (baseline_name, baseline_filter))
    generator = torch.Generator(device="xpu").manual_seed(args.filter_seed)
    print(
        f"Filter only: SYCL vs {baseline_name} | "
        f"{torch.xpu.get_device_name(0)} | "
        f"torch={torch.__version__} | seed={args.filter_seed} | "
        f"vLLM baseline={FILTER_BASELINE_COMMIT}"
    )
    print("Speedup = baseline / SYCL; Mask diff = positions vs baseline")
    header = (
        f"{'Scenario':<19} {'Batch':>6} {'Vocab':>8} {'Ops%':>6} "
        f"{'SYCL (ms)':>12} {baseline_name + ' (ms)':>13} {'Speedup':>8} "
        f"{'SYCL Mem':>10} {baseline_name + ' Mem':>11} {'Mask diff':>10}"
    )
    print(header)
    print("-" * len(header))
    case_index = 0
    for vocab_size in args.vocab_sizes:
        weights = torch.arange(
            1, vocab_size + 1, device="xpu", dtype=torch.float32
        )
        weights.pow_(-1.1)
        base = (weights / weights.sum()).log()
        for batch_size in args.batch_sizes:
            source = torch.empty(
                (batch_size, vocab_size), device="xpu", dtype=torch.float32
            )
            for row in source:
                permutation = torch.randperm(
                    vocab_size, device="xpu", generator=generator
                )
                row.copy_(base[permutation])
            del row, permutation
            for name, k, p in filter_cases(batch_size, vocab_size):
                offset = case_index % len(backends)
                order = backends[offset:] + backends[:offset]
                measurements = {}
                for label, fn in order:
                    measurements[label] = measure_filter(
                        fn,
                        source,
                        k,
                        p,
                        args.warmup_iters,
                        args.benchmark_iters,
                    )
                    # Keep Triton's retained workspace out of other peaks.
                    if fn is baseline_filter and reset_workspace is not None:
                        reset_workspace()
                work = source.clone()
                sycl_filter(work, k, p)
                baseline_input = source.clone()
                reference = baseline_filter(baseline_input, k, p)
                if reference is None:
                    reference = baseline_input
                mismatches = sum(
                    (a.isneginf() != b.isneginf()).sum().item()
                    for a, b in zip(
                        work.split(32), reference.split(32), strict=True
                    )
                )
                del work, reference, baseline_input
                if reset_workspace is not None:
                    reset_workspace()

                ops_pct = calculate_ops_pct(k, p, vocab_size, batch_size)
                sycl_ms, sycl_mem = measurements["SYCL"]
                baseline_ms, baseline_mem = measurements[baseline_name]
                speedup = baseline_ms / sycl_ms if sycl_ms else float("inf")
                print(
                    f"{name:<19} {batch_size:>6} {vocab_size:>8} "
                    f"{ops_pct:>5.0f}% "
                    f"{sycl_ms:>12.3f} {baseline_ms:>13.3f} {speedup:>7.2f}x "
                    f"{format_memory(sycl_mem):>10} "
                    f"{format_memory(baseline_mem):>11} {mismatches:>10}"
                )
                case_index += 1
            del source


def main():
    parser = argparse.ArgumentParser(
        description=
        "Benchmark Sycl vs PyTorch sort-based top-k/top-p implementations")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 4, 16, 64, 128, 512, 1024, 2048],
        help="Batch sizes to test (default: 1 4 16 64)",
    )
    parser.add_argument(
        "--vocab-sizes",
        type=int,
        nargs="+",
        default=[32768, 131072],  # 32k, 128k
        help="Vocabulary sizes to test (default: 32768 131072)",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=5,
        help="Number of warmup iterations (default: 5)",
    )
    parser.add_argument(
        "--benchmark-iters",
        type=int,
        default=20,
        help="Number of benchmark iterations (default: 20)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print summary table",
    )
    parser.add_argument(
        "--mode",
        choices=("sampler", "filter"),
        default="sampler",
        help="Benchmark sampling (default) or in-place filtering only",
    )
    parser.add_argument("--filter-seed", type=int, default=42)
    parser.add_argument(
        "--filter-baseline",
        choices=("triton", "torch"),
        help="Select one baseline for --mode filter",
    )

    args = parser.parse_args()
    if args.mode == "filter":
        if args.filter_baseline is None:
            parser.error("filter mode requires --filter-baseline")
        if (
            min(args.batch_sizes) < 1
            or min(args.vocab_sizes) < 100
            or max(args.vocab_sizes) > 2**24
            or args.warmup_iters < 0
            or args.benchmark_iters < 1
        ):
            parser.error(
                "filter mode requires positive batch sizes, vocab sizes in "
                "[100, 2**24], nonnegative warmups, and positive iterations"
            )
        run_filter_benchmark(args)
        return

    # Print configuration
    print(f"Batch sizes: {args.batch_sizes}")
    print(f"Vocab sizes: {args.vocab_sizes}")
    print(f"Warmup iterations: {args.warmup_iters}")
    print(f"Benchmark iterations: {args.benchmark_iters}")
    print()

    # Check CUDA
    if not torch.xpu.is_available():
        print("ERROR: CUDA is not available. This benchmark requires a GPU.")
        return

    device_name = torch.xpu.get_device_name(0)
    print(f"GPU: {device_name}")
    print()

    # Create configs
    configs = create_benchmark_configs(
        args.batch_sizes,
        args.vocab_sizes,
    )

    # Run benchmarks
    results = run_benchmark(
        configs,
        warmup_iters=args.warmup_iters,
        benchmark_iters=args.benchmark_iters,
        verbose=not args.quiet,
    )

    # Print summary
    print_summary_table(results)


if __name__ == "__main__":
    main()
