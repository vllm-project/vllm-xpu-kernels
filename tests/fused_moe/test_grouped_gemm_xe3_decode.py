# SPDX-License-Identifier: Apache-2.0
"""Decode-sized grouped GEMMs on the default schedule, GLM-5.3-Flash-like.

Covers the two decode dispatch rules: a single token whose DecodeN tiles fill
the XeCores runs the rotated planned decode tile (MX dtypes, long K), and a
decode-sized short-K w2 with at least 4 tiles a XeCore takes the dynamic
handout. The w2 cases run on the down-projection entry, as the fused MoE
calls it, and the MXFP4 layer also through the decode plan its w13 launch
publishes.

Expert counts are reduced from 288 to keep the CPU references small, but a
short-K w2 over few experts takes the plan-free decode grid (which ignores
the scheduler) unless the experts average more than 8 rows, and the MXFP4
w2 only reads the shared plan on its planned decode tile, from 256 experts.
So the MXFP8 and block FP8 w2 cases put 9..16 tokens on 8 experts, and the
MXFP4 ones use 256 experts. The dynamic handout also needs the active weights
to spill the LLC (32 MiB on CRI): eight experts at N=4096 (about 16 MiB) stay
on the static stride and are kept as controls, N=12288 (about 48 MiB) takes
the handout; MXFP4 at N=1024 takes it from 16 tokens, at N=2048 from 8.
"""
import functools
import random

import pytest
import torch

# Imported as a module so pytest does not collect its tests again here.
from tests.fused_moe import test_grouped_gemm_xe3 as xe3

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or not torch.ops._xpu_C.is_cri(0),
    reason="Xe3 decode dispatch is tuned on CRI.")

TOPK = 8


@pytest.fixture(scope="module", autouse=True)
def warm_up_cri_grouped_gemm():
    xe3.maybe_warm_up_cri_grouped_gemm()


def routed_counts(tokens: int, experts: int, seed: int = 0) -> list[int]:
    rng = random.Random(seed)
    counts = [0] * experts
    for _ in range(tokens):
        for e in rng.sample(range(experts), TOPK):
            counts[e] += 1
    return counts


# (n, k, experts): w13 at one token, 8 live experts. 4 tiles of 256 an
# expert run the rotated decode tile (MXFP8 only from K=4096); 3 only for
# MXFP8; 2 stay on the half-width tile.
W13_CASES = [
    (1024, 4096, 64),
    (1024, 2048, 32),
    (768, 4096, 64),
    (512, 2048, 32),
]


@pytest.mark.parametrize("n,k,e", W13_CASES)
@pytest.mark.parametrize("recipe", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize("has_bias", [False, True])
def test_grouped_gemm_mxfp_decode_w13(n, k, e, recipe, has_bias):
    xe3.test_grouped_gemm_mxfp(1, n, k, e, TOPK, recipe, has_bias, "default",
                               rows_per_expert=routed_counts(1, e))


# (recipe, tokens, n, experts): w2 at K=512. On a 32 MiB LLC, MXFP4 at 4
# tokens and MXFP8 at N=4096 fit the cache and keep the static stride; the
# others take the dynamic handout.
W2_CASES = [
    ("mxfp4", 4, 1024, 256),
    ("mxfp4", 16, 1024, 256),
    ("mxfp4", 8, 2048, 256),
    ("mxfp8", 9, 4096, 8),
    ("mxfp8", 16, 4096, 8),
    ("mxfp8", 9, 12288, 8),
    ("mxfp8", 16, 12288, 8),
]


@pytest.mark.parametrize("recipe,tokens,n,e", W2_CASES)
@pytest.mark.parametrize("has_bias", [False, True])
def test_grouped_gemm_mxfp_decode_w2(recipe, tokens, n, e, has_bias):
    xe3.test_grouped_gemm_mxfp(tokens, n, 512, e, TOPK, recipe, has_bias,
                               "default",
                               rows_per_expert=routed_counts(tokens, e),
                               w2=True)


# One MXFP4 layer: w13 writes the shared decode plan (at one token from the
# rotated decode tile) and w2 reads it (static at one token and at 8 tokens
# on N=1024, whose weights fit a 32 MiB LLC; the dynamic handout at 8 tokens
# on N=2048 and at 16). The buffer starts zeroed, so a w2 launch that reads a
# plan the w13 launch did not publish computes nothing and fails the
# comparison.
@pytest.mark.parametrize("tokens,n", [(1, 1024), (8, 1024), (8, 2048),
                                      (16, 1024)])
def test_grouped_gemm_mxfp4_decode_shared_plan(tokens, n, monkeypatch):
    e = 256
    counts = routed_counts(tokens, e)
    plan = torch.zeros(4 * (e + 1), dtype=torch.int32, device="xpu")
    monkeypatch.setattr(
        xe3, "cutlass_grouped_gemm",
        functools.partial(xe3.cutlass_grouped_gemm, expert_plan=plan))
    xe3.test_grouped_gemm_mxfp(tokens, n, 2048, e, TOPK, "mxfp4", False,
                               "default", rows_per_expert=counts)
    xe3.test_grouped_gemm_mxfp(tokens, n, 512, e, TOPK, "mxfp4", False,
                               "default", rows_per_expert=counts, w2=True)


# N=4096 fits a 32 MiB LLC and keeps the static stride; N=12288 spills it and
# takes the dynamic handout.
@pytest.mark.parametrize("n", [4096, 12288])
@pytest.mark.parametrize("tokens", [9, 16])
def test_grouped_gemm_fp8block_decode_w2(tokens, n):
    xe3.test_grouped_gemm_fp8block(tokens, n, 512, 8, TOPK, "128x128", False,
                                   "default")
