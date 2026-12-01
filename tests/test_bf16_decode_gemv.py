# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch.nn.functional as F

import vllm_xpu_kernels._xpu_C  # noqa: F401

DEVICE = "xpu"


@pytest.mark.parametrize(
    "n,k",
    [
        (64, 4608),   # low-rank controller down
        (2304, 64),   # low-rank controller up (short K)
        (384, 2304),  # small attention projection
        (24, 2304),   # attention sink / tiny head
        (128, 2304),  # MoE router
        (1024, 2304), # GQA K/V projection
        (1536, 256),  # N > 1024, K >= 128 path
        (1, 128),     # N = 1 and K = 128 boundary
        (17, 124),    # K = 124 short-K boundary & unaligned N
        (17, 4),      # minimal K = 4
    ],
)
@pytest.mark.parametrize("m", [0, 1, 3, 5, 9, 16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("has_bias", [False, True])
def test_bf16_decode_gemv_parity(n, k, m, dtype, has_bias):
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    torch.manual_seed(7)
    x = (torch.randn((m, k), dtype=dtype, device=DEVICE) * 0.25).contiguous()
    w = (torch.randn((n, k), dtype=dtype, device=DEVICE) * 0.25).contiguous()
    bias = ((torch.randn((n, ), dtype=dtype, device=DEVICE) * 0.1).contiguous()
            if has_bias else None)
    out = torch.empty((m, n), dtype=dtype, device=DEVICE)

    torch.ops._xpu_C.bf16_decode_gemv(out, x, w, bias)
    ref = F.linear(
        x.float(), w.float(),
        bias.float() if bias is not None else None).to(dtype)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)


def test_bf16_decode_gemv_validation():
    if not torch.xpu.is_available():
        pytest.skip("XPU required")
    x = torch.randn((1, 128), dtype=torch.bfloat16, device=DEVICE)
    w = torch.randn((64, 128), dtype=torch.bfloat16, device=DEVICE)
    out = torch.empty((1, 64), dtype=torch.bfloat16, device=DEVICE)

    # Misaligned base pointer (2-byte storage offset on contiguous M=1 slice)
    x_buf = torch.randn((1, 130), dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(RuntimeError, match="aligned"):
        torch.ops._xpu_C.bf16_decode_gemv(out, x_buf[:, 1:129], w, None)

    # CPU tensor must be rejected
    with pytest.raises(RuntimeError, match="XPU"):
        torch.ops._xpu_C.bf16_decode_gemv(out, x.cpu(), w, None)

    # CPU bias must be rejected
    with pytest.raises(RuntimeError, match="XPU"):
        torch.ops._xpu_C.bf16_decode_gemv(out, x, w,
                                          torch.zeros(64,
                                                      dtype=torch.bfloat16))


@pytest.mark.parametrize("n,k", [(2304, 64), (128, 2304)])
def test_bf16_decode_gemv_xpu_graph_replay(n, k):
    if not torch.xpu.is_available() or not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("XPU Graph required")
    torch.manual_seed(11)
    m = 16
    x = torch.randn((m, k), dtype=torch.bfloat16, device=DEVICE) * 0.25
    w = torch.randn((n, k), dtype=torch.bfloat16, device=DEVICE) * 0.25
    b = torch.randn((n, ), dtype=torch.bfloat16, device=DEVICE) * 0.1
    out_g = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)

    torch.ops._xpu_C.bf16_decode_gemv(out_g, x, w, b)
    torch.xpu.synchronize()
    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        torch.ops._xpu_C.bf16_decode_gemv(out_g, x, w, b)

    x.copy_(torch.randn((m, k), dtype=torch.bfloat16, device=DEVICE) * 0.25)
    g.replay()
    torch.xpu.synchronize()

    out_e = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)
    torch.ops._xpu_C.bf16_decode_gemv(out_e, x, w, b)
    torch.xpu.synchronize()
    assert torch.equal(out_g, out_e)
