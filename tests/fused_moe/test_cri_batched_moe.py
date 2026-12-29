import pytest
import torch

from vllm_xpu_kernels.batched_moe import batched_moe, prepare_batched_moe_weight


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("sizes", [[0, 5, 21, 32], [0, 0, 0, 0]])
def test_cri_batched_moe(dtype, sizes):
    if not torch.xpu.is_available() or int(
            str(torch.xpu.get_device_properties().device_id), 0) != 0x674C:
        pytest.skip("requires CRI")
    torch.manual_seed(9)
    opts = dict(device="xpu", dtype=dtype)
    counts = torch.tensor(sizes, device="xpu", dtype=torch.int32)
    inputs = torch.randn(4, 32, 128, **opts)
    up = torch.randn(4, 128, 512, **opts) * 0.05
    down = torch.randn(4, 256, 128, **opts) * 0.05
    up_bias = torch.randn(4, 512, **opts) * 0.05
    down_bias = torch.randn(4, 128, **opts) * 0.05
    output = torch.full_like(inputs, -123)
    batched_moe(output, inputs, prepare_batched_moe_weight(up),
                prepare_batched_moe_weight(down), counts, up_bias, down_bias)
    gate, value = (torch.bmm(inputs, up) + up_bias[:, None]).chunk(2, -1)
    ref = torch.bmm(torch.nn.functional.silu(gate) * value, down)
    ref += down_bias[:, None]
    valid = torch.arange(32, device="xpu") < counts[:, None]
    torch.testing.assert_close(output[valid], ref[valid], rtol=0.02, atol=0.02)
    assert (output[~valid] == -123).all()