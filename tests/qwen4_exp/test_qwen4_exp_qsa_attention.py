# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_xpu_kernels.qwen4_exp import qsa_sparse_attention

DEVICE = "xpu"
HEAD_DIM = 256
COMPRESS_RATIO = 4
BUDGET = 2048
BLOCK_TOPK = BUDGET // COMPRESS_RATIO


def _selected_tokens(block_ids, position, block_topk, ratio):
    """Tokens a row attends: its selected blocks (-1 skipped), then the open
    block's causal tail."""
    seq_len = max(position + 1, 0)
    visible = seq_len // ratio
    tokens = []
    for block in block_ids[:min(visible, block_topk)]:
        if block >= 0:
            tokens.extend(range(block * ratio, block * ratio + ratio))
    tokens.extend(range(visible * ratio, seq_len))
    return tokens


def _reference(q, k, v, block_ids, positions, block_table, token_to_req,
               gate, ratio):
    rows, heads, dim = q.shape
    kv_heads, page_size = k.shape[2], k.shape[1]
    group = heads // kv_heads
    out = torch.zeros(rows, heads, dim, dtype=torch.float32)
    q, k, v, gate = q.cpu().float(), k.cpu().float(), v.cpu().float(), \
        gate.cpu().float()
    block_table, token_to_req = block_table.cpu(), token_to_req.cpu()
    ids, pos = block_ids.cpu().tolist(), positions.cpu().tolist()
    for row in range(rows):
        tokens = _selected_tokens(ids[row], pos[row], block_ids.shape[1],
                                  ratio)
        if not tokens:
            continue
        tok = torch.tensor(tokens, dtype=torch.long)
        pages = block_table[int(token_to_req[row]), tok // page_size].long()
        keys = k[pages, tok % page_size].repeat_interleave(group, dim=1)
        values = v[pages, tok % page_size].repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,thd->ht", q[row], keys) * dim**-0.5
        out[row] = torch.einsum("ht,thd->hd", torch.softmax(scores, -1),
                                values)
    return out * torch.sigmoid(gate)


def _problem(rows, requests, page_size, heads, kv_heads, seed,
             unused_blocks=False):
    gen = torch.Generator().manual_seed(seed)
    max_context = 3 * BUDGET  # rows below, at and past the budget
    pages_per_request = -(-max_context // page_size) + 1
    num_pages = requests * pages_per_request
    block_table = torch.randperm(num_pages, generator=gen).reshape(
        requests, pages_per_request).to(torch.int32)
    token_to_req = torch.arange(rows, dtype=torch.int32) % requests
    positions = torch.randint(0, max_context, (rows, ), generator=gen)
    positions[0] = 2  # shorter than one block: tail only
    if rows > 1:
        positions[1] = COMPRESS_RATIO * 7 + 2  # a few blocks plus a tail
    block_ids = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int32)
    for row in range(rows):
        visible = (int(positions[row]) + 1) // COMPRESS_RATIO
        count = min(visible, BLOCK_TOPK)
        if count:
            chosen = torch.randperm(visible, generator=gen)[:count]
            block_ids[row, :count] = chosen.to(torch.int32)
            if unused_blocks and count > 2:
                # -1 entries inside the visible range are skipped.
                block_ids[row, count // 2] = -1
    k = torch.randn(num_pages, page_size, kv_heads, HEAD_DIM, generator=gen)
    v = torch.randn(num_pages, page_size, kv_heads, HEAD_DIM, generator=gen)
    k[:, :2] *= 4.0  # a few peaky keys
    q = torch.randn(rows, heads, HEAD_DIM, generator=gen) * 2.0
    gate = torch.randn(rows, heads, HEAD_DIM, generator=gen)

    def to(x):
        return x.to(DEVICE)

    return dict(
        q=to(q.bfloat16()),
        k=to(k.bfloat16()),
        v=to(v.bfloat16()),
        gate=to(gate.bfloat16()),
        block_ids=to(block_ids),
        positions=to(positions.to(torch.int64)),
        block_table=to(block_table),
        token_to_req=to(token_to_req),
    )


CASES = [
    # (rows, requests, page_size, heads, kv_heads)
    pytest.param(1, 1, 64, 16, 2, id="decode_r1"),
    pytest.param(8, 4, 64, 16, 2, id="decode_r8"),
    pytest.param(64, 8, 64, 16, 2, id="decode_r64"),
    pytest.param(300, 3, 64, 16, 2, id="prefill_r300"),
    pytest.param(16, 4, 16, 8, 1, id="tp2_heads_page16"),
]


def _run(p, out=None):
    return qsa_sparse_attention(p["q"], p["k"], p["v"], p["block_ids"],
                                p["positions"], p["block_table"],
                                p["token_to_req"], p["gate"],
                                compress_ratio=COMPRESS_RATIO, out=out)


@pytest.mark.parametrize("rows,requests,page_size,heads,kv_heads", CASES)
def test_qsa_sparse_attention_matches_reference(rows, requests, page_size,
                                                heads, kv_heads):
    p = _problem(rows, requests, page_size, heads, kv_heads, seed=1)
    out = _run(p)
    ref = _reference(p["q"], p["k"], p["v"], p["block_ids"], p["positions"],
                     p["block_table"], p["token_to_req"], p["gate"],
                     COMPRESS_RATIO)
    torch.testing.assert_close(out.float().cpu(), ref, rtol=2e-2, atol=2e-2)


def test_qsa_sparse_attention_skips_unused_blocks():
    p = _problem(8, 4, 64, 16, 2, seed=3, unused_blocks=True)
    ref = _reference(p["q"], p["k"], p["v"], p["block_ids"], p["positions"],
                     p["block_table"], p["token_to_req"], p["gate"],
                     COMPRESS_RATIO)
    torch.testing.assert_close(_run(p).float().cpu(), ref, rtol=2e-2,
                               atol=2e-2)


def test_qsa_sparse_attention_strided_cache_views():
    """K and V as views of one interleaved cache tensor, as vLLM stores them,
    and a caller-provided output buffer."""
    p = _problem(8, 4, 64, 16, 2, seed=5)
    kv = torch.stack([p["k"], p["v"]], dim=3)  # [pages, page, kv_heads, 2, D]
    k_view, v_view = kv[:, :, :, 0], kv[:, :, :, 1]
    assert not k_view.is_contiguous()
    out = torch.empty_like(p["q"])
    result = qsa_sparse_attention(p["q"], k_view, v_view, p["block_ids"],
                                  p["positions"], p["block_table"],
                                  p["token_to_req"], p["gate"],
                                  compress_ratio=COMPRESS_RATIO, out=out)
    assert result.data_ptr() == out.data_ptr()
    ref = _reference(p["q"], p["k"], p["v"], p["block_ids"], p["positions"],
                     p["block_table"], p["token_to_req"], p["gate"],
                     COMPRESS_RATIO)
    torch.testing.assert_close(out.float().cpu(), ref, rtol=2e-2, atol=2e-2)


def test_qsa_sparse_attention_rejects_bad_inputs():
    p = _problem(2, 1, 64, 16, 2, seed=7)
    with pytest.raises(RuntimeError, match="bfloat16 or int8"):
        qsa_sparse_attention(p["q"], p["k"].float(), p["v"].float(),
                             p["block_ids"], p["positions"],
                             p["block_table"], p["token_to_req"], p["gate"],
                             compress_ratio=COMPRESS_RATIO)
    with pytest.raises(RuntimeError, match="multiple of kv_heads"):
        qsa_sparse_attention(p["q"][:, :15], p["k"], p["v"], p["block_ids"],
                             p["positions"], p["block_table"],
                             p["token_to_req"], p["gate"][:, :15],
                             compress_ratio=COMPRESS_RATIO)


# --- INT8 per-token-head KV cache ---------------------------------------------

INT8_ROW_PAD = 16  # vLLM int8_per_token_head: 4-byte scale padded to 16 bytes


def _quantize_int8(x):
    """Symmetric INT8 per (token, head): scale = absmax / 127."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1) / 127.0
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    codes = torch.round(xf / scale[..., None]).clamp(-128, 127).to(torch.int8)
    return codes, scale


def _int8_cache(k, v):
    """Pack K/V into vLLM's int8_per_token_head layout,
    [pages, kv_heads, page_size, 2 * (head_dim + 16)], and return the
    kernel's strided views of it: K/V codes [pages, page_size, kv_heads,
    head_dim] and K/V scales [pages, page_size, kv_heads], plus the
    dequantized K/V for the reference."""
    pages, page_size, kv_heads, dim = k.shape
    side = dim + INT8_ROW_PAD
    cache = torch.full((pages, kv_heads, page_size, 2 * side), 0x55,
                       dtype=torch.int8, device=k.device)
    k_rows, v_rows = cache.transpose(1, 2).split(side, dim=-1)
    views = []
    dequant = []
    for src, rows in ((k, k_rows), (v, v_rows)):
        codes, scale = _quantize_int8(src)
        rows[..., :dim].copy_(codes)
        scales = rows[..., dim:dim + 4].view(torch.float32).squeeze(-1)
        scales.copy_(scale)
        views.append((rows[..., :dim], scales))
        dequant.append(codes.float() * scale[..., None])
    (k8, ks), (v8, vs) = views
    return k8, v8, ks, vs, dequant[0], dequant[1]


@pytest.mark.parametrize("rows,requests,page_size,heads,kv_heads", CASES)
def test_qsa_sparse_attention_int8_matches_reference(rows, requests,
                                                     page_size, heads,
                                                     kv_heads):
    p = _problem(rows, requests, page_size, heads, kv_heads, seed=1)
    p["v"][..., :8] *= 6.0  # outlier channels: per-token scales matter
    k8, v8, ks, vs, k_deq, v_deq = _int8_cache(p["k"], p["v"])
    assert not k8.is_contiguous() and not ks.is_contiguous()
    out = qsa_sparse_attention(p["q"], k8, v8, p["block_ids"],
                               p["positions"], p["block_table"],
                               p["token_to_req"], p["gate"],
                               compress_ratio=COMPRESS_RATIO,
                               k_scale_cache=ks, v_scale_cache=vs)
    # Same answer as attention over the dequantized cache: the kernel adds no
    # error of its own beyond BF16 output rounding.
    ref = _reference(p["q"], k_deq, v_deq, p["block_ids"], p["positions"],
                     p["block_table"], p["token_to_req"], p["gate"],
                     COMPRESS_RATIO)
    torch.testing.assert_close(out.float().cpu(), ref, rtol=2e-2, atol=2e-2)
    # Against BF16-cache attention it is off by INT8 quantization alone: no
    # more than the dequantized reference itself, up to BF16 output rounding.
    exact = _reference(p["q"], p["k"], p["v"], p["block_ids"],
                       p["positions"], p["block_table"], p["token_to_req"],
                       p["gate"], COMPRESS_RATIO)
    quant_rel = (ref - exact).norm() / exact.norm()
    rel = (out.float().cpu() - exact).norm() / exact.norm()
    assert rel <= quant_rel * 1.05 + 1e-3, (rel, quant_rel)


def test_qsa_sparse_attention_int8_rejects_bad_scales():
    p = _problem(2, 1, 64, 16, 2, seed=7)
    k8, v8, ks, vs, _, _ = _int8_cache(p["k"], p["v"])
    args = (p["block_ids"], p["positions"], p["block_table"],
            p["token_to_req"], p["gate"])
    with pytest.raises(RuntimeError, match="needs k_scale_cache"):
        qsa_sparse_attention(p["q"], k8, v8, *args,
                             compress_ratio=COMPRESS_RATIO)
    with pytest.raises(RuntimeError, match="float32"):
        qsa_sparse_attention(p["q"], k8, v8, *args,
                             compress_ratio=COMPRESS_RATIO,
                             k_scale_cache=ks.half(), v_scale_cache=vs)
    with pytest.raises(RuntimeError, match="only used with an int8"):
        qsa_sparse_attention(p["q"], p["k"], p["v"], *args,
                             compress_ratio=COMPRESS_RATIO,
                             k_scale_cache=ks, v_scale_cache=vs)
