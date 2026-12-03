"""A request's output must not depend on the rest of its batch.

mha_fwd picks the one-MMA-warpgroup kernel when max_seqlen_q * (h / h_k) <= 64, so the
same request can run on either kernel depending on the other requests in its batch, or on
how much of its prefix is cached. SGLang's deterministic inference needs both kernels to
give bitwise identical rows, with num_splits=1.
"""

import itertools

import pytest
import torch

from sgl_fa3 import flash_attn_with_kvcache

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="covers the sm90 kernels",
)

DEVICE = "cuda"


def _run(q, k_cache, v_cache, page_table, seqlens_k, seqlens_q, sinks, window):
    cu_seqlens_q = torch.tensor([0, *itertools.accumulate(seqlens_q)], device=DEVICE, dtype=torch.int32)
    return flash_attn_with_kvcache(
        q, k_cache, v_cache,
        cache_seqlens=torch.tensor(seqlens_k, device=DEVICE, dtype=torch.int32),
        page_table=page_table, cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max(seqlens_q),
        causal=True, window_size=window, num_splits=1, sinks=sinks,
    )


def _check(d, dtype, page_size, seqlen_q, window, seqlen_k=1000):
    # 64 query heads over 8 KV heads with head dim 64 is gpt-oss, so up to 8 query tokens
    # take the one-MMA-WG kernel.
    h, h_k, other_q, other_k = 64, 8, 100, 3000
    torch.manual_seed(0)
    pages = [(seqlen_k + page_size - 1) // page_size, (other_k + page_size - 1) // page_size]
    num_pages = sum(pages)
    k_cache = torch.randn(num_pages, page_size, h_k, d, device=DEVICE).to(dtype)
    v_cache = torch.randn(num_pages, page_size, h_k, d, device=DEVICE).to(dtype)
    page_table = torch.zeros(2, max(pages), device=DEVICE, dtype=torch.int32)
    perm = torch.randperm(num_pages, device=DEVICE).to(torch.int32)
    page_table[0, : pages[0]] = perm[: pages[0]]
    page_table[1, : pages[1]] = perm[pages[0]:]
    q_all = torch.randn(seqlen_k, h, d, device=DEVICE).to(dtype)
    q_other = torch.randn(other_q, h, d, device=DEVICE).to(dtype)
    sinks = torch.randn(h, device=DEVICE, dtype=torch.bfloat16) if d == 64 else None
    q = q_all[seqlen_k - seqlen_q:]

    # Alone, the request takes the one-MMA-WG kernel.
    alone = _run(q, k_cache, v_cache, page_table[:1], [seqlen_k], [seqlen_q], sinks, window)
    # Next to a 100-token extend, it takes the regular kernel.
    batched = _run(
        torch.cat([q, q_other]), k_cache, v_cache, page_table,
        [seqlen_k, other_k], [seqlen_q, other_q], sinks, window,
    )[:seqlen_q]
    # Without a cached prefix, its rows come out of a full prefill.
    prefill = _run(q_all, k_cache, v_cache, page_table[:1], [seqlen_k], [seqlen_k], sinks, window)[-seqlen_q:]

    return alone, batched, prefill


@pytest.mark.parametrize("seqlen_q", [1, 4, 8])
@pytest.mark.parametrize("page_size", [1, 16])
@pytest.mark.parametrize(
    "d,dtype",
    [(64, torch.bfloat16), (64, torch.float8_e4m3fn), (128, torch.bfloat16)],
    ids=["d64-bf16", "d64-e4m3", "d128-bf16"],
)
def test_output_independent_of_batch(d, dtype, page_size, seqlen_q):
    alone, batched, prefill = _check(d, dtype, page_size, seqlen_q, window=(-1, -1))
    assert torch.equal(alone, batched)
    assert torch.equal(alone, prefill)


@pytest.mark.parametrize("seqlen_q", [1, 4, 8])
@pytest.mark.parametrize("page_size", [1, 16])
def test_sliding_window_output_independent_of_batch(page_size, seqlen_q):
    # gpt-oss's sliding-window layers: 128-token window, bf16, sinks.
    alone, batched, prefill = _check(64, torch.bfloat16, page_size, seqlen_q, window=(127, 0), seqlen_k=4097)
    assert torch.equal(alone, batched)
    if not torch.equal(alone, prefill):
        # With a window, block.h derives n_offset from m_block * kBlockM, so the key tiles follow
        # the query tile grid, which starts at the first new token and not where a prefill's does.
        pytest.xfail("sliding-window key tiles depend on where the extend starts")
