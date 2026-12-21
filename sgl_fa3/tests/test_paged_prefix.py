"""Prefix reuse must preserve the output for the shared query suffix."""

import pytest
import torch

from sgl_fa3 import flash_attn_with_kvcache, get_scheduler_metadata


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="covers the SM90 one-warpgroup cutoff",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("page_size", [1, 64])
@pytest.mark.parametrize("heads,kv_heads", [(14, 2), (32, 8)])
def test_paged_shared_suffix(dtype, page_size, heads, kv_heads):
    # At 165 tokens the context fits a 192-column KV tile but not a 128-column tile.
    length, dim = 165, 64
    generator = torch.Generator(device="cuda").manual_seed(1234)

    def sample(num_heads):
        return (
            torch.randn(
                length, num_heads, dim, device="cuda", dtype=dtype, generator=generator
            )
            * 0.5
        )

    q = sample(heads)
    pages = (length + page_size - 1) // page_size

    def cache():
        buf = q.new_zeros(pages, page_size, kv_heads, dim)
        buf.flatten(0, 1)[:length].copy_(sample(kv_heads))
        return buf

    k, v = cache(), cache()
    table = torch.arange(pages, device="cuda", dtype=torch.int32)[None]
    lengths = torch.tensor([length], device="cuda", dtype=torch.int32)

    def attend(n, *, precompute=False):
        cu_q = torch.tensor([0, n], device="cuda", dtype=torch.int32)
        metadata = None
        if precompute:
            metadata = get_scheduler_metadata(
                batch_size=1,
                max_seqlen_q=n,
                max_seqlen_k=length,
                num_heads=heads,
                num_heads_k=kv_heads,
                headdim=dim,
                cache_seqlens=lengths,
                qkv_dtype=dtype,
                cu_seqlens_q=cu_q,
                page_size=page_size,
                causal=True,
                num_splits=1,
            )
        return flash_attn_with_kvcache(
            q=q[-n:],
            k_cache=k,
            v_cache=v,
            page_table=table,
            cache_seqlens=lengths,
            cu_seqlens_q=cu_q,
            scheduler_metadata=metadata,
            max_seqlen_q=n,
            causal=True,
            num_splits=1,
        )

    full = attend(length)
    boundary = 64 // (heads // kv_heads)
    for n in (1, boundary, boundary + 1):
        torch.testing.assert_close(attend(n), full[-n:], rtol=0, atol=0)
    # Decode can reuse metadata prepared before the forward call.
    torch.testing.assert_close(attend(1, precompute=True), full[-1:], rtol=0, atol=0)
