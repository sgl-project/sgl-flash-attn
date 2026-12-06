# Adapted from test_flash_attn_unused_kv_tail in Dao-AILab/flash-attention hopper/test_flash_attn.py (#3174)
import pytest
import torch
from einops import rearrange


def is_hopper():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


@pytest.mark.skipif(not is_hopper(), reason="the TMA K/V path is SM90 only")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("causal,window", [(False, None), (True, None), (True, 256)])
@pytest.mark.parametrize("seqlen_q", [1, 256])
@pytest.mark.parametrize(
    "varlen,page_size", [(True, None), (False, None), (False, 128), (False, 176), (False, 256)]
)
def test_unused_kv_tail(varlen, page_size, seqlen_q, causal, window, d, dtype):
    # Keys past seqused_k / cache_seqlens can hold anything, for example NaN left in a KV cache page by its
    # previous owner, and must not change the output. varlen is a packed K/V buffer with seqused_k, otherwise
    # a KV cache, dense or paged. Paged KV takes the TMA path when the page size is a multiple of kBlockN
    # and seqlen_q is large, and the cp.async path otherwise. A sliding window makes the kernel start the
    # K/V loop at an n_offset past 0.
    from sgl_fa3 import flash_attn_varlen_func, flash_attn_with_kvcache

    if window is not None and page_size is not None:
        pytest.skip("local attention never takes the paged TMA path")
    device = "cuda"
    torch.random.manual_seed(0)
    batch_size, nheads, nheads_kv, cap = 4, 8, 2, 2816  # cap is a multiple of every page size
    seqlens_k = torch.tensor([100, 1000, 37, 2000], device=device, dtype=torch.int32)
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device).to(dtype)
    k = torch.randn(batch_size, cap, nheads_kv, d, device=device)
    v = torch.randn(batch_size, cap, nheads_kv, d, device=device)
    unused = (torch.arange(cap, device=device) >= seqlens_k[:, None])[..., None, None]
    window_size = (-1, -1) if window is None else (window, 0)

    def attention(fill):
        k_cache = k.masked_fill(unused, fill).to(dtype)
        v_cache = v.masked_fill(unused, fill).to(dtype)
        if varlen:
            cu_seqlens_q = torch.arange(0, batch_size + 1, device=device, dtype=torch.int32) * seqlen_q
            cu_seqlens_k = torch.arange(0, batch_size + 1, device=device, dtype=torch.int32) * cap
            out = flash_attn_varlen_func(
                q.flatten(0, 1), k_cache.flatten(0, 1), v_cache.flatten(0, 1), cu_seqlens_q, cu_seqlens_k,
                max_seqlen_q=seqlen_q, max_seqlen_k=cap, seqused_k=seqlens_k, causal=causal,
                window_size=window_size,
            )
            out = out[0] if isinstance(out, tuple) else out
            return out.unflatten(0, (batch_size, seqlen_q))
        page_table = None
        if page_size is not None:
            k_cache, v_cache = (
                rearrange(x, "b (n p) h d -> (b n) p h d", p=page_size) for x in (k_cache, v_cache)
            )
            page_table = torch.arange(k_cache.shape[0], device=device, dtype=torch.int32).view(batch_size, -1)
        out = flash_attn_with_kvcache(
            q, k_cache, v_cache, cache_seqlens=seqlens_k, page_table=page_table, causal=causal,
            window_size=window_size,
        )
        return out[0] if isinstance(out, tuple) else out

    ref = attention(0.0)
    assert ref.isfinite().all()
    assert torch.equal(attention(float("nan")), ref)
