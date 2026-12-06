# Adapted from test_flash_attn_unused_kv_tail in Dao-AILab/flash-attention hopper/test_flash_attn.py (#3174)
import os

import pytest
import torch
from einops import rearrange
from test_flash_attention import attention_ref


def is_hopper():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


LAYOUTS = [(True, None), (False, None), (False, 128), (False, 176), (False, 256)]
SEQLENS_K = [100, 1000, 37, 2000]
CAP = 2816  # a multiple of every page size


def _inputs(seqlen_q, d, dtype):
    device = "cuda"
    torch.random.manual_seed(0)
    batch_size, nheads, nheads_kv = 4, 8, 2
    seqlens_k = torch.tensor(SEQLENS_K, device=device, dtype=torch.int32)
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device).to(dtype)
    k = torch.randn(batch_size, CAP, nheads_kv, d, device=device).to(dtype)
    v = torch.randn(batch_size, CAP, nheads_kv, d, device=device).to(dtype)
    unused = torch.arange(CAP, device=device) >= seqlens_k[:, None]
    return q, k, v, seqlens_k, unused


def _attention(q, k, v, seqlens_k, unused, fill, varlen, page_size, causal, window_size, num_splits=1):
    # Rows past seqlens_k get `fill`. varlen is a packed K/V buffer with seqused_k, otherwise a KV cache,
    # dense or paged.
    from sgl_fa3 import flash_attn_varlen_func, flash_attn_with_kvcache

    batch_size, seqlen_q = q.shape[:2]
    tail = unused[..., None, None]
    k_cache = k.float().masked_fill(tail, fill).to(k.dtype)
    v_cache = v.float().masked_fill(tail, fill).to(v.dtype)
    if varlen:
        cu_seqlens_q = torch.arange(0, batch_size + 1, device=q.device, dtype=torch.int32) * seqlen_q
        cu_seqlens_k = torch.arange(0, batch_size + 1, device=q.device, dtype=torch.int32) * CAP
        out = flash_attn_varlen_func(
            q.flatten(0, 1), k_cache.flatten(0, 1), v_cache.flatten(0, 1), cu_seqlens_q, cu_seqlens_k,
            max_seqlen_q=seqlen_q, max_seqlen_k=CAP, seqused_k=seqlens_k, causal=causal,
            window_size=window_size, num_splits=num_splits,
        )
        out = out[0] if isinstance(out, tuple) else out
        return out.unflatten(0, (batch_size, seqlen_q))
    page_table = None
    if page_size is not None:
        k_cache, v_cache = (rearrange(x, "b (n p) h d -> (b n) p h d", p=page_size) for x in (k_cache, v_cache))
        page_table = torch.arange(k_cache.shape[0], device=q.device, dtype=torch.int32).view(batch_size, -1)
    out = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=seqlens_k, page_table=page_table, causal=causal,
        window_size=window_size, num_splits=num_splits,
    )
    return out[0] if isinstance(out, tuple) else out


@pytest.mark.skipif(not is_hopper(), reason="the TMA K/V path is SM90 only")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("causal,window", [(False, None), (True, None), (True, 256)])
@pytest.mark.parametrize("seqlen_q", [1, 256])
@pytest.mark.parametrize("varlen,page_size", LAYOUTS)
def test_unused_kv_tail(varlen, page_size, seqlen_q, causal, window, d, dtype):
    # Keys past seqused_k / cache_seqlens can hold anything, for example NaN left in a KV cache page by its
    # previous owner, and must not change the output. Paged KV takes the TMA path when the page size is a
    # multiple of kBlockN and seqlen_q * h / h_k > kBlockM, and the cp.async path otherwise. A sliding window
    # makes the kernel start the K/V loop at an n_offset past 0.
    if window is not None and page_size is not None:
        pytest.skip("local attention never takes the paged TMA path")
    q, k, v, seqlens_k, unused = _inputs(seqlen_q, d, dtype)
    window_size = (-1, -1) if window is None else (window, 0)
    args = (varlen, page_size, causal, window_size)
    ref = _attention(q, k, v, seqlens_k, unused, 0.0, *args)
    assert ref.isfinite().all()
    assert torch.equal(_attention(q, k, v, seqlens_k, unused, float("nan"), *args), ref)


@pytest.mark.skipif(not is_hopper(), reason="the TMA K/V path is SM90 only")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize(
    "causal,window", [(False, None), (True, None), (True, 256), (False, (256, 256)), (True, 1000)]
)
@pytest.mark.parametrize("seqlen_q", [1, 256])
@pytest.mark.parametrize("varlen,page_size", LAYOUTS)
def test_unused_kv_tail_matches_reference(varlen, page_size, seqlen_q, causal, window, num_splits, d, dtype):
    # With NaN past seqlens_k, the output must match attention_ref on the valid keys alone, within the error
    # budget the other tests in this directory use. A row limit that cleared valid rows would fail here even
    # though it would pass test_unused_kv_tail. The window cases cover the local mainloop's n_offset.
    q, k, v, seqlens_k, unused = _inputs(seqlen_q, d, dtype)
    if window is None:
        window_size = (-1, -1)
    else:
        window_size = window if isinstance(window, tuple) else (window, 0)
    fill = float(os.environ.get("SGL_FA3_TEST_TAIL_FILL", "nan"))  # 0 runs the same check on an unfixed build
    out = _attention(q, k, v, seqlens_k, unused, fill, varlen, page_size, causal, window_size, num_splits)
    key_padding_mask = ~unused
    out_ref, _ = attention_ref(
        q.float(), k.float(), v.float(), None, key_padding_mask, causal=causal, window_size=window_size
    )
    # Pytorch in bf16 for the error budget, as test_flash_attn_kvcache does, with P rounded to FP8 for FP8
    out_pt, _ = attention_ref(
        q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16), None, key_padding_mask,
        causal=causal, window_size=window_size, upcast=False, reorder_ops=True,
        intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
    )
    out, out_ref, out_pt = out.float(), out_ref.float(), out_pt.float()
    assert out.isfinite().all()
    mult = 4 if dtype == torch.float8_e4m3fn else 2
    assert (out - out_ref).abs().max().item() <= mult * (out_pt - out_ref).abs().max().item() + 1e-5
    mult_mean = 3 if dtype == torch.float8_e4m3fn else 1.5
    assert (out - out_ref).abs().mean().item() <= mult_mean * (out_pt - out_ref).abs().mean().item()
