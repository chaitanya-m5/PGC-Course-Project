"""GPU tests for decoding over an INT8-quantised KV cache."""
import pytest
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
from bindings.kvquant import quantize_kv, dequantize_kv, decode_int8, kv_bytes

TOL_KERNEL = {torch.float32: 3e-5, torch.float16: 4e-3, torch.bfloat16: 3e-2}   # kernel vs reference on the SAME quantised cache
TOL_QUANT = 3e-2                                                                  # quantised vs original FP data

def reference(q, k, v, lengths):
    B, H = q.shape[:2]
    g = H // k.size(1)
    out = torch.zeros(B, H, 1, 64, dtype=torch.float64, device=q.device)
    for b in range(B):
        L = int(lengths[b])
        if L == 0:
            continue
        kk = k[b, :, :L].double().repeat_interleave(g, 0)
        vv = v[b, :, :L].double().repeat_interleave(g, 0)
        out[b] = ((q[b].double() @ kk.transpose(-1, -2)) / 8.0).softmax(-1) @ vv
    return out

def test_quantize_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 100, 64, device="cuda") * 5
    q, s = quantize_kv(x, block=32)
    assert q.dtype == torch.int8 and s.shape == (2, 3, 100) and q.abs().max().item() <= 127
    err = (dequantize_kv(q, s) - x).abs()
    assert (err <= s[..., None] * 0.5 + 1e-6).all()                       # rounding error is at most half a step

def test_zero_rows_do_not_divide_by_zero():
    q, s = quantize_kv(torch.zeros(1, 1, 8, 64, device="cuda"))
    assert torch.isfinite(s).all() and (q == 0).all()

def test_cache_is_smaller():
    x = torch.randn(1, 8, 4096, 64, device="cuda", dtype=torch.float16)
    q, s = quantize_kv(x)
    assert kv_bytes(q, s) < 0.55 * x.numel() * x.element_size()

@pytest.mark.parametrize("dtype", list(TOL_KERNEL))
@pytest.mark.parametrize("H,Hkv", [(4, 4), (8, 2), (8, 1), (14, 2)])
@pytest.mark.parametrize("N,chunk", [(1, 256), (37, 16), (1000, 300), (4096, 512), (5000, 1000)])
def test_matches_reference(dtype, H, Hkv, N, chunk):
    torch.manual_seed(0)
    B = 2
    q = torch.randn(B, H, 1, 64, device="cuda", dtype=dtype)
    k, v = (torch.randn(B, Hkv, N, 64, device="cuda", dtype=dtype) for _ in range(2))
    kq, ks = quantize_kv(k); vq, vs = quantize_kv(v)
    lengths = torch.tensor([N, max(1, N // 2)], dtype=torch.int32)
    got = decode_int8(q, kq, ks, vq, vs, lengths, chunk)
    assert got.dtype == dtype and torch.isfinite(got).all()
    same = reference(q, dequantize_kv(kq, ks), dequantize_kv(vq, vs), lengths)
    assert (got.double() - same).abs().max().item() < TOL_KERNEL[dtype]
    orig = reference(q, k, v, lengths)
    assert (got.double() - orig).abs().max().item() < TOL_QUANT

def test_split_count_does_not_change_result():
    torch.manual_seed(1)
    q = torch.randn(1, 8, 1, 64, device="cuda")
    k, v = (torch.randn(1, 8, 3000, 64, device="cuda") for _ in range(2))
    kq, ks = quantize_kv(k); vq, vs = quantize_kv(v)
    L = torch.tensor([3000], dtype=torch.int32)
    base = decode_int8(q, kq, ks, vq, vs, L, 3000)
    for chunk in (128, 500, 1024):
        assert (decode_int8(q, kq, ks, vq, vs, L, chunk) - base).abs().max().item() < 3e-5

def test_empty_cache_and_garbage_past_length():
    torch.manual_seed(2)
    q = torch.randn(2, 2, 1, 64, device="cuda")
    k, v = (torch.randn(2, 2, 600, 64, device="cuda") for _ in range(2))
    kq, ks = quantize_kv(k); vq, vs = quantize_kv(v)
    kq[:, :, 300:] = 127; ks[:, :, 300:] = 1e4; vs[:, :, 300:] = 1e4      # must be ignored
    lengths = torch.tensor([0, 300], dtype=torch.int32)
    got = decode_int8(q, kq, ks, vq, vs, lengths, 128)
    assert (got[0] == 0).all() and torch.isfinite(got).all()
    same = reference(q, dequantize_kv(kq, ks), dequantize_kv(vq, vs), lengths)
    assert (got.double() - same).abs().max().item() < 3e-5

def test_bad_inputs():
    q = torch.randn(1, 2, 1, 64, device="cuda")
    k = torch.randn(1, 2, 16, 64, device="cuda")
    kq, ks = quantize_kv(k)
    L = torch.tensor([16], dtype=torch.int32)
    with pytest.raises(RuntimeError):
        decode_int8(q, k, ks, kq, ks, L, 16)                  # float K instead of int8
    with pytest.raises(RuntimeError):
        decode_int8(q, kq, ks.half(), kq, ks, L, 16)          # wrong scale dtype
