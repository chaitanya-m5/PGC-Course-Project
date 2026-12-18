"""INT8 KV-cache helpers: per-token, per-head symmetric quantisation (scale = max|x| / 127).

    from bindings.kvquant import quantize_kv, decode_int8
    kq, ks = quantize_kv(k)            # k: [B, Hkv, N, 64] -> int8 tensor + float32 scales [B, Hkv, N]
    vq, vs = quantize_kv(v)
    out = decode_int8(q, kq, ks, vq, vs, lengths, chunk=512)      # q: [B, H, 1, 64]
The cache takes 68 bytes per token and head instead of 128 (FP16): 1.88x smaller.
"""
import torch
from .loader import load_decode_q8

_ext = None

def quantize_kv(x, block=4096):
    """x: [B, Hkv, N, 64] (any float dtype) -> (int8 [B, Hkv, N, 64], float32 scales [B, Hkv, N])."""
    q = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    s = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    for i in range(0, x.size(2), block):                      # chunked so the FP32 temporary stays small
        xb = x[:, :, i:i + block].float()
        sc = (xb.abs().amax(-1) / 127.0).clamp_min(1e-8)
        q[:, :, i:i + block] = torch.round(xb / sc[..., None]).clamp_(-127, 127).to(torch.int8)
        s[:, :, i:i + block] = sc
    return q, s

def dequantize_kv(q, s, dtype=torch.float32):
    return (q.float() * s[..., None]).to(dtype)

def kv_bytes(q, s):
    return q.numel() * q.element_size() + s.numel() * s.element_size()

def decode_int8(q, kq, ks, vq, vs, lengths, chunk=512, check=True):
    global _ext
    if _ext is None:
        _ext = load_decode_q8()
    return _ext.decode_q8(q, kq, ks, vq, vs, lengths, chunk, check)
