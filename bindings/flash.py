"""Differentiable attention: fused tensor-core forward (bindings/tc2_kernel.cu) + memory-efficient backward.

The forward kernel never builds the N x N matrix and saves only the output and the per-row log-sum-exp (LSE).
The backward pass recomputes the probabilities P = exp(S - LSE) one block of query rows at a time (FlashAttention
recomputation idea), so extra memory is O(B*H*chunk*N), not O(B*H*N*N). The block products use cuBLAS in FP32.

    from bindings.flash import attention
    out = attention(q, k, v, lengths=None, causal=True)      # q, k, v: [B, H, N, 64 or 128], fp16 / bf16, CUDA
    out.sum().backward()                                     # fills q.grad, k.grad, v.grad
"""
import torch
from .loader import load_tc2

_ext = None

def _e():
    global _ext
    if _ext is None:
        _ext = load_tc2()
    return _ext

def attention_backward(q, k, v, out, lse, dout, lengths, causal, budget_bytes=96 << 20):
    """Gradients (dq, dk, dv) of attention with padding lengths and optional causal mask. FP32 math inside."""
    B, H, N, D = q.shape
    scale = D ** -0.5
    qf, kf, vf, dof = q.float(), k.float(), v.float(), dout.float()
    delta = (dof * out.float()).sum(-1)                              # [B, H, N]: rowsum(dO * O)
    dq = torch.empty_like(qf)
    dk = torch.zeros_like(kf)
    dv = torch.zeros_like(vf)
    chunk = int(max(64, min(N, budget_bytes // max(1, B * H * N * 4))))
    keys = torch.arange(N, device=q.device).view(1, 1, 1, N)
    L = lengths.to(q.device).view(B, 1, 1, 1)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        rows = torch.arange(i0, i1, device=q.device).view(1, 1, -1, 1)
        valid = (keys < L) & (rows < L)
        if causal:
            valid = valid & (keys <= rows)
        s = torch.matmul(qf[:, :, i0:i1], kf.transpose(-1, -2)) * scale          # [B, H, c, N]
        p = torch.exp(s - lse[:, :, i0:i1, None]).masked_fill(~valid, 0.0)       # LSE = +inf rows give P = 0
        dv += torch.matmul(p.transpose(-1, -2), dof[:, :, i0:i1])
        dp = torch.matmul(dof[:, :, i0:i1], vf.transpose(-1, -2))
        ds = p * (dp - delta[:, :, i0:i1, None])
        dq[:, :, i0:i1] = torch.matmul(ds, kf) * scale
        dk += torch.matmul(ds.transpose(-1, -2), qf[:, :, i0:i1]) * scale
        del s, p, dp, ds
    return dq.to(q.dtype), dk.to(q.dtype), dv.to(q.dtype)

class _Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, lengths, causal, tile):
        out, lse = _e().forward_lse(q.contiguous(), k.contiguous(), v.contiguous(), lengths, causal, tile)
        ctx.save_for_backward(q, k, v, out, lse, lengths)
        ctx.causal = causal
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, lengths = ctx.saved_tensors
        dq, dk, dv = attention_backward(q, k, v, out, lse, dout.contiguous(), lengths, ctx.causal)
        return dq, dk, dv, None, None, None

def attention(q, k, v, lengths=None, causal=False, tile=0):
    """Fused attention with autograd support. Rows >= lengths[b] of the output are zero."""
    if lengths is None:
        lengths = torch.full((q.size(0),), q.size(2), dtype=torch.int32)
    return _Attention.apply(q, k, v, lengths.to(torch.int32), causal, tile)
