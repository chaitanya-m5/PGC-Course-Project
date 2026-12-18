# Tensor-core prefill vs the scalar kernel vs PyTorch. Run: python -m benchmarks.bench_tc [--dtype float16|bfloat16]
import argparse, time, torch
import torch.nn.functional as F
from bindings.loader import load_tc, load_ext

p = argparse.ArgumentParser()
p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
p.add_argument("--heads", type=int, default=8)
p.add_argument("--max-n", type=int, default=16384)
a = p.parse_args()
DT = getattr(torch, a.dtype)
tc, sc = load_tc(), load_ext(16)

def bench(fn, it=10):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it * 1e3

print("dtype", a.dtype, "| columns: N, causal, tensor-core ms, scalar ms, PyTorch efficient ms, speed-up vs scalar, tc / PyTorch")
N = 1024
while N <= a.max_n:
    q, k, v = (torch.randn(1, a.heads, N, 64, device="cuda", dtype=DT) for _ in range(3))
    L = torch.tensor([N], dtype=torch.int32)
    for causal in (False, True):
        t_tc = bench(lambda: tc.forward(q, k, v, L, causal))
        t_sc = bench(lambda: sc.forward(q, k, v, L, causal))
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
            t_pt = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal))
        err = (tc.forward(q, k, v, L, causal).double() - F.scaled_dot_product_attention(q.double(), k.double(), v.double(), is_causal=causal)).abs().max().item()
        print(f"{N:6d} {int(causal)} {t_tc:8.3f} {t_sc:8.3f} {t_pt:8.3f}  {t_sc/t_tc:5.2f}x  {t_tc/t_pt:5.2f}  err {err:.1e}")
    N *= 2
