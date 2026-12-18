# v2 tensor-core kernel: head dim 64/128, tile sweep, forward and forward+backward, vs the v1 kernel and PyTorch.
# Run: python -m benchmarks.bench_tc2 [--dtype float16|bfloat16] [--heads 8] [--max-n 16384]
import argparse, time, torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from bindings.loader import load_tc2, load_tc
from bindings.flash import attention

p = argparse.ArgumentParser()
p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
p.add_argument("--heads", type=int, default=8)
p.add_argument("--max-n", type=int, default=16384)
a = p.parse_args()
DT = getattr(torch, a.dtype)
t2, t1 = load_tc2(), load_tc()

def bench(fn, it=10):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it * 1e3

print("FORWARD ms | columns: D, N, causal, v2 tile32, v2 tile64 (D=64 only), v1 (D=64 only), PyTorch efficient, v2 best / PyTorch")
for D in (64, 128):
    N = 1024
    while N <= a.max_n:
        q, k, v = (torch.randn(1, a.heads, N, D, device="cuda", dtype=DT) for _ in range(3))
        L = torch.tensor([N], dtype=torch.int32)
        for causal in (False, True):
            r32 = bench(lambda: t2.forward(q, k, v, L, causal, 32))
            r64 = bench(lambda: t2.forward(q, k, v, L, causal, 64)) if D == 64 else float("nan")
            r1 = bench(lambda: t1.forward(q, k, v, L, causal)) if D == 64 else float("nan")
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                rp = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal))
            best = min(x for x in (r32, r64) if x == x)
            print(f"D={D:3d} N={N:6d} causal={int(causal)} | {r32:8.3f} {r64:8.3f} {r1:8.3f} {rp:8.3f} | {best/rp:5.2f}")
        N *= 2

print("\nFORWARD + BACKWARD ms (training step) | columns: D, N, causal, this library, PyTorch efficient")
for D in (64, 128):
    for N in (1024, 2048, 4096):
        if N > a.max_n: break
        for causal in (False, True):
            q, k, v = (torch.randn(1, a.heads, N, D, device="cuda", dtype=DT, requires_grad=True) for _ in range(3))
            def mine():
                attention(q, k, v, causal=causal).float().sum().backward()
            def torch_ref():
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    F.scaled_dot_product_attention(q, k, v, is_causal=causal).float().sum().backward()
            print(f"D={D:3d} N={N:6d} causal={int(causal)} | {bench(mine, 5):8.3f} {bench(torch_ref, 5):8.3f}")
    torch.cuda.empty_cache()
print("\npeak memory of one forward+backward at N=4096, D=64 (MiB):")
q, k, v = (torch.randn(1, a.heads, 4096, 64, device="cuda", dtype=DT, requires_grad=True) for _ in range(3))
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
attention(q, k, v, causal=True).float().sum().backward(); torch.cuda.synchronize()
print(f"  this library: {(torch.cuda.max_memory_allocated() - base) / 2**20:.1f}")
