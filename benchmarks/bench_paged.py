# Memory and time of a paged KV cache vs a contiguous cache for sequences of different lengths.
# Run: python -m benchmarks.bench_paged [--dtype float16] [--seqs 16] [--max-len 16384]
import argparse, random, time, torch
from bindings.loader import load_decode
from bindings.paged import PagedKVCache

p = argparse.ArgumentParser()
p.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
p.add_argument("--seqs", type=int, default=16); p.add_argument("--heads", type=int, default=32)
p.add_argument("--kv-heads", type=int, default=8); p.add_argument("--max-len", type=int, default=16384)
p.add_argument("--block", type=int, default=64)
a = p.parse_args()
DT = getattr(torch, a.dtype); random.seed(0)
lens = [random.randint(a.max_len // 16, a.max_len) for _ in range(a.seqs)]
lens[0] = a.max_len
elem = torch.empty((), dtype=DT).element_size()
contig = a.seqs * a.max_len * a.kv_heads * 64 * elem * 2
cache = PagedKVCache(sum(-(-L // a.block) for L in lens), a.kv_heads, a.block, DT)
sids = []
for L in lens:
    s = cache.new_sequence(); sids.append(s)
    for t in range(0, L, 4096):
        n = min(4096, L - t)
        cache.append(s, torch.randn(a.kv_heads, n, 64, device="cuda", dtype=DT), torch.randn(a.kv_heads, n, 64, device="cuda", dtype=DT))
paged = cache.used_bytes()
print(f"{a.seqs} sequences, lengths {min(lens)}..{max(lens)}, {a.kv_heads} K/V heads, block {a.block}")
print(f"contiguous cache (every sequence reserves {a.max_len} tokens): {contig/2**20:9.1f} MiB")
print(f"paged cache (only blocks in use):                          {paged/2**20:9.1f} MiB  ({contig/paged:.2f}x smaller)")
q = torch.randn(a.seqs, a.heads, 1, 64, device="cuda", dtype=DT)
def bench(fn, it=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / it * 1e3
t_paged = bench(lambda: cache.decode(q, sids))
K = torch.zeros(a.seqs, a.kv_heads, a.max_len, 64, device="cuda", dtype=DT); V = torch.zeros_like(K)
dext = load_decode(); L = torch.tensor(lens, dtype=torch.int32)
t_cont = bench(lambda: dext.decode(q, K, V, L, 512))
print(f"decode step: contiguous {t_cont:.3f} ms, paged {t_paged:.3f} ms")
