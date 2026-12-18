# INT8 KV cache vs FP16 KV cache vs PyTorch efficient attention, decode step.
# Run: python -m benchmarks.bench_q8 [--dtype float16] [--heads 32] [--kv-heads 32] [--batches 1 4 8]
# Writes results/q8_decode.csv. Decoding is memory-bound, so fewer bytes per cached token should mean less time.
import argparse, csv, os, statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from bindings.loader import load_decode
from bindings.kvquant import quantize_kv, decode_int8, kv_bytes

p = argparse.ArgumentParser()
p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
p.add_argument("--heads", type=int, default=32)
p.add_argument("--kv-heads", type=int, default=32)
p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
p.add_argument("--max-n", type=int, default=65536)
a = p.parse_args()
DT, H, Hkv = getattr(torch, a.dtype), a.heads, a.kv_heads
dec = load_decode()
GPU = torch.cuda.get_device_name(0)

def ms(fn, warm=5, reps=21):
    for _ in range(warm): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.median(ts)

rows = [["gpu", "dtype", "B", "H", "Hkv", "N", "fp16_ms", "int8_ms", "pytorch_ms", "int8_vs_fp16", "int8_vs_pytorch",
         "fp16_cache_MiB", "int8_cache_MiB", "cache_ratio", "rel_L2_error", "min_cosine"]]
print(f"{GPU} | {a.dtype} | {H} query heads, {Hkv} K/V heads | ms: FP16 cache | INT8 cache | PyTorch efficient")
for B in a.batches:
    N = 1024
    while N <= a.max_n:
        need = 2 * B * Hkv * N * 64 * 2 * 1.7 + (2 * B * H * N * 64 * 2 if Hkv < H else 0)
        if need > 0.55 * torch.cuda.mem_get_info()[0]:
            print(f"B={B:2d} N={N:6d} | skipped (not enough GPU memory)"); break
        torch.manual_seed(0)
        q = torch.randn(B, H, 1, 64, device="cuda", dtype=DT)
        k, v = (torch.randn(B, Hkv, N, 64, device="cuda", dtype=DT) for _ in range(2))
        kq, ks = quantize_kv(k); vq, vs = quantize_kv(v)
        L = torch.full((B,), N, dtype=torch.int32)
        chunks = [c for c in (256, 512, 1024, 2048) if c <= N] or [N]
        t16 = min(ms(lambda: dec.decode(q, k, v, L, c)) for c in chunks)
        t8 = min(ms(lambda: decode_int8(q, kq, ks, vq, vs, L, c)) for c in chunks)
        kk, vv = (k.repeat_interleave(H // Hkv, 1), v.repeat_interleave(H // Hkv, 1)) if Hkv < H else (k, v)
        def pt():
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return F.scaled_dot_product_attention(q, kk, vv)
        tp = ms(pt)
        o16 = dec.decode(q, k, v, L, chunks[-1]).float(); o8 = decode_int8(q, kq, ks, vq, vs, L, chunks[-1]).float()
        rel = ((o8 - o16).norm() / o16.norm()).item()
        cos = F.cosine_similarity(o8.flatten(0, 2), o16.flatten(0, 2), dim=-1).min().item()
        b16 = (k.numel() + v.numel()) * k.element_size(); b8 = kv_bytes(kq, ks) + kv_bytes(vq, vs)
        rows.append([GPU, a.dtype, B, H, Hkv, N, f"{t16:.4f}", f"{t8:.4f}", f"{tp:.4f}", f"{t16 / t8:.2f}", f"{tp / t8:.2f}",
                     f"{b16 / 2**20:.1f}", f"{b8 / 2**20:.1f}", f"{b16 / b8:.2f}", f"{rel:.1e}", f"{cos:.6f}"])
        print(f"B={B:2d} N={N:6d} | {t16:8.4f} | {t8:8.4f} | {tp:8.4f} | INT8 is {t16 / t8:.2f}x vs FP16 cache, {tp / t8:.2f}x vs PyTorch | "
              f"cache {b16 / 2**20:8.1f} -> {b8 / 2**20:8.1f} MiB | rel err {rel:.1e}, min cosine {cos:.5f}")
        del q, k, v, kq, vq, kk, vv; torch.cuda.empty_cache()
        N *= 2
os.makedirs("results", exist_ok=True)
tag = "" if Hkv == H else f"_kv{Hkv}"
with open(f"results/q8_decode{tag}.csv", "w", newline="") as f: csv.writer(f).writerows(rows)
print(f"Saved results/q8_decode{tag}.csv")
