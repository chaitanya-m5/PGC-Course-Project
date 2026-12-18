# Final comparison for the report: this library vs PyTorch's FlashAttention and memory-efficient backends.
#   python -m benchmarks.bench_final                  (prefill + decode, about 10-20 minutes)
#   python -m benchmarks.bench_final --part decode    (only the decode sweep)
#   python -m benchmarks.bench_final --part prefill --max-n 8192
# Writes results/final_prefill.csv, results/final_decode.csv and PNG charts into results/.
import argparse, csv, os, statistics
import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from bindings.loader import load_tc2, load_decode

p = argparse.ArgumentParser()
p.add_argument("--part", default="all", choices=["all", "prefill", "decode"])
p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
p.add_argument("--heads", type=int, default=8, help="heads for the prefill test")
p.add_argument("--max-n", type=int, default=16384, help="largest N for the prefill test")
p.add_argument("--max-cache", type=int, default=65536, help="largest cache length for the decode test")
p.add_argument("--decode-heads", type=int, default=32)
p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16])
a = p.parse_args()
DT = getattr(torch, a.dtype)
GPU = torch.cuda.get_device_name(0)
os.makedirs("results", exist_ok=True)

def median_ms(fn, warm=5, reps=20):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return statistics.median(ts)

def sdpa(backend, q, k, v, causal=False):
    def run():
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return run

def try_time(fn):
    try:
        return median_ms(fn)
    except Exception as e:                       # backend not available for this GPU / shape
        torch.cuda.empty_cache()
        return float("nan")

def fmt(x): return "n/a" if x != x else f"{x:.3f}"

# ----------------------------------------------------------------------------------------------
if a.part in ("all", "prefill"):
    t2 = load_tc2()
    rows = [["gpu", "dtype", "D", "N", "causal", "ours_ms", "flash_ms", "efficient_ms",
             "ours_TFLOPs", "ours_vs_flash", "ours_vs_efficient"]]
    print(f"\nPREFILL  ({GPU}, {a.dtype}, batch 1, {a.heads} heads)   ms: this library | PyTorch Flash | PyTorch efficient")
    for D in (64, 128):
        N = 1024
        while N <= a.max_n:
            q, k, v = (torch.randn(1, a.heads, N, D, device="cuda", dtype=DT) for _ in range(3))
            L = torch.tensor([N], dtype=torch.int32)
            for causal in (False, True):
                ours = min(median_ms(lambda: t2.forward(q, k, v, L, causal, t)) for t in ((32, 64) if D == 64 else (32,)))
                fl = try_time(sdpa(SDPBackend.FLASH_ATTENTION, q, k, v, causal))
                ef = try_time(sdpa(SDPBackend.EFFICIENT_ATTENTION, q, k, v, causal))
                flops = 4 * a.heads * N * N * D * (0.5 if causal else 1.0)
                tf = flops / (ours * 1e-3) / 1e12
                rows.append([GPU, a.dtype, D, N, int(causal), f"{ours:.4f}", fmt(fl), f"{ef:.4f}",
                             f"{tf:.1f}", f"{fl / ours:.2f}" if fl == fl else "n/a", f"{ef / ours:.2f}"])
                print(f"D={D:3d} N={N:6d} causal={int(causal)} | {ours:8.3f} | {fmt(fl):>8} | {ef:8.3f} | "
                      f"{tf:5.1f} TFLOPs | speed-up vs Flash {rows[-1][9]}, vs efficient {rows[-1][10]}")
            N *= 2
    with open("results/final_prefill.csv", "w", newline="") as f: csv.writer(f).writerows(rows)

# ----------------------------------------------------------------------------------------------
if a.part in ("all", "decode"):
    dec = load_decode()
    H = a.decode_heads
    rows = [["gpu", "dtype", "B", "H", "N", "ours_ms", "best_chunk", "flash_ms", "efficient_ms",
             "ours_vs_flash", "ours_vs_efficient", "max_diff_vs_efficient"]]
    print(f"\nDECODE  ({GPU}, {a.dtype}, {H} heads, 1 new token)   ms: this library (best split) | PyTorch Flash | PyTorch efficient")
    for B in a.batches:
        N = 1024
        while N <= a.max_cache:
            need = 2 * B * H * N * 64 * torch.tensor([], dtype=DT).element_size()
            if need > 0.55 * torch.cuda.mem_get_info()[0]:
                print(f"B={B:2d} N={N:6d} | skipped (cache would need {need / 2**30:.1f} GiB)"); break
            torch.manual_seed(0)
            q = torch.randn(B, H, 1, 64, device="cuda", dtype=DT)
            k, v = (torch.randn(B, H, N, 64, device="cuda", dtype=DT) for _ in range(2))
            L = torch.full((B,), N, dtype=torch.int32)
            best, bc = float("inf"), 0
            for c in (128, 256, 512, 1024, 2048, 4096):
                if c <= N:
                    ms = median_ms(lambda: dec.decode(q, k, v, L, c), warm=5, reps=21)
                    if ms < best: best, bc = ms, c
            fl = try_time(sdpa(SDPBackend.FLASH_ATTENTION, q, k, v))
            ef = try_time(sdpa(SDPBackend.EFFICIENT_ATTENTION, q, k, v))
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                refo = F.scaled_dot_product_attention(q, k, v).float()
            diff = (dec.decode(q, k, v, L, bc).float() - refo).abs().max().item()
            rows.append([GPU, a.dtype, B, H, N, f"{best:.4f}", bc, fmt(fl), f"{ef:.4f}",
                         f"{fl / best:.2f}" if fl == fl else "n/a", f"{ef / best:.2f}", f"{diff:.1e}"])
            print(f"B={B:2d} N={N:6d} | {best:8.4f} (chunk {bc:4d}) | {fmt(fl):>8} | {ef:8.4f} | "
                  f"vs Flash {rows[-1][9]}x, vs efficient {rows[-1][10]}x, diff {diff:.0e}")
            del q, k, v; torch.cuda.empty_cache()
            N *= 2
    with open("results/final_decode.csv", "w", newline="") as f: csv.writer(f).writerows(rows)

# ----------------------------------------------------------------------------------------------
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def read(path):
        with open(path) as f: return list(csv.DictReader(f))
    if os.path.exists("results/final_prefill.csv"):
        d = read("results/final_prefill.csv")
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for ax, D in zip(axs, (64, 128)):
            r = [x for x in d if int(x["D"]) == D and x["causal"] == "0"]
            ns = [int(x["N"]) for x in r]
            ax.plot(ns, [float(x["ours_ms"]) for x in r], "o-", color="#0F766E", label="This library")
            ax.plot(ns, [float(x["efficient_ms"]) for x in r], "s-", color="#D97706", label="PyTorch efficient")
            fl = [(n, float(x["flash_ms"])) for n, x in zip(ns, r) if x["flash_ms"] != "n/a"]
            if fl: ax.plot(*zip(*fl), "^-", color="#B4442F", label="PyTorch FlashAttention")
            ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(f"Prefill time, head dim {D}")
            ax.set_xlabel("Tokens"); ax.set_ylabel("ms (lower is better)"); ax.grid(alpha=.3); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig("results/final_prefill.png", dpi=160)
    if os.path.exists("results/final_decode.csv"):
        d = read("results/final_decode.csv")
        fig, ax = plt.subplots(figsize=(7, 4))
        for B in sorted({int(x["B"]) for x in d}):
            r = [x for x in d if int(x["B"]) == B]
            ax.plot([int(x["N"]) for x in r], [float(x["ours_vs_efficient"]) for x in r], "o-", label=f"batch {B}")
        ax.axhline(1, color="#555", ls="--", lw=1)
        ax.set_xscale("log", base=2); ax.set_xlabel("Cache length (tokens)"); ax.set_ylabel("Speed-up over PyTorch efficient")
        ax.set_title("Decode step"); ax.grid(alpha=.3); ax.legend(frameon=False); fig.tight_layout()
        fig.savefig("results/final_decode.png", dpi=160)
except Exception as e:
    print("charts skipped:", e)
print("\nSaved results/final_prefill.csv, results/final_decode.csv and the PNG charts (if the run included them).")
