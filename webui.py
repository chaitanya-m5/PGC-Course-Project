# Interface for the attention project.  Run from the project folder:
#     python webui.py
# then open http://127.0.0.1:7860 (it usually opens by itself).
import glob
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import gradio as gr

try:
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    HAS_CUDA = torch.cuda.is_available()
except Exception:            # lets the CPU-only tabs open without PyTorch
    torch, HAS_CUDA = None, False

HERE = os.path.dirname(os.path.abspath(__file__))
NO_GPU = "No CUDA GPU found in this Python environment. Activate the project venv and run again."
GPU_NAME = torch.cuda.get_device_name(0) if HAS_CUDA else "no GPU"
TOTAL_GIB = torch.cuda.get_device_properties(0).total_memory / 2**30 if HAS_CUDA else 16.0

_ext, _dec = {}, {}


def get_ext(tile):
    if tile not in _ext:
        from bindings.loader import load_ext
        _ext[tile] = load_ext(tile)      # first call compiles (a minute or two)
    return _ext[tile]


def get_dec():
    if "d" not in _dec:
        from bindings.loader import load_decode
        _dec["d"] = load_decode()
    return _dec["d"]


def measure(fn, warm=2, reps=7):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    extra = (torch.cuda.max_memory_allocated() - before) / 2**20
    return statistics.median(times), extra, out


def sdpa(backend, q, k, v, causal):
    def run():
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return run


def prefill_error(out, q, k, v, causal):
    """Largest error against an FP64 reference on 16 sampled query rows."""
    N = q.size(2)
    idx = torch.linspace(0, N - 1, min(N, 16), device=q.device).long().unique()
    s = q[:, :, idx].double() @ k.double().transpose(-1, -2) / 8.0
    if causal:
        j = torch.arange(N, device=q.device)
        s = s.masked_fill(j[None, :] > idx[:, None], float("-inf"))
    ref = s.softmax(-1) @ v.double()
    return (out[:, :, idx].double() - ref).abs().max().item()


# ---------------------------------------------------------------------------------------------
# Look and feel: light theme, plenty of white space, plain-language results.
# ---------------------------------------------------------------------------------------------
import inspect

TEAL, AMBER, RED, INK, MUTED, GRID = "#0F766E", "#D97706", "#B4442F", "#1F2937", "#6B7280", "#E5E7EB"
DTYPES = {"FP32 (full precision)": "float32", "FP16 (half precision)": "float16", "BF16 (bfloat16)": "bfloat16"}
CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; background: #F8FAFC !important; }
.hero { padding: 28px 8px 8px 8px; }
.hero h1 { font-size: 30px; margin: 0 0 6px 0; color: #111827; }
.hero p { font-size: 16px; color: #4B5563; margin: 0; line-height: 1.55; }
.pill { display: inline-block; margin-top: 12px; padding: 4px 12px; border-radius: 999px;
        background: #E6F4F1; color: #0F766E; font-size: 13px; font-weight: 600; }
.card { background: #FFFFFF !important; border: 1px solid #E5E7EB !important; border-radius: 14px !important;
        padding: 18px !important; box-shadow: 0 1px 2px rgba(16,24,40,.04); }
.intro { color: #4B5563; font-size: 15px; line-height: 1.6; margin-bottom: 6px; }
.verdict { font-size: 16px; line-height: 1.7; }
.verdict h3 { margin: 0 0 6px 0; }
button.primary, .gr-button-primary { font-size: 16px !important; padding: 12px 0 !important; border-radius: 10px !important; }
.tab-nav button, button[role=tab] { font-size: 15px !important; padding: 10px 16px !important; }
footer { display: none !important; }
"""
THEME = gr.themes.Soft(primary_hue="teal", secondary_hue="amber", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]).set(
    body_background_fill="#F8FAFC", block_background_fill="#FFFFFF", block_border_width="1px")
FORCE_LIGHT_JS = "() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }"


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9CA3AF")
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def bar_pair(df, title):
    ok = df[df["ms"].notna()]
    colors = [TEAL, AMBER, RED, "#6B7280"][: len(ok)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="white")
    for a, col, ttl in ((ax[0], "ms", "Time per run (ms) - lower is better"), (ax[1], "MiB", "Extra GPU memory (MiB) - lower is better")):
        bars = a.bar(ok["Method"], ok[col], color=colors, width=0.55)
        a.set_title(ttl, fontsize=11, color=INK, loc="left", pad=10)
        a.bar_label(bars, fmt="%.3g", fontsize=10, color=INK, padding=3)
        a.tick_params(axis="x", labelrotation=12)
        style_axes(a)
    fig.suptitle(title, fontsize=13, color=INK, x=0.02, ha="left")
    fig.tight_layout()
    return fig


def verdict(title, lines):
    return f"### {title}\n" + "\n".join(f"- {x}" for x in lines)


def compare_line(mine, ref, what="PyTorch (efficient)"):
    r = ref / mine
    return (f"**{r:.2f}x faster** than {what}." if r >= 1 else f"**{1 / r:.2f}x slower** than {what}.")


# 1. Speed test -----------------------------------------------------------------
def run_bench(N, causal, dtype_label, tile, batch, heads):
    if not HAS_CUDA:
        return NO_GPU, None, None
    N, tile, batch, heads = int(N), int(tile), int(batch), int(heads)
    dt = getattr(torch, DTYPES[dtype_label]); nb = torch.tensor([], dtype=dt).element_size()
    try:
        ext = get_ext(tile)
        torch.manual_seed(0)
        q, k, v = (torch.randn(batch, heads, N, 64, device="cuda", dtype=dt) for _ in range(3))
        lengths = torch.full((batch,), N, dtype=torch.int32)
        jobs = [("This kernel", lambda: ext.forward(q, k, v, lengths, causal)),
                ("PyTorch efficient", sdpa(SDPBackend.EFFICIENT_ATTENTION, q, k, v, causal)),
                ("PyTorch standard", sdpa(SDPBackend.MATH, q, k, v, causal))]
        free = torch.cuda.mem_get_info()[0]
        rows, notes = [], []
        for name, fn in jobs:
            if name == "PyTorch standard" and 2 * batch * heads * N * N * nb > 0.8 * free:
                rows.append([name, None, None, "skipped"])
                notes.append(f"PyTorch standard was skipped: its score matrix alone needs about "
                             f"{2 * batch * heads * N * N * nb / 2**20:,.0f} MiB, more than the free GPU memory.")
                continue
            try:
                ms, mem, out = measure(fn)
                rows.append([name, round(ms, 3), round(mem, 1), f"{prefill_error(out, q, k, v, causal):.1e}"])
                del out
            except RuntimeError as e:
                rows.append([name, None, None, "out of memory"])
                notes.append(f"{name} ran out of memory.")
            torch.cuda.empty_cache()
        df = pd.DataFrame(rows, columns=["Method", "ms", "MiB", "Max error"])
        mine = df.iloc[0]["ms"]; eff = df[df["Method"] == "PyTorch efficient"]["ms"].iloc[0]
        lines = [f"Setting: {N:,} tokens, {'causal' if causal else 'full'} attention, {DTYPES[dtype_label]}, batch {batch}, {heads} heads.",
                 f"This kernel took **{mine:.2f} ms**, which is " + compare_line(mine, eff) ] + notes
        shown = df.rename(columns={"ms": "Time (ms)", "MiB": "Extra memory (MiB)", "Max error": "Largest error"})
        return verdict("Result", lines), shown, bar_pair(df, f"{N:,} tokens")
    except Exception as e:
        return f"**Something went wrong:** {e}", None, None
    finally:
        torch.cuda.empty_cache()


# 2. Memory ---------------------------------------------------------------------
def human(nbytes):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if nbytes < 1024 or unit == "TiB":
            return f"{nbytes:,.1f} {unit}" if unit != "B" else f"{nbytes:,.0f} B"
        nbytes /= 1024


def memory_calc(log2n, batch, heads, bytes_per, vram):
    N, batch, heads, bytes_per = 2 ** int(log2n), int(batch), int(heads), int(bytes_per)
    score = batch * heads * N * N * bytes_per
    fits = score <= vram * 2**30 * 0.9
    max_n = int(math.sqrt(vram * 2**30 * 0.9 / (batch * heads * bytes_per)))
    text = verdict(f"{N:,} tokens", [
        f"Standard attention stores a score matrix of **{human(score)}**.",
        "This kernel stores **none**, because scores live in small on-chip tiles.",
        (f"Standard attention fits in your {vram:g} GiB of GPU memory." if fits
         else f"Standard attention **does not fit** in your {vram:g} GiB of GPU memory."),
        f"With these settings, standard attention runs out of memory beyond roughly **{max_n:,} tokens**.",
        "Only the score matrix is counted; real standard attention needs even more."])
    xs = [2 ** i for i in range(10, 18)]
    ys = [batch * heads * n * n * bytes_per / 2**30 for n in xs]
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor="white")
    ax.plot(xs, ys, marker="o", color=RED, lw=2, label="Standard attention")
    ax.plot(xs, [0] * len(xs), marker="o", color=TEAL, lw=2, label="This kernel")
    ax.axhline(vram, ls="--", color=MUTED, lw=1.2, label=f"Your GPU ({vram:g} GiB)")
    ax.axvline(N, color=AMBER, lw=2.5, alpha=.8, label="Selected length")
    ax.set_xscale("log", base=2); ax.set_yscale("symlog", linthresh=0.01); ax.set_ylim(bottom=0)
    ax.set_xlabel("Tokens", color=MUTED); ax.set_ylabel("Memory (GiB)", color=MUTED)
    style_axes(ax); ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4); fig.tight_layout()
    return text, fig


# 3. Decoding -------------------------------------------------------------------
def run_decode(N, dtype_label, batch, heads, chunk):
    if not HAS_CUDA:
        return NO_GPU, None, None
    N, batch, heads, chunk = int(N), int(batch), int(heads), int(chunk)
    dt = getattr(torch, DTYPES[dtype_label])
    try:
        ext = get_dec()
        torch.manual_seed(0)
        q = torch.randn(batch, heads, 1, 64, device="cuda", dtype=dt)
        k, v = (torch.randn(batch, heads, N, 64, device="cuda", dtype=dt) for _ in range(2))
        lengths = torch.full((batch,), N, dtype=torch.int32)
        ref = (q.double() @ k.double().transpose(-1, -2) / 8.0).softmax(-1) @ v.double()
        def plain(backend):
            def run():
                with sdpa_kernel(backend):
                    return F.scaled_dot_product_attention(q, k, v)
            return run
        splits = max(1, -(-N // chunk))
        jobs = [(f"This kernel (split x{splits})", lambda: ext.decode(q, k, v, lengths, chunk)),
                ("This kernel (no split)", lambda: ext.decode(q, k, v, lengths, N)),
                ("PyTorch efficient", plain(SDPBackend.EFFICIENT_ATTENTION)),
                ("PyTorch standard", plain(SDPBackend.MATH))]
        rows = []
        for name, fn in jobs:
            ms, mem, out = measure(fn, warm=5, reps=21)
            rows.append([name, round(ms, 4), round(mem, 1), f"{(out.double() - ref).abs().max().item():.1e}"])
        df = pd.DataFrame(rows, columns=["Method", "ms", "MiB", "Max error"])
        best = df.iloc[0]["ms"]; eff = df[df["Method"] == "PyTorch efficient"]["ms"].iloc[0]
        lines = [f"Setting: one new token, {N:,} cached tokens, {DTYPES[dtype_label]}, batch {batch}, {heads} heads.",
                 f"The split kernel took **{best:.3f} ms**, which is " + compare_line(best, eff),
                 "This measures one attention layer only, not the speed of a whole model."]
        shown = df.rename(columns={"ms": "Time (ms)", "MiB": "Extra memory (MiB)", "Max error": "Largest error"})
        return verdict("Result", lines), shown, bar_pair(df, f"Cache of {N:,} tokens")
    except Exception as e:
        return f"**Something went wrong:** {e}", None, None
    finally:
        torch.cuda.empty_cache()


# 4. Text generation ------------------------------------------------------------
_gpt = {}


def load_gpt2():
    if _gpt:
        return _gpt
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    ext = get_ext(32)

    def tiled_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
        assert attention_mask is None and query.shape == key.shape == value.shape
        B, H, N, _ = query.shape
        out = ext.forward(query, key, value, torch.full((B,), N, dtype=torch.int32), True)
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register("tiled_cuda", tiled_attention)
    _gpt["tok"] = AutoTokenizer.from_pretrained("gpt2")
    _gpt["ref"] = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="sdpa").float().cuda().eval()
    _gpt["mine"] = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="tiled_cuda").float().cuda().eval()
    return _gpt


def run_gpt2(prompt, n_new):
    if not HAS_CUDA:
        return NO_GPU, "", ""
    try:
        g = load_gpt2()
        ids = g["tok"](prompt or "Parallel computing on GPUs is", return_tensors="pt").input_ids[:, -400:].cuda()
        texts, times = {}, {}
        with torch.no_grad():
            first = {name: g[name](ids, use_cache=False).logits for name in ("ref", "mine")}
            for name in ("ref", "mine"):
                out = ids
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(int(n_new)):
                    nxt = g[name](out, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
                    out = torch.cat([out, nxt], dim=1)
                b.record(); torch.cuda.synchronize()
                texts[name], times[name] = g["tok"].decode(out[0]), a.elapsed_time(b) / 1000
        diff = (first["ref"] - first["mine"]).abs().max().item()
        same_text = texts["ref"] == texts["mine"]
        lines = [("The two models wrote **exactly the same text**." if same_text else "The two texts **differ** (tiny numeric differences can change a close word choice)."),
                 f"Largest difference in the model's raw scores: {diff:.1e}.",
                 f"Time: standard {times['ref']:.1f} s, this kernel {times['mine']:.1f} s (the model recomputes everything each step, so both are slow)."]
        return verdict("Result", lines), texts["ref"], texts["mine"]
    except Exception as e:
        return f"**Something went wrong:** {e}", "", ""


# 5. Results --------------------------------------------------------------------
def find_images():
    pats = ["graphs/*.png", "results/*.png", "results/**/*.png", "profiles/*.png", "docs/*.png"]
    seen, items = set(), []
    for pat in pats:
        for p in sorted(glob.glob(os.path.join(HERE, pat), recursive=True)):
            if p not in seen:
                seen.add(p)
                items.append((p, os.path.splitext(os.path.basename(p))[0].replace("_", " ")))
    return items


def find_tables():
    return sorted(glob.glob(os.path.join(HERE, "results", "*.csv")))


def show_csv(path):
    return pd.read_csv(path) if path else None


# 6. INT8 cache -----------------------------------------------------------------
# Measured on this project's RTX 5060 Ti: 32 query heads, 32 K/V heads, FP16 compute, head dim 64.
# Columns: batch, cached tokens, FP16 cache (ms), INT8 cache (ms), PyTorch efficient (ms).
# Rows below 4K tokens are left out: they take 0.07-0.13 ms, so launch overhead and noise dominate.
Q8_MEASURED = pd.DataFrame([
    (1, 4096, 0.2073, 0.0721, 0.2900), (1, 8192, 0.2890, 0.1270, 0.4255),
    (1, 16384, 0.4849, 0.2297, 0.8044), (1, 32768, 0.8637, 0.3997, 1.5622),
    (1, 65536, 1.6195, 0.7556, 3.0730),
    (4, 4096, 0.4732, 0.2312, 0.5714), (4, 8192, 0.8612, 0.4032, 0.9670),
    (4, 16384, 1.6095, 0.7490, 1.8701), (4, 32768, 3.1083, 1.4442, 3.6882),
    (4, 65536, 6.1139, 2.8135, 7.3776),
    (8, 4096, 0.8639, 0.4029, 0.9730), (8, 8192, 1.6259, 0.7442, 1.7755),
    (8, 16384, 3.1131, 1.4423, 3.4929), (8, 32768, 6.1050, 2.8156, 6.9732),
    (8, 65536, 12.0707, 5.5589, 13.9194),
], columns=["Batch", "Tokens", "FP16 cache (ms)", "INT8 cache (ms)", "PyTorch (ms)"])


def cache_bytes(batch, tokens, kv_heads, int8):
    """K and V together, head dim 64. INT8 stores 64 bytes plus one FP32 scale per token and head."""
    per = (64 + 4) if int8 else (64 * 2)
    return 2 * batch * tokens * kv_heads * per


def q8_memory(log2n, batch, kv_heads, layers, vram):
    N, batch, kv_heads, layers = 2 ** int(log2n), int(batch), int(kv_heads), int(layers)
    f16 = cache_bytes(batch, N, kv_heads, False) * layers
    i8 = cache_bytes(batch, N, kv_heads, True) * layers
    lines = [f"A FP16 KV cache needs **{human(f16)}** across {layers} layer(s).",
             f"An INT8 cache needs **{human(i8)}**, which is **{f16 / i8:.2f}x smaller** "
             f"(64 bytes plus a 4-byte scale per token and head, instead of 128 bytes).",
             (f"Both fit in your {vram:g} GiB of GPU memory." if f16 <= vram * 2**30 * 0.9 else
              (f"FP16 does **not** fit in {vram:g} GiB, but INT8 does." if i8 <= vram * 2**30 * 0.9
               else f"Neither fits in {vram:g} GiB."))]
    return verdict(f"{N:,} cached tokens", lines)


def q8_results(batch):
    df = Q8_MEASURED[Q8_MEASURED["Batch"] == int(batch)].copy()
    df["INT8 vs FP16"] = (df["FP16 cache (ms)"] / df["INT8 cache (ms)"]).round(2)
    df["INT8 vs PyTorch"] = (df["PyTorch (ms)"] / df["INT8 cache (ms)"]).round(2)
    fig, ax = plt.subplots(figsize=(8, 4), facecolor="white")
    ax.plot(df["Tokens"], df["FP16 cache (ms)"], marker="o", color=AMBER, lw=2, label="FP16 cache")
    ax.plot(df["Tokens"], df["INT8 cache (ms)"], marker="o", color=TEAL, lw=2, label="INT8 cache")
    ax.plot(df["Tokens"], df["PyTorch (ms)"], marker="o", color=RED, lw=2, label="PyTorch efficient")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("Cached tokens", color=MUTED); ax.set_ylabel("Time per decode step (ms) - lower is better", color=MUTED)
    style_axes(ax); ax.legend(frameon=False, fontsize=10); fig.tight_layout()
    steady = df[df["Tokens"] >= 8192]["INT8 vs FP16"]      # the 4K rows take under 0.5 ms and are noisier
    lo, hi = steady.min(), steady.max()
    text = verdict(f"Batch {int(batch)}, 32 K/V heads", [
        f"From 8K cached tokens up, INT8 decodes **{lo:.1f}x to {hi:.1f}x faster** than the FP16 cache in this implementation.",
        "Reading half the bytes explains most of that. The INT8 kernel also loads 16 bytes at a time and "
        "the FP16 kernel does not, so part of the gain comes from better loads and not from quantisation alone.",
        "Error against the FP16 cache was about 0.85% relative, with cosine similarity of 0.9999 or higher, "
        "on random data."])
    return text, df, fig


def fake_q8(x):
    """INT8 round trip with one scale per token and head, as the kernel does."""
    xf = x.float()
    s = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    return (xf / s).round().clamp(-127, 127) * s


def run_q8_accuracy(N, heads, kind):
    if torch is None:
        return "PyTorch is not available in this Python environment."
    N, heads = int(N), int(heads)
    dev = "cuda" if HAS_CUDA else "cpu"
    try:
        g = torch.Generator().manual_seed(0)
        q = torch.randn(1, heads, 1, 64, generator=g).to(dev).double()
        k = torch.randn(1, heads, N, 64, generator=g)
        v = torch.randn(1, heads, N, 64, generator=g)
        if kind.startswith("Heavy"):
            k, v = k ** 3, v ** 3             # a few large values per row: the hard case for INT8
        k, v = k.to(dev).double(), v.to(dev).double()

        def attend(kk, vv):
            return ((q @ kk.transpose(-1, -2)) / 8.0).softmax(-1) @ vv

        ref = attend(k, v)
        approx = attend(fake_q8(k).double(), fake_q8(v).double())
        rel = ((approx - ref).norm() / ref.norm()).item()
        cos = F.cosine_similarity(approx.flatten(0, 1).flatten(1), ref.flatten(0, 1).flatten(1), dim=-1).min().item()
        f16, i8 = cache_bytes(1, N, heads, False), cache_bytes(1, N, heads, True)
        return verdict(f"{N:,} cached tokens, {heads} K/V heads, {kind.lower()}", [
            f"Relative error of the attention output: **{rel:.2e}**.",
            f"Worst-case cosine similarity across heads: **{cos:.5f}**.",
            f"Cache size: {human(f16)} in FP16, {human(i8)} in INT8 (**{f16 / i8:.2f}x smaller**).",
            "This applies the INT8 representation in PyTorch. The CUDA kernel is checked against a reference "
            "by the project's tests.",
            "Random data says nothing about generated text. Use the real-text check below for that."])
    except Exception as e:
        return f"**Something went wrong:** {e}"
    finally:
        if HAS_CUDA:
            torch.cuda.empty_cache()


def load_q8_quality():
    path = os.path.join(HERE, "results", "q8_quality.csv")
    if not os.path.exists(path):
        return ("No saved result yet. Run `python -m demo.quality_int8` in the project folder, "
                "then press this button again."), None
    df = pd.read_csv(path)
    n = len(df)
    total = int(df["greedy_total"].sum())
    text = verdict("INT8 cache on real text (Qwen2.5-0.5B, WikiText-2)", [
        f"Mean perplexity: FP16 cache **{df['ppl_fp16'].mean():.3f}**, INT8 cache **{df['ppl_int8'].mean():.3f}** "
        f"(change {100 * (df['ppl_int8'].mean() / df['ppl_fp16'].mean() - 1):+.2f}%).",
        f"Top-1 prediction agreement: **{100 * df['top1_agree'].mean():.1f}%**; mean KL divergence {df['mean_kl'].mean():.5f} nats.",
        f"Greedy generation: **{int(df['greedy_same'].sum())} of {total}** tokens matched across {n} windows."])
    return text, df


# 7. Project results ------------------------------------------------------------
RESULTS_ROWS = [
    ("Prefill, head dim 64", "On par with PyTorch's memory-efficient backend.", "Does not beat it."),
    ("Prefill, head dim 128", "6-11% faster than PyTorch's memory-efficient backend at long lengths.",
     "Tensor-core kernel; one GPU."),
    ("Prefill, vs your scalar kernel", "About 3.7x faster in FP16 at 8192 tokens.", "Same project, earlier version."),
    ("Decode, batch 1", "Up to 1.9x faster than PyTorch's memory-efficient backend at long cache lengths.",
     "Fades to parity at batch 16."),
    ("Backward pass", "Works and stays memory-efficient.", "3-8x slower than PyTorch (not fused)."),
    ("Paged cache", "1.63x less memory than a contiguous cache.", "Decode is 29% slower."),
    ("INT8 cache", "1.88x smaller; decodes 2.1-2.2x faster than the FP16 cache from 8K tokens (32 K/V heads).",
     "Part of the gain is wide loads. About 0.85% error on random data; text quality is the real-text check."),
    ("Generation (Qwen2.5-0.5B)", "Identical tokens. GPU time per token down 1.3x, 1.9x, 2.4x at 2K, 8K, 16K tokens.",
     "Wall-clock gain only 1.11x at 16K: Python and CPU launch overhead."),
    ("Tests", "472 passing.", ""),
    ("FlashAttention backend", "Not measured.", "Not available in the Windows PyTorch build used."),
]


def generation_figure():
    ctx = ["2K", "8K", "16K"]
    gpu, wall = [1.30, 1.90, 2.44], [0.97, 0.99, 1.11]
    xs = range(len(ctx))
    fig, ax = plt.subplots(figsize=(8, 3.8), facecolor="white")
    b1 = ax.bar([x - 0.19 for x in xs], gpu, 0.38, color=TEAL, label="GPU time per token")
    b2 = ax.bar([x + 0.19 for x in xs], wall, 0.38, color=AMBER, label="Wall-clock time per token")
    ax.bar_label(b1, fmt="%.2fx", fontsize=10, color=INK, padding=3)
    ax.bar_label(b2, fmt="%.2fx", fontsize=10, color=INK, padding=3)
    ax.axhline(1.0, color=MUTED, lw=1, ls="--")
    ax.set_xticks(list(xs)); ax.set_xticklabels([f"{c} prompt" for c in ctx])
    ax.set_title("Speed-up over PyTorch attention in Qwen2.5-0.5B generation (higher is better)",
                 fontsize=11, color=INK, loc="left", pad=10)
    style_axes(ax); ax.legend(frameon=False, fontsize=10); fig.tight_layout()
    return fig


# Layout ------------------------------------------------------------------------
N_CHOICES = [1024, 2048, 4096, 8192, 16384, 32768]
PREC = list(DTYPES)
blocks_kw, launch_kw = {"title": "Memory-Efficient Attention Kernel"}, {}
bp = inspect.signature(gr.Blocks.__init__).parameters
for key, val in (("theme", THEME), ("css", CSS), ("js", FORCE_LIGHT_JS)):
    (blocks_kw if key in bp else launch_kw)[key] = val

with gr.Blocks(**blocks_kw) as demo:
    gr.HTML(f"<div class='hero'><h1>Memory-Efficient Attention Kernel</h1>"
            f"<p>A CUDA attention kernel for long texts. It gives the same answers as standard attention "
            f"but never stores the huge score matrix, so much longer inputs fit in GPU memory.</p>"
            f"<span class='pill'>GPU: {GPU_NAME}</span></div>")

    with gr.Tab("Speed test"):
        gr.Markdown("Compare this kernel with PyTorch on random data. The very first run compiles the kernel, which can take a minute or two.", elem_classes="intro")
        with gr.Group(elem_classes="card"):
            with gr.Row():
                n1 = gr.Dropdown(N_CHOICES, value=8192, label="Text length (tokens)", info="Longer = harder")
                p1x = gr.Dropdown(PREC, value=PREC[0], label="Number format", info="FP16 uses half the memory")
                c1 = gr.Checkbox(False, label="Causal (like text generation)")
            with gr.Accordion("More settings", open=False):
                with gr.Row():
                    t1 = gr.Dropdown([16, 32, 64], value=16, label="Tile size")
                    b1 = gr.Dropdown([1, 2, 4], value=1, label="Batch")
                    h1 = gr.Dropdown([8, 16, 32], value=8, label="Heads")
            go1 = gr.Button("Run speed test", variant="primary")
        o1 = gr.Markdown(elem_classes="verdict")
        p1 = gr.Plot(label="Charts")
        d1 = gr.Dataframe(label="Numbers")
        go1.click(run_bench, [n1, c1, p1x, t1, b1, h1], [o1, d1, p1])

    with gr.Tab("Memory"):
        gr.Markdown("Standard attention builds a table with one score for every pair of tokens. See how large that table gets. No GPU needed for this page.", elem_classes="intro")
        with gr.Group(elem_classes="card"):
            with gr.Row():
                s2 = gr.Slider(10, 17, value=13, step=1, label="Text length", info="13 = 8K tokens, 17 = 128K tokens (shown as 2^n)")
                by2 = gr.Dropdown([2, 4], value=4, label="Bytes per number", info="2 = FP16, 4 = FP32")
                v2 = gr.Number(round(TOTAL_GIB, 1), label="GPU memory (GiB)")
            with gr.Accordion("More settings", open=False):
                with gr.Row():
                    b2 = gr.Slider(1, 8, value=1, step=1, label="Batch")
                    h2 = gr.Slider(1, 64, value=8, step=1, label="Heads")
        t2 = gr.Markdown(elem_classes="verdict")
        p2 = gr.Plot(label="Memory needed")
        ins2 = [s2, b2, h2, by2, v2]
        for c in ins2:
            c.change(memory_calc, ins2, [t2, p2])
        demo.load(memory_calc, ins2, [t2, p2])

    with gr.Tab("Decoding"):
        gr.Markdown("While a model writes text, each new word looks back at everything before it (the KV cache). This splits that lookback across the GPU so it runs faster.", elem_classes="intro")
        with gr.Group(elem_classes="card"):
            with gr.Row():
                n3 = gr.Dropdown(N_CHOICES, value=8192, label="Cache length (tokens)")
                p3x = gr.Dropdown(PREC, value=PREC[1], label="Number format")
                h3 = gr.Dropdown([8, 16, 32], value=32, label="Heads")
            with gr.Accordion("More settings", open=False):
                with gr.Row():
                    b3 = gr.Dropdown([1, 2, 4], value=1, label="Batch")
                    c3 = gr.Dropdown([128, 256, 512, 1024, 2048, 4096], value=512, label="Chunk size", info="Smaller = more splits")
            go3 = gr.Button("Run decoding test", variant="primary")
        o3 = gr.Markdown(elem_classes="verdict")
        p3 = gr.Plot(label="Charts")
        d3 = gr.Dataframe(label="Numbers")
        go3.click(run_decode, [n3, p3x, b3, h3, c3], [o3, d3, p3])

    with gr.Tab("Text generation"):
        gr.Markdown("Let GPT-2 continue a sentence twice: once with standard attention and once with this kernel. The text should match. The first run downloads GPT-2 (about 500 MB).", elem_classes="intro")
        with gr.Group(elem_classes="card"):
            pr = gr.Textbox("Parallel computing on GPUs is", label="Start of the sentence")
            nn = gr.Slider(5, 60, value=30, step=5, label="How many new tokens to write")
            go4 = gr.Button("Generate", variant="primary")
        st = gr.Markdown(elem_classes="verdict")
        with gr.Row():
            ta = gr.Textbox(label="Standard attention", lines=6)
            tb = gr.Textbox(label="This kernel", lines=6)
        go4.click(run_gpt2, [pr, nn], [st, ta, tb])

    with gr.Tab("INT8 cache"):
        gr.Markdown("Storing the KV cache as 8-bit integers (with one scale per token and head) makes it almost half the size "
                    "and speeds up decoding, because decoding is limited by how fast the cache can be read. "
                    "The speed numbers below were measured on this project's GPU; the other two panels run live.", elem_classes="intro")
        with gr.Group(elem_classes="card"):
            gr.Markdown("**Measured decode speed** (32 query heads, 32 K/V heads, FP16)")
            bq = gr.Dropdown([1, 4, 8], value=1, label="Batch")
        oq = gr.Markdown(elem_classes="verdict")
        pq = gr.Plot(label="Time per decode step")
        dq = gr.Dataframe(label="Numbers")
        bq.change(q8_results, bq, [oq, dq, pq])
        demo.load(q8_results, bq, [oq, dq, pq])
        with gr.Group(elem_classes="card"):
            gr.Markdown("**Cache size calculator**")
            with gr.Row():
                sq = gr.Slider(10, 17, value=16, step=1, label="Cached tokens (2^n)", info="16 = 64K tokens")
                bq2 = gr.Slider(1, 16, value=1, step=1, label="Batch")
                hq = gr.Slider(1, 64, value=8, step=1, label="K/V heads")
            with gr.Row():
                lq = gr.Slider(1, 48, value=24, step=1, label="Layers")
                vq = gr.Number(round(TOTAL_GIB, 1), label="GPU memory (GiB)")
        tq = gr.Markdown(elem_classes="verdict")
        insq = [sq, bq2, hq, lq, vq]
        for c in insq:
            c.change(q8_memory, insq, tq)
        demo.load(q8_memory, insq, tq)
        with gr.Group(elem_classes="card"):
            gr.Markdown("**Accuracy check on random data** (runs live in PyTorch)")
            with gr.Row():
                nq = gr.Dropdown([1024, 4096, 16384], value=4096, label="Cached tokens")
                hq3 = gr.Dropdown([8, 32], value=8, label="K/V heads")
                kq = gr.Dropdown(["Gaussian values", "Heavy-tailed values (a few large outliers)"],
                                 value="Gaussian values", label="Kind of data")
            goq = gr.Button("Check accuracy", variant="primary")
        aq = gr.Markdown(elem_classes="verdict")
        goq.click(run_q8_accuracy, [nq, hq3, kq], aq)
        with gr.Group(elem_classes="card"):
            gr.Markdown("**Quality on real text.** Shows the saved result of `python -m demo.quality_int8`.")
            goq2 = gr.Button("Load saved result")
        rq = gr.Markdown(elem_classes="verdict")
        rqd = gr.Dataframe(label="Per window")
        goq2.click(load_q8_quality, None, [rq, rqd])

    with gr.Tab("Project summary"):
        gr.Markdown("What was measured on this GPU, with the limits stated next to each result.", elem_classes="intro")
        gr.Dataframe(pd.DataFrame(RESULTS_ROWS, columns=["Item", "Result", "Limit"]), wrap=True)
        gr.Plot(generation_figure(), label="Generation")

    with gr.Tab("Results"):
        gr.Markdown("Graphs and tables saved from earlier benchmark runs.", elem_classes="intro")
        imgs = find_images()
        if imgs:
            gr.Gallery(imgs, label="Graphs", columns=2, object_fit="contain", height=620)
        else:
            gr.Markdown("No graphs found yet. Put PNG files in a `graphs/` or `results/` folder next to `webui.py`.")
        csvs = find_tables()
        if csvs:
            pick = gr.Dropdown(csvs, label="Open a results table", value=None)
            tbl = gr.Dataframe()
            pick.change(show_csv, pick, tbl)

if __name__ == "__main__":
    import webbrowser
    webbrowser.open("http://127.0.0.1:7860/?__theme=light")      # always opens in the light theme
    demo.launch(**launch_kw)
