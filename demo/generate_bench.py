# End-to-end text generation with a real long-context model: standard PyTorch attention vs this library's decode kernel.
# Qwen2.5-0.5B: head size 64, 14 query heads sharing 2 K/V heads (grouped-query attention), 32K context.
# Run: python -m demo.generate_bench [--prompt-len 8192] [--new 64] [--dtype bfloat16] [--chunk 512]
# The first run downloads the model (about 1 GB). Prefill uses PyTorch attention in both runs, so the difference
# comes from the decoding steps only (one new token per step, attending to the whole KV cache).
import argparse, statistics, time
import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AutoModelForCausalLM
from bindings.loader import load_decode

p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--prompt-len", type=int, nargs="+", default=[2048, 8192, 16384])
p.add_argument("--new", type=int, default=64)
p.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16"])
p.add_argument("--chunk", type=int, default=512)
p.add_argument("--repeats", type=int, default=3, help="timed repeats per setting (medians are reported)")
a = p.parse_args()
DT = getattr(torch, a.dtype)
dec = load_decode()
calls = {"decode": 0}
_len_cache = {}

def decode_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    B, H, q_len, D = query.shape
    assert D == 64, "this kernel needs head size 64"
    if q_len == 1:                                        # one new token: split-KV decode, K/V heads shared natively
        calls["decode"] += 1
        n = key.size(2)
        if _len_cache.get("key") != (B, n, query.device):          # all layers of one step share the same lengths
            _len_cache["key"] = (B, n, query.device)
            _len_cache["val"] = torch.full((B,), n, dtype=torch.int32, device=query.device)
        out = dec.decode(query, key, value, _len_cache["val"], a.chunk, False)   # check=False: no host sync, no copy
    else:                                                 # prefill: ordinary PyTorch attention
        out = F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=key.size(1) != H)
    return out.transpose(1, 2).contiguous(), None

AttentionInterface.register("lib_decode", decode_attention)

def load(impl):
    return AutoModelForCausalLM.from_pretrained(a.model, attn_implementation=impl).to(DT).cuda().eval()

@torch.no_grad()
def generate(model, ids, n_new):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = model(ids, use_cache=True)
    torch.cuda.synchronize(); t_prefill = time.perf_counter() - t0
    past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    toks = [nxt]
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n_new - 1):
        out = model(nxt, past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
        toks.append(nxt)
    e.record(); torch.cuda.synchronize()
    dec_s = s.elapsed_time(e) / 1000
    return torch.cat(toks, 1)[0].tolist(), t_prefill, dec_s, torch.cuda.max_memory_allocated() / 2**20

@torch.no_grad()
def gpu_ms_per_token(model, ids, steps=8):
    """GPU busy time per decoded token (sum of kernel times), unaffected by Python / CPU launch overhead."""
    from torch.profiler import profile, ProfilerActivity
    out = model(ids, use_cache=True)
    past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            out = model(nxt, past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
    tot = 0.0
    for e in prof.key_averages():
        tot += getattr(e, "self_device_time_total", getattr(e, "self_cuda_time_total", 0.0))
    return tot / 1000.0 / steps

print("loading models ...")
ref, mine = load("sdpa"), load("lib_decode")
print(f"GPU {torch.cuda.get_device_name(0)} | {a.model} | {a.dtype} | {a.new} new tokens | chunk {a.chunk} | {a.repeats} repeats")
print("Tip: close other programs and use the Windows 'High performance' power plan; the step time is partly CPU-bound.")
warm = torch.randint(1000, 20000, (1, 512)).cuda()
for m in (ref, mine):
    for _ in range(2): generate(m, warm, 8)               # warm-up: kernels, allocator, CPU clocks
print(f"{'prompt':>7} | {'attention':<14} | {'prefill s':>9} | {'ms/token (median, min)':>24} | {'GPU ms/token':>12} | {'peak MiB':>8} | same tokens")
for P in a.prompt_len:
    torch.manual_seed(0)
    ids = torch.randint(1000, 20000, (1, P)).cuda()
    runs = {"PyTorch sdpa": [], "this library": []}
    models = {"PyTorch sdpa": ref, "this library": mine}
    for _ in range(a.repeats):                             # interleaved, so slow drifts hit both equally
        for name in runs:
            runs[name].append(generate(models[name], ids, a.new))
    gpu = {name: gpu_ms_per_token(models[name], ids) for name in runs}
    t_ref = runs["PyTorch sdpa"][0][0]
    summary = {}
    for name, rs in runs.items():
        per_tok = [r[2] / (a.new - 1) * 1000 for r in rs]
        same = sum(x == y for x, y in zip(rs[0][0], t_ref))
        summary[name] = (statistics.median(per_tok), min(per_tok))
        print(f"{P:7d} | {name:<14} | {statistics.median([r[1] for r in rs]):9.2f} | {summary[name][0]:10.2f}, {summary[name][1]:10.2f} | "
              f"{gpu[name]:12.2f} | {rs[0][3]:8.0f} | {same}/{len(rs[0][0])}")
    print(f"        speed-up of this library: {summary['PyTorch sdpa'][0] / summary['this library'][0]:.2f}x (median wall-clock), "
          f"{gpu['PyTorch sdpa'] / gpu['this library']:.2f}x (GPU busy time)\n")
print("decode-kernel calls:", calls["decode"], "(= layers x steps, if the kernel was used)")
