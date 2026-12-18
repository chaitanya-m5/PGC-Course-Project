"""INT8 KV-cache quality on real text (Qwen2.5-0.5B).

Measures how much storing the KV cache as INT8 changes the model's output on real text.
The quantisation matches decode_q8_kernel.cu: symmetric INT8, one FP32 scale per cached token
and K/V head (scale = max|x| / 127), applied to the cached K (after RoPE) and V.
The cache is quantised in PyTorch ("fake quantisation": quantise, then dequantise), so this
measures the effect of the INT8 representation. The kernel's arithmetic against a reference is
covered by tests/test_decode_q8.py.

Like the kernel, prefill uses the exact FP16 K/V; only the stored cache that decode reads is INT8.

For each window of real text:
  1. prefill the first --prompt tokens,
  2. teacher-force the next --steps tokens one at a time with an FP16 cache and an INT8 cache
     side by side, and compare their predictions,
  3. greedy-generate --gen tokens from the same prompt with each cache and compare the text.

Run:  python -m demo.quality_int8
      python -m demo.quality_int8 --prompt 8192 --windows 6
      python -m demo.quality_int8 --text mytext.txt
"""
import argparse
import csv
import math
import os

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


def fake_q8(x):
    """INT8 round trip, per token and K/V head over the last (head_dim) axis."""
    xf = x.float()
    scale = (xf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    q = (xf / scale).round().clamp(-127, 127)
    return (q * scale).to(x.dtype)


class Int8Cache(DynamicCache):
    """Stores K/V quantised. The first prefill still attends to the exact K/V."""

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        prefill = self.get_seq_length(layer_idx) == 0 and key_states.shape[-2] > 1
        out = super().update(fake_q8(key_states), fake_q8(value_states), layer_idx, *args, **kwargs)
        if prefill:
            return key_states, value_states
        return out


@torch.no_grad()
def last_logits(model, ids, cache):
    """Logits for the last position only (avoids a huge [T, vocab] tensor on prefill)."""
    h = model.model(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    return model.lm_head(h)[0].float()


def load_tokens(tok, path, need):
    if path:
        text = open(path, encoding="utf-8").read()
    else:
        try:
            from datasets import load_dataset
        except ImportError:
            raise SystemExit("Install the dataset library (pip install datasets) or pass --text file.txt")
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    if ids.numel() < need:
        raise SystemExit(f"Text has {ids.numel()} tokens but {need} are needed. "
                         f"Lower --prompt/--steps/--windows or give a longer --text file.")
    return ids


@torch.no_grad()
def teacher_forced(model, window, P, T):
    cf, cq = DynamicCache(), Int8Cache()
    lf = last_logits(model, window[:P][None], cf)
    lq = last_logits(model, window[:P][None], cq)
    nll_f = nll_q = kl = 0.0
    agree = 0
    maxdiff = 0.0
    for t in range(T):
        target = int(window[P + t])
        pf, pq = F.log_softmax(lf, -1), F.log_softmax(lq, -1)
        nll_f -= pf[target].item()
        nll_q -= pq[target].item()
        kl += (pf.exp() * (pf - pq)).sum().item()
        agree += int(lf.argmax() == lq.argmax())
        maxdiff = max(maxdiff, (lf - lq).abs().max().item())
        if t + 1 < T:
            nxt = window[P + t].view(1, 1)
            lf = last_logits(model, nxt, cf)
            lq = last_logits(model, nxt, cq)
    return nll_f / T, nll_q / T, kl / T, agree / T, maxdiff


@torch.no_grad()
def greedy(model, window, P, G, cache):
    lg = last_logits(model, window[:P][None], cache)
    out = []
    for _ in range(G):
        nxt = lg.argmax().view(1, 1)
        out.append(int(nxt))
        lg = last_logits(model, nxt, cache)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--prompt", type=int, default=4096, help="cached tokens before scoring starts")
    ap.add_argument("--steps", type=int, default=256, help="teacher-forced decode steps per window")
    ap.add_argument("--gen", type=int, default=64, help="greedy tokens compared per window")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--text", default=None, help="plain-text file; default is WikiText-2 test")
    args = ap.parse_args()

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(dev).eval()
    P, T = args.prompt, args.steps
    stride = P + T
    ids = load_tokens(tok, args.text, stride * args.windows).to(dev)
    print(f"{torch.cuda.get_device_name()} | {args.model} | cache {P} tokens, "
          f"{T} scored steps, {args.windows} windows of real text")
    print("window |  ppl FP16 |  ppl INT8 | mean KL (nats) | top-1 agree | max |logit diff| | greedy: same tokens, first diff")

    rows = []
    for w in range(args.windows):
        win = ids[w * stride:(w + 1) * stride]
        nf, nq, kl, ag, md = teacher_forced(model, win, P, T)
        gf = greedy(model, win, P, args.gen, DynamicCache())
        gq = greedy(model, win, P, args.gen, Int8Cache())
        same = sum(a == b for a, b in zip(gf, gq))
        first = next((i for i, (a, b) in enumerate(zip(gf, gq)) if a != b), None)
        rows.append((w, math.exp(nf), math.exp(nq), kl, ag, md, same, first))
        print(f"{w:6d} | {math.exp(nf):9.3f} | {math.exp(nq):9.3f} | {kl:14.5f} | {ag * 100:10.1f}% | "
              f"{md:15.3f} | {same}/{args.gen}, {'none' if first is None else 'token ' + str(first)}")

    n = len(rows)
    pf = sum(r[1] for r in rows) / n
    pq = sum(r[2] for r in rows) / n
    print("-" * 110)
    print(f"mean perplexity   FP16 cache {pf:.3f} | INT8 cache {pq:.3f} | change {100 * (pq / pf - 1):+.2f}%")
    print(f"mean KL(FP16||INT8) {sum(r[3] for r in rows) / n:.5f} nats | "
          f"top-1 agreement {100 * sum(r[4] for r in rows) / n:.1f}% | "
          f"worst logit diff {max(r[5] for r in rows):.3f}")
    print(f"greedy text identical in {sum(r[6] == args.gen for r in rows)}/{n} windows; "
          f"tokens matching {sum(r[6] for r in rows)}/{n * args.gen}")

    os.makedirs("results", exist_ok=True)
    with open("results/q8_quality.csv", "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["window", "ppl_fp16", "ppl_int8", "mean_kl", "top1_agree", "max_logit_diff",
                     "greedy_same", "greedy_total", "first_diff"])
        for r in rows:
            cw.writerow([r[0], r[1], r[2], r[3], r[4], r[5], r[6], args.gen, r[7]])
    print("Saved results/q8_quality.csv")


if __name__ == "__main__":
    main()
