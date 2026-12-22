# Memory-Efficient Attention Kernel for Long-Context LLMs

**Course:** Parallel and GPU Computing (26ECAC304) | **Division:** B | **Semester:** 5
**Institution:** School of Computer Science and Artificial Intelligence Engineering, KLE Technological University, Hubballi
**Guide:** Ms. Shrushti Gani | **Academic Year:** 2026–27

| Sl. No | USN | Roll No | Name |
|:--:|:--:|:--:|:--|
| 1 | 01FE24BCI094 | 222 | Divya Kumari |
| 2 | 01FE24BCI098 | 226 | Chaitanya Muchandi |
| 3 | 01FE24BCI093 | 221 | Vineet Kulkarni |
| 4 | 01FE24BCI103 | 230 | Sridevi |

---

## Table of Contents

1. [Overview](#1-overview) (includes the [demo video](#demo-video))
2. [Problem Statement and Objectives](#2-problem-statement-and-objectives)
3. [Background](#3-background)
4. [Proposed Approach](#4-proposed-approach)
5. [System Architecture and Workflow](#5-system-architecture-and-workflow)
6. [Algorithms](#6-algorithms)
7. [Repository Structure](#7-repository-structure)
8. [Technologies Used](#8-technologies-used)
9. [Setup and Usage](#9-setup-and-usage)
10. [Experimental Setup and Metrics](#10-experimental-setup-and-metrics)
11. [Results](#11-results)
12. [Comparison and Analysis](#12-comparison-and-analysis)
13. [Limitations](#13-limitations)
14. [Conclusion](#14-conclusion)
15. [References](#15-references)

---

## 1. Overview

Large language models (LLMs) now read very long texts such as whole books or long chats. The text is split into small pieces called **tokens**. The main step is **attention**: every token looks at every other token to decide which ones matter.

Standard attention writes one score for every pair of tokens into a large table (the **N × N score matrix**) in GPU memory. If the text becomes twice as long, this table becomes four times bigger.

This project implements a set of **CUDA attention kernels** that give the **same (exact) answer** as standard attention but **never build the large table**. The kernels work on small blocks (tiles) held in fast on-chip memory. The project also covers:

- decoding one token at a time (split-KV decoding),
- grouped-query attention (GQA),
- FP16 / BF16 storage and tensor cores,
- compact INT8 and paged KV caches,
- a backward pass (for training),
- an end-to-end test inside real models (GPT-2 and Qwen2.5-0.5B).

Everything is tested and measured on an **NVIDIA RTX 5060 Ti** (16 GB, Blackwell, CUDA 13.0, PyTorch 2.14.1).

### Key results at a glance

| Area | Result |
|:--|:--|
| Exactness | Errors about 1e-7 (FP32); all 472 tests pass; same top tokens as stock GPT-2 |
| Score-matrix memory | **0 MiB** (naive kernel needs 2,048 MiB at 8K tokens); runs up to 32K tokens |
| Speed vs naive GPU kernel | **15× to 24× faster** (FP32, 1K to 8K tokens) |
| Prefill vs PyTorch efficient | On par: 5.94 ms vs 6.08 ms at 8K tokens (FP16) |
| Prefill vs earlier scalar kernel | **3.7× faster** with tensor cores |
| Decoding vs PyTorch efficient | Up to **1.87× faster** (batch 1, 64K cache) |
| KV cache size | **4×** smaller (GQA), **1.88×** (INT8), **1.63×** (paged) |
| Real model (Qwen2.5-0.5B, 16K prompt) | Same tokens, **2.4× lower** GPU time per token |

### Demo video

A 2 minute 17 second walkthrough of the project's web interface (`webui.py`) running on the RTX 5060 Ti. It shows the speed test, memory comparison, decoding test, text generation (same output as standard attention), INT8 cache and results tabs.

[![Demo video preview (click to open the full video)](media/demo_preview.gif)](media/demo.mp4)

*Click the preview to play the full video ([media/demo.mp4](media/demo.mp4), 12 MB). The preview above is a 3× speed-up.*

---

## 2. Problem Statement and Objectives

**Problem statement.** To address the increasing memory consumption and computational overhead of attention mechanisms in long-context Large Language Models (LLMs), particularly the quadratic growth of attention memory and the high storage requirements of Key-Value (KV) caches, which limit efficient processing of extended sequences.

**Objectives**

1. Compute exact attention without storing the full N × N score matrix.
2. Reduce the GPU memory used by attention in prefill (reading the prompt) and decoding (writing one token at a time).
3. Improve the efficiency of prefill and decoding.
4. Reduce KV-cache storage while keeping the output close to standard attention.
5. Compare correctness, speed and memory with a naive GPU kernel and with PyTorch, and test the kernel inside a real model.

**Aim.** To enable large language models to read and write very long texts on a single GPU, with output identical to standard attention.

---

## 3. Background

### 3.1 The attention mechanism

For each token the model makes three lists of numbers: a **query (Q)** (what the token is looking for), a **key (K)** (what it offers for matching) and a **value (V)** (the information it passes on). For N tokens and head size d:

```
Attention(Q, K, V) = softmax( Q · Kᵀ / √d ) · V
```

```
Q (N×d)  ×  Kᵀ (d×N)   →   Scores S (N×N)   →   softmax per row   →   Weights P (N×N)   ×   V (N×d)   →   Output O (N×d)
```

Normal attention stores the two N × N tables (S and P) in GPU memory.

| Tokens (N) | Score matrix for one head, FP16 |
|:--:|:--:|
| 8K | 128 MiB |
| 32K | 2 GiB |
| 128K | 32 GiB |

### 3.2 GPU memory

A GPU has a large but **slow** memory (HBM) and a small but **very fast** on-chip memory (shared memory and registers). A kernel that writes the score matrix to HBM and reads it back is limited by data movement. A kernel that keeps its data on-chip saves both memory and time, so much longer texts fit.

### 3.3 Literature survey

| # | Paper | Authors, Year | Issue | Method | Result |
|:--:|:--|:--|:--|:--|:--|
| 1 | Attention Is All You Need | Vaswani et al., 2017 | Older models read text one word at a time | Scaled dot-product attention; keeps the full N × N table | Basis of modern LLMs; memory grows with N² |
| 2 | Online normalizer calculation for softmax | Milakov and Gimelshein, 2018 | Softmax needs several passes over the data | Running maximum and running sum | Fewer memory reads; idea behind tiled attention |
| 3 | Self-attention Does Not Need O(n²) Memory | Rabe and Staats, 2021 | The N × N table needs too much memory | Keys in chunks with a running softmax | Memory grows much more slowly than N² |
| 4 | FlashAttention | Dao et al., 2022 | Data moves between GPU memory and the chip | Tiling, one fused kernel, online softmax | Faster than standard attention; linear memory |
| 5 | FlashAttention-2 | Dao, 2023 | Much of the GPU is left unused | Better work split between blocks and warps; tensor cores | About 2× faster than FlashAttention |
| 6 | Flash-Decoding | Dao et al., 2023 | With one new token most of the GPU is idle | Split the cache into chunks, merge partial results | Faster decoding for long texts, mainly at small batch |

KV-cache techniques come from GQA (Ainslie et al., 2023), which builds on multi-query attention (Shazeer, 2019), PagedAttention (Kwon et al., 2023) and KIVI (Liu et al., 2024).

---

## 4. Proposed Approach

| Problem | Technique implemented in this project | Measured effect |
|:--|:--|:--|
| N × N score matrix | Tiled attention with online softmax (CUDA kernel) | 0 MiB score table; exact result |
| Slow decoding with a long cache | Split-KV decoding with an exact merge | Up to 1.87× faster than PyTorch efficient (batch 1, 64K) |
| Large KV cache | Grouped-query attention, INT8 cache, paged cache | 4× (8 of 32 K/V heads), 1.88× and 1.63× smaller |
| Slow matrix products | FP16/BF16 storage, tensor cores, `cp.async` loads | Prefill 3.7× faster than the scalar kernel |
| Use in training | Backward pass by recomputation | Works; 3× to 8× slower than PyTorch |

---

## 5. System Architecture and Workflow

![System architecture](graphs/architecture.png)

*Figure 1: System architecture. Q, K and V enter through a PyTorch extension, which runs the prefill kernel for the whole prompt or the decode kernel for one new token with the KV cache.*

```mermaid
flowchart LR
    A[Long prompt<br/>up to 64K tokens] --> B[Tokenization and embedding<br/>Q, K, V per head]
    B --> C{Phase}
    C -->|Prefill: whole prompt once| D[Prefill kernel<br/>tiled Q x K^T on tensor cores<br/>online softmax, no N x N table]
    C -->|Decode: one token per step| E[Decode kernel<br/>cache split across blocks<br/>exact merge kernel]
    D --> F[(KV cache<br/>FP16/BF16, INT8 + scale, paged blocks)]
    F --> E
    E --> G[Next token]
    G -->|append new K, V| F
```

**Prefill path** (reads the whole prompt once and fills the cache)

1. Q, K, V tiles (FP16/BF16) are copied to shared memory.
2. Tensor cores compute the scores Q × Kᵀ.
3. Online softmax keeps a running maximum and sum, with the causal mask.
4. Weights × V is computed and the output is written once.

**Decode path** (one new token, long cache)

1. The new token's query and the KV cache (FP16, INT8 or paged) are loaded.
2. The cache is split into chunks (one GPU block each).
3. Each block scores its chunk and runs a partial softmax.
4. A merge kernel combines the partial results exactly.
5. The output for the new token is produced.

> The N × N score table is never written to GPU memory.

The kernels combine three techniques: **tiling** (blocks small enough for shared memory), **kernel fusion** (scores, mask, softmax and the multiplication with V in one kernel) and **online softmax** (the softmax is computed one tile at a time).

---

## 6. Algorithms

### 6.1 Tiled attention with online softmax

Q is divided into row blocks and K, V into tiles. For every query row start with `m = -inf` (running maximum), `l = 0` (running sum) and `o = 0` (unnormalised output). For each K/V tile:

```
S  = Q · Kᵀ / √d              (tensor cores; apply causal and length mask)
m' = max( m, max(S) )
α  = exp( m − m' )
P  = exp( S − m' )
l  = α · l + sum(P)
o  = α · o + P · V
m  = m'
...
After the last tile:  O = o / l      (written once)
```

When a larger score appears, α rescales everything added earlier, so the result equals the standard softmax. Query blocks run in parallel (one thread block per batch item, head and 128 query rows; one thread per row) while K/V tiles are processed in order. Tiles that lie entirely in the future are skipped under the causal mask.

### 6.2 Split-KV decoding

With one query there is little work to split by query tile, so the KV cache of N tokens is divided into chunks. One block per chunk and head computes a partial result (`m_s`, `l_s`, `o_s`). A merge kernel combines them exactly:

```
M = max_s m_s
l = Σ_s exp( m_s − M ) · l_s
o = Σ_s exp( m_s − M ) · o_s  /  l
```

### 6.3 Grouped-query attention (GQA)

H query heads share Hkv key/value heads in groups of `g = H / Hkv` (32 / 8 = 4).

```
j  = floor( h / g )                  # K/V head used by query head h
O_h = softmax( Q_h · K_jᵀ / √d ) · V_j
Cache size ∝ Hkv                     # 512 → 128 MiB at 32K tokens (FP32, one layer)
```

Keys and values are stored only for the Hkv heads, so no data is copied. With `Hkv = H` the kernel is ordinary attention. An H that is not a multiple of Hkv is rejected.

### 6.4 INT8 KV cache

Each key or value vector `x` (one token, one head, d = 64) is quantised once when it is stored:

```
s = max|x| / 127
q = clamp( round( x / s ), −127, 127 )        x ≈ s · q
Storage per vector: 64 B (INT8) + 4 B (FP32 scale) = 68 B   (instead of 128 B in FP16)
```

During decoding the scales are applied to the scores and weights; arithmetic stays in FP32.

### 6.5 Other optimizations

| Optimization | Purpose |
|:--|:--|
| FP16 / BF16 storage | Half-size data and memory traffic; arithmetic stays FP32 |
| Tensor cores (WMMA) | Faster Q Kᵀ and P V products for head size 64 and 128 |
| Paged KV cache | Do not reserve the longest length for every sequence |
| Backward pass | Allows training with the kernel (by recomputation, no N × N table) |

---

## 7. Repository Structure

```
.
├── kernels/            Standalone CUDA benchmark (naive and tiled kernels): attention.cu
├── bindings/           PyTorch CUDA extensions and Python wrappers
│   ├── attn_kernel.cu, attn_ext.cpp      tiled FP32 kernel
│   ├── tc_kernel.cu, tc2_kernel.cu       tensor-core (WMMA) kernels
│   ├── decode_kernel.cu, decode_ext.cpp  split-KV decoding with GQA
│   ├── decode_q8_kernel.cu               INT8 KV-cache decoding
│   ├── paged_kernel.cu                   paged KV-cache decoding
│   ├── flash.py, kvquant.py, paged.py    Python wrappers
│   └── loader.py                         builds and loads the extensions
├── reference/          Trusted CPU reference code (attention.py, decode.py)
├── tests/              pytest suite and GPU correctness checks
├── benchmarks/         Benchmark scripts (speed, memory, decode, GQA, INT8, paged)
├── demo/               GPT-2 demo, INT8 quality test, generation benchmark
├── scripts/            Windows build / run / plot scripts
├── graphs/             Plots used in this README
├── media/              Demo video and its preview (demo.mp4, demo_preview.gif)
├── results/            Benchmark CSV files and profiler reports
├── documentation/      Project report and presentation
└── webui.py            Gradio web interface
```

---

## 8. Technologies Used

| Technology | Role in this project |
|:--|:--|
| CUDA C++ (nvcc) | Custom kernels: tiled attention, tensor-core prefill, split-KV decoding, INT8 and paged decoding |
| PyTorch | Tensors and GPU memory, building CUDA extensions, baseline attention (`scaled_dot_product_attention`), cuBLAS products in the backward pass |
| Python | Wrappers, tests, benchmarks, result plots and the web interface |
| Nsight Compute, `ptxas` reports | Profiling of the tiled kernel and register / shared-memory use |
| pytest | 472 tests comparing the kernels with an FP64 reference and PyTorch |
| Hugging Face Transformers | End-to-end test: generation with Qwen2.5-0.5B (and GPT-2) using the custom kernels |
| Gradio | Web interface for speed, memory, decoding and generation demos |

---

## 9. Setup and Usage

**Requirements:** Windows, CUDA Toolkit 13.0, MSVC Build Tools, an NVIDIA GPU, PyTorch (CUDA build), `gradio`, `transformers`, `pytest`.
The build target is `sm_120` (RTX 5060 Ti) in `scripts\build.bat`; change it for other GPUs.

Open the **x64 Native Tools Command Prompt** and activate the virtual environment, then:

```bat
:: 1. Build and run the standalone naive vs tiled benchmark
scripts\build.bat
scripts\run.bat

:: 2. Run all tests (GPU tests need CUDA)
python -m pytest tests -q

:: 3. Benchmarks
python -m benchmarks.bench --tile 16                      :: prefill, tile 16 (also 32, 64)
python -m benchmarks.bench --tile 16 --dtype float16      :: FP16 (also bfloat16)
python -m benchmarks.bench_decode                         :: split-KV decoding
python -m benchmarks.bench_gqa                            :: grouped-query attention
python -m benchmarks.bench_q8                             :: INT8 KV cache
python -m benchmarks.bench_paged                          :: paged KV cache

:: 4. Demos
python -m demo.gpt2_demo                                  :: GPT-2 with the custom kernel
python webui.py                                           :: Gradio web interface
```

`scripts\all.bat` runs the main steps in sequence.

### Web interface

`python webui.py` starts a Gradio app (shown in the [demo video](#demo-video)) with these tabs:

| Tab | What it shows |
|:--|:--|
| Speed test | Time and extra GPU memory of this kernel against PyTorch for a chosen length, precision and causal option |
| Memory | Size of the N × N score table against the GPU memory, for any text length |
| Decoding | One decode step with a long KV cache: split kernel against PyTorch |
| Text generation | The same sentence continued with standard attention and with this kernel; the text is identical |
| INT8 cache | Measured decode speed and cache size for FP16 and INT8 caches |
| Project summary, Results | Short description and the headline numbers |

**Using the kernel from Python.** Pass FP32, FP16 or BF16 tensors shaped `[B, H, N, D]` to the `forward` / `decode` functions in `bindings/`. FP32 is the default; FP16/BF16 halve memory traffic while arithmetic stays FP32.

---

## 10. Experimental Setup and Metrics

| Item | Value |
|:--|:--|
| Hardware and software | NVIDIA RTX 5060 Ti (16 GB, Blackwell), CUDA 13.0, PyTorch 2.14.1, Python 3.13 (Windows) |
| Precision | FP32, FP16, BF16; INT8 for the KV cache; arithmetic in FP32 |
| Prefill tests | 1K to 16K tokens, batch 1, 8 heads, head size 64 and 128, full and causal attention |
| Decode tests | Cache of 1K to 64K tokens, batch 1, 4, 8 and 16, 32 heads (FP16) |
| Cache tests | GQA 32 → 8 K/V heads; INT8 at 32 heads; paged cache with 16 sequences of 1,687 to 16,384 tokens |
| End-to-end test | Qwen2.5-0.5B, BF16, prompts of 2K, 8K and 16K tokens, 64 new tokens |
| Baselines | Naive GPU kernel; PyTorch efficient attention; PyTorch math attention |
| Method | Median of repeated runs after warm-up; outputs compared with an FP64 reference |

> PyTorch's FlashAttention backend is not included in the Windows build used, so it is **not** a measured baseline.

| Metric | What is measured | What it indicates |
|:--|:--|:--|
| Execution time (ms) | Median GPU time of one attention call or decode step | Speed of the kernel |
| TFLOPs | Operations per second: 4 · heads · N² · d ÷ time | How well the GPU arithmetic is used |
| Score-matrix memory (MiB) | Size of the N × N table that is stored | Intermediate memory of attention |
| Peak extra GPU memory (MiB) | Highest extra memory during the call | Memory needed beyond the inputs |
| KV-cache memory (MiB) | Storage of keys and values (and INT8 scales) | Cost of keeping the context |
| Numerical accuracy | Largest difference from the reference; perplexity for INT8 | Whether the answer stays exact |
| GPU time per token | GPU time of one generated token in a real model | Effect in text generation |

---

## 11. Results

### 11.1 Correctness

- All **472 tests** pass.
- Tiled kernel: largest absolute error about 1e-7 up to 8K tokens and at most 4.4e-7 at 32K tokens.
- Decode kernel (including GQA): errors below 2.1e-7.
- Inside GPT-2 the largest difference in output logits is 6.48e-05 and the predicted tokens are identical.

### 11.2 Naive kernel against tiled kernel (FP32, head size 64, full attention)

The naive kernel stores the whole score matrix, which grows 4× each time the length doubles. The tiled kernel stores none, and continues to 16K (81.3 ms) and 32K tokens (310.9 ms) where the naive kernel stops at 8K.

| Tokens | Naive (ms) | Tiled (ms) | Speed-up | Score matrix, naive | Score matrix, tiled |
|:--:|:--:|:--:|:--:|:--:|:--:|
| 1K | 6.995 | 0.464 | 15× | 32 MiB | 0 MiB |
| 2K | 36.269 | 1.818 | 20× | 128 MiB | 0 MiB |
| 4K | 137.275 | 5.906 | 23× | 512 MiB | 0 MiB |
| 8K | 528.433 | 21.842 | 24× | 2,048 MiB | 0 MiB |

| Score-matrix memory | Run time |
|:--:|:--:|
| ![Score matrix memory](graphs/memory_full.png) | ![Run time](graphs/time_full.png) |

### 11.3 Tiled kernel against PyTorch (FP32, batch 1 × 8 heads, tile 16)

| Tokens | Tiled kernel (ms) | PyTorch efficient (ms) | PyTorch math (ms) |
|:--:|:--:|:--:|:--:|
| 1K | 0.413 | 0.396 | 0.745 |
| 2K | 1.634 | 1.393 | 2.967 |
| 4K | 5.014 | 5.034 | 11.069 |
| 8K | 19.471 | 19.216 | 43.985 |
| 16K | 74.054 | 76.108 | 1,764.879 |

The tiled kernel matches PyTorch efficient at every length. PyTorch math needs 18,464 MiB at 16K tokens for its score table, which is more than the 16 GB card.

| Run time | Peak extra GPU memory |
|:--:|:--:|
| ![Time vs PyTorch](graphs/pytorch_time_full.png) | ![Memory vs PyTorch](graphs/pytorch_mem_full.png) |

*Blue (this kernel) lies under orange (PyTorch efficient) because the values are almost identical.*

### 11.4 Prefill speed (FP16, tensor cores)

FP16, head size 64, 8 heads, batch 1, full attention.

| Tokens | Proposed kernel (ms) | PyTorch efficient (ms) | Speed ratio | TFLOPs |
|:--:|:--:|:--:|:--:|:--:|
| 2K | 0.474 | 0.482 | 1.02× | 18.1 |
| 4K | 1.585 | 1.615 | 1.02× | 21.7 |
| 8K | 5.936 | 6.077 | 1.02× | 23.2 |
| 16K | 23.387 | 23.555 | 1.01× | 23.5 |

![Prefill time](results/final_prefill.png)

- With head size 128 the kernel is 6% to 11% faster than PyTorch from 4K tokens (52.2 ms against 57.5 ms at 16K).
- The tensor-core kernel is 3.7× faster than the earlier scalar kernel (5.94 ms against 21.84 ms at 8K).
- **Causal masking:** skipping future tiles roughly halves the time (8K: 19.5 ms full, 10.0 ms causal; 16K: 74.1 vs 36.5 ms; 32K: 310.9 vs 153.1 ms).
- **Backward pass:** works without any N × N table, but is 3× to 8× slower than PyTorch's (32.5 ms against 7.1 ms at 4K).

### 11.5 Memory usage

| Memory type | Baseline | This kernel | Reduction | Configuration |
|:--|:--|:--|:--|:--|
| Score matrix | 2,048 MiB (naive kernel) | 0 MiB | Not stored | 8K tokens, 8 heads, FP32 |
| Peak extra GPU memory | 18,464 MiB (PyTorch math) | 32 MiB | Equal to PyTorch efficient (32 MiB) | 16K tokens, FP32, tile 16 |
| KV cache: GQA | 512 MiB (32 K/V heads) | 128 MiB (8 heads) | **4× smaller** | 32K tokens, FP32, one layer |
| KV cache: INT8 | 256 MiB (FP16) | 136 MiB | **1.88× smaller** | 32K tokens, batch 1, 32 heads |
| KV cache: paged | 512 MiB (reserved) | 313 MiB | **1.63× smaller** | 16 sequences, 1,687 to 16,384 tokens |

The three kinds of memory are different quantities and are not added together.

| GQA cache size | FP16 vs INT8 cache |
|:--:|:--:|
| ![GQA cache](graphs/kv_cache_gqa.png) | ![INT8 cache](graphs/kv_cache_int8.png) |

### 11.6 Decoding (KV cache)

**Split-KV decoding (FP32, 32 heads).** At batch 1 splitting is 1.2× to 1.7× faster than one block per head, with errors below 2e-7.

| Cache length | Split-KV (ms) | Unsplit (ms) | PyTorch efficient (ms) | PyTorch math (ms) |
|:--:|:--:|:--:|:--:|:--:|
| 1K | 0.071 | 0.124 | 0.220 | 0.169 |
| 2K | 0.100 | 0.122 | 0.261 | 0.341 |
| 4K | 0.210 | 0.311 | 0.493 | 0.412 |
| 8K | 0.368 | 0.495 | 0.929 | 0.698 |
| 16K | 0.687 | 0.926 | 1.805 | 1.374 |
| 32K | 1.321 | 1.871 | 3.561 | 2.764 |

| Batch 1 | Batch 4 |
|:--:|:--:|
| ![Decode batch 1](graphs/decode_B1.png) | ![Decode batch 4](graphs/decode_B4.png) |

**Speed-up over PyTorch efficient (FP16).** The gain is largest at small batch and shrinks as the batch grows.

![Decode speed-up](results/final_decode.png)

**Decode step: FP16 cache, INT8 cache and PyTorch (32K cached tokens, 32 heads, FP16).**

| Batch | FP16 cache (ms) | INT8 cache (ms) | PyTorch efficient (ms) | Cache memory |
|:--:|:--:|:--:|:--:|:--:|
| 1 | 0.864 | 0.400 | 1.562 | 256 → 136 MiB |
| 4 | 3.108 | 1.444 | 3.688 | 1,024 → 544 MiB |
| 8 | 6.105 | 2.816 | 6.973 | 2,048 → 1,088 MiB |

![INT8 decode](graphs/int8_decode.png)

**Grouped-query attention (batch 1, 32 query heads, FP32).**

| K/V heads | Query heads per K/V head | KV cache at 32K (MiB) | Reduction |
|:--:|:--:|:--:|:--:|
| 32 (standard) | 1 | 512 | 1× |
| 8 | 4 | 128 | 4× |
| 4 | 8 | 64 | 8× |
| 1 | 32 | 16 | 32× |

| Cache length | 32 K/V heads (ms) | 8 K/V heads (ms) | 4 K/V heads (ms) | 1 K/V head (ms) |
|:--:|:--:|:--:|:--:|:--:|
| 1K | 0.077 | 0.068 | 0.070 | 0.068 |
| 2K | 0.093 | 0.092 | 0.099 | 0.096 |
| 4K | 0.273 | 0.153 | 0.149 | 0.145 |
| 8K | 0.381 | 0.243 | 0.246 | 0.245 |
| 16K | 0.699 | 0.440 | 0.426 | 0.423 |
| 32K | 1.345 | 0.816 | 0.812 | 0.837 |

From 4K tokens upward, 8 instead of 32 K/V heads makes the step **1.6× to 1.8× faster**. Going below 8 heads shrinks the cache further but does not make the step faster.

**Summary of cache techniques**

| Technique | Cache size | Decode speed | Quality |
|:--|:--|:--|:--|
| GQA (8 of 32 heads) | 4× smaller | 1.6× to 1.8× faster from 4K tokens | Same kernel; exact |
| INT8 cache | 1.88× smaller (128 → 68 B per token and head) | About 2.2× faster than FP16 cache; 3.9× faster than PyTorch (batch 1) | About 0.9% output error; perplexity +0.09% (20.460 → 20.477) |
| Paged cache | 1.63× smaller | Decode step 29% slower | Exact |

### 11.7 Real model test (Qwen2.5-0.5B, BF16, 16K-token prompt)

| Metric | PyTorch | This kernel |
|:--|:--:|:--:|
| Generated tokens | reference | **identical** |
| GPU time per token | 21.5 ms | **8.8 ms (2.4× lower)** |
| Wall-clock time | reference | 1.11× faster (limited by CPU overhead) |

### 11.8 Tile size and profiling

The tile-size benchmark was run three times (full attention, batch 1 × 8 heads, mean time in ms).

| Tokens | Tile 16 | Tile 32 | Tile 64 |
|:--:|:--:|:--:|:--:|
| 4K | 5.02 | 5.95 | 5.97 |
| 8K | 19.68 | 22.08 | 21.81 |
| 16K | 73.96 | 81.33 | 80.42 |

![Tile size](graphs/tile_full.png)

Tile 16 takes 8% to 16% less time than tiles 32 and 64. Nsight Compute (N = 8192):

| Metric | Tile 16 | Tile 32 |
|:--|:--:|:--:|
| Kernel duration | 22.2 ms | 25.2 ms |
| Registers per thread | 166 | 166 |
| Occupancy (achieved) | 24.7% | 24.4% |
| Instructions per cycle | 1.93 | 1.65 |
| L1 cache hit rate | 76% | 16% |
| Stack frame per thread | 64 bytes | 128 bytes |
| Shared memory per block | 8 KB | 16 KB |
| DRAM throughput | 0.7% | 0.8% |
| Register spills | 0 | 0 |

The kernel is **instruction-bound** (DRAM use below 1%). Tile 32 uses more local and shared memory, which lowers the L1 hit rate.

---

## 12. Comparison and Analysis

**Prefill, 8K tokens, FP16, head size 64, 8 heads, batch 1**

| Method | Time (ms) | N × N score table | Observation |
|:--|:--:|:--:|:--|
| This kernel (tensor cores) | **5.94** | Not stored | 23.2 TFLOPs; on par with PyTorch |
| PyTorch efficient attention | 6.08 | Not stored | Mature library kernel |
| Earlier scalar kernel (this project) | 21.84 | Not stored | 3.7× slower than the tensor-core kernel |

**Decode step, 32K cached tokens, FP16, 32 heads, batch 1**

| Method | Time (ms) | KV-cache memory | Observation |
|:--|:--:|:--:|:--|
| This kernel, INT8 cache | **0.400** | 136 MiB | 3.9× faster than PyTorch; 2.2× faster than FP16 cache |
| This kernel, FP16 cache | 0.864 | 256 MiB | 1.8× faster than PyTorch |
| PyTorch efficient attention | 1.562 | 256 MiB | Baseline |

**Comparison with the baseline papers**

| Research paper | Published results | Results achieved by this work |
|:--|:--|:--|
| Attention Is All You Need (2017) | Introduced Transformer self-attention with O(N²) attention computation | Tiled attention with online softmax for memory-efficient prefill |
| FlashAttention (2022) | 3× speedup on GPT-2 at 1K sequence length and linear memory scaling | 5.936 ms prefill latency at 8K sequence length |
| GQA (2023) | 1.51 s MHA vs 0.28 s GQA-8 inference; quality scores 47.2 and 47.1 | 75% KV-cache memory reduction (512 → 128 MiB) |
| FlashAttention-2 (2023) | About 2× speedup over FlashAttention; up to 225 TFLOPs/s per A100 in GPT-style training | 23.2 TFLOPs/s at 8K in this attention benchmark |
| KIVI (2024) | 2.35×–3.47× throughput improvement and 2.6× lower peak memory | About 2.2× lower decode latency with the INT8 cache than with the FP16 cache (0.864 → 0.400 ms at 32K) |

**Analysis.** None of the kernels stores the N × N score table, so the differences come from the arithmetic path and the cache format. Tensor cores bring prefill level with PyTorch. Decoding gains because it is limited by reading the cache: a smaller cache (INT8, GQA) and parallel chunks (split-KV) both help, and the gain shrinks as the batch grows. The published numbers come from different hardware (for example A100) and different models, so the comparison with the papers is indicative, not like-for-like.

---

## 13. Limitations

- The backward pass is correct but 3× to 8× slower than PyTorch's.
- The paged cache saves memory but its decode step is 29% slower.
- The decode gain over PyTorch shrinks as the batch size grows (up to 1.87× at batch 1, 64K).
- Tested on a single GPU (RTX 5060 Ti) on Windows; the build target `sm_120` must be changed for other GPUs.
- PyTorch's FlashAttention backend is not available in the Windows build used, so it is not a baseline.
- Timings are for the attention operation, not full-model tokens per second (except the Qwen2.5-0.5B test).

---

## 14. Conclusion

- **Implemented:** tiled exact attention with online softmax, split-KV decoding, GQA, FP16/BF16, tensor cores, INT8 and paged caches, and a backward pass; 472 tests pass.
- **Memory:** no score table (2,048 MiB for the naive kernel at 8K tokens); the cache is 4× smaller with GQA, 1.88× with INT8 and 1.63× when paged.
- **Prefill:** 5.94 ms at 8K tokens, on par with PyTorch efficient attention (6.08 ms) and 3.7× faster than the earlier scalar kernel.
- **Decoding:** up to 1.87× faster than PyTorch efficient at batch 1 (64K); the INT8 cache is about 2.2× faster than FP16; GPU time per token is 2.4× lower at 16K tokens in a real model.

---

## 15. References

1. T. Dao, D. Y. Fu, S. Ermon, A. Rudra and C. Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness," NeurIPS, 2022. arXiv:2205.14135.
2. T. Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning," 2023. arXiv:2307.08691.
3. T. Dao et al., "Flash-Decoding for long-context inference," 2023.
4. A. Vaswani et al., "Attention Is All You Need," NeurIPS, 2017. arXiv:1706.03762.
5. J. Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints," EMNLP, 2023. arXiv:2305.13245.
6. N. Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need," 2019. arXiv:1911.02150.
7. W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention," SOSP, 2023. arXiv:2309.06180.
8. M. Rabe and C. Staats, "Self-attention Does Not Need O(n²) Memory," 2021. arXiv:2112.05682.
9. M. Milakov and N. Gimelshein, "Online normalizer calculation for softmax," 2018. arXiv:1805.02867.
10. P. Micikevicius et al., "Mixed Precision Training," ICLR, 2018. arXiv:1710.03740.
11. PyTorch documentation: `scaled_dot_product_attention` and its backends.
12. NVIDIA Nsight Compute documentation.
13. Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," ICML, 2024. arXiv:2402.02750.

---

## Documents

- Project report: [documentation/PGC-course-project-report.docx](documentation/PGC-course-project-report.docx)
- Presentation: [documentation/Memory_Efficient_Attention_Kernel_Presentation.pptx](documentation/Memory_Efficient_Attention_Kernel_Presentation.pptx)
