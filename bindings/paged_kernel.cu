// Paged KV-cache decoding (the PagedAttention idea): the cache is a pool of fixed-size blocks instead of
// one contiguous [N][64] array per sequence. A block table maps (sequence, logical block) -> pool block.
//   k_pool, v_pool : [num_blocks][Hkv][block_size][64]   (type T)
//   block_table    : [B][max_blocks] int32               lengths: [B] valid tokens per sequence
// Everything else (split over the cache, online softmax, GQA head mapping, FP32 arithmetic, merge) is the
// same as decode_kernel.cu; only the address of key j changes. Entries of the table beyond a sequence's
// length are never read.
#include <cuda_runtime.h>
#include <cmath>
#include "mixed.cuh"

constexpr int D = 64, TH = 128, TILE = 256;

__device__ float block_max(float v, float* red) {
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
  __syncthreads();
  return r;
}
__device__ float block_sum(float v, float* red) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float r = red[0] + red[1] + red[2] + red[3];
  __syncthreads();
  return r;
}

template <typename T>
__global__ void paged_partial(const T* Q, const T* Kp, const T* Vp, const int* table, const int* lengths,
                              float* pm, float* pl, float* po, int H, int Hkv, int bs, int maxb, int chunk, int S) {
  __shared__ float qs[D], sc[TILE], red[4], comb[D];
  const int tid = threadIdx.x, split = blockIdx.x, bh = blockIdx.y;
  const int b = bh / H, h = bh % H;
  const int L = lengths[b];
  const int start = split * chunk, end = min(L, start + chunk);
  const int kvh = h / (H / Hkv);
  const int* tab = table + (size_t)b * maxb;
  if (tid < D) qs[tid] = to_f(Q[(size_t)bh * D + tid]);
  __syncthreads();

  const int c = tid & 63, part = tid >> 6;
  const float scale = 0.125f;
  float m = -INFINITY, l = 0.f, acc = 0.f;
  auto addr = [&](int pos) -> size_t {                       // element offset of key `pos`, dim 0
    return (((size_t)tab[pos / bs] * Hkv + kvh) * bs + (pos % bs)) * D;
  };

  for (int t0 = start; t0 < end; t0 += TILE) {
    const int len = min(TILE, end - t0);
    float lm = -INFINITY;
    for (int j = tid; j < len; j += TH) {
      const T* kr = Kp + addr(t0 + j);
      float dot = 0.f;
      for (int d = 0; d < D; ++d) dot += qs[d] * to_f(kr[d]);
      dot *= scale;
      sc[j] = dot;
      lm = fmaxf(lm, dot);
    }
    const float mNew = fmaxf(m, block_max(lm, red));
    const float alpha = expf(m - mNew);
    float ls = 0.f;
    for (int j = tid; j < len; j += TH) {
      const float p = expf(sc[j] - mNew);
      sc[j] = p;
      ls += p;
    }
    l = l * alpha + block_sum(ls, red);
    m = mNew;
    acc *= alpha;
    for (int j = part; j < len; j += 2) acc += sc[j] * to_f(Vp[addr(t0 + j) + c]);
    __syncthreads();
  }
  if (part == 1) comb[c] = acc;
  __syncthreads();
  if (part == 0) po[((size_t)bh * S + split) * D + c] = acc + comb[c];
  if (tid == 0) { pm[(size_t)bh * S + split] = m; pl[(size_t)bh * S + split] = l; }
}

template <typename T>
__global__ void paged_merge(const float* pm, const float* pl, const float* po, T* out, int S) {
  const int bh = blockIdx.x, c = threadIdx.x;
  float M = -INFINITY;
  for (int s = 0; s < S; ++s) M = fmaxf(M, pm[(size_t)bh * S + s]);
  float l = 0.f, o = 0.f;
  if (M != -INFINITY) {
    for (int s = 0; s < S; ++s) {
      const float w = expf(pm[(size_t)bh * S + s] - M);
      l += w * pl[(size_t)bh * S + s];
      o += w * po[((size_t)bh * S + s) * D + c];
    }
  }
  out[(size_t)bh * D + c] = from_f<T>(l > 0.f ? o / l : 0.f);
}

template <typename T>
static void run(const void* Q, const void* Kp, const void* Vp, const int* table, const int* lengths,
                float* pm, float* pl, float* po, void* out, int B, int H, int Hkv, int bs, int maxb,
                int chunk, cudaStream_t st) {
  const int S = (maxb * bs + chunk - 1) / chunk;
  paged_partial<T><<<dim3(S, B * H), TH, 0, st>>>((const T*)Q, (const T*)Kp, (const T*)Vp, table, lengths,
                                                  pm, pl, po, H, Hkv, bs, maxb, chunk, S);
  paged_merge<T><<<B * H, D, 0, st>>>(pm, pl, po, (T*)out, S);
}

cudaError_t paged_launch(const void* Q, const void* Kp, const void* Vp, const int* table, const int* lengths,
                         float* pm, float* pl, float* po, void* out, int B, int H, int Hkv, int bs, int maxb,
                         int chunk, int dtype, cudaStream_t st) {
  if (dtype == DT_F32)       run<float>(Q, Kp, Vp, table, lengths, pm, pl, po, out, B, H, Hkv, bs, maxb, chunk, st);
  else if (dtype == DT_F16)  run<__half>(Q, Kp, Vp, table, lengths, pm, pl, po, out, B, H, Hkv, bs, maxb, chunk, st);
  else if (dtype == DT_BF16) run<__nv_bfloat16>(Q, Kp, Vp, table, lengths, pm, pl, po, out, B, H, Hkv, bs, maxb, chunk, st);
  else return cudaErrorInvalidValue;
  return cudaGetLastError();
}
