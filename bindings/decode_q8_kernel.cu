// KV-cache decoding with an INT8-quantised cache.
// K and V are stored as int8 [B*Hkv][N][64] with one FP32 scale per cached token and K/V head
// (x ~= q * scale, scale = max|x| / 127). Decoding is memory-bound, so reading 1 byte instead of 2 (FP16)
// per cached value cuts the traffic by almost half. Q, the output and all arithmetic are FP32 / T as in decode_kernel.cu;
// the scales are folded into the scores (s = scale_k * dot(q, kq)) and into the probabilities (p * scale_v).
// GQA: query head h reads K/V head h / (H / Hkv).
#include <cuda_runtime.h>
#include <cstdint>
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

// dot product of 16 int8 values (one int4 load) with 16 floats
__device__ __forceinline__ float dot16(const int4 w, const float* q) {
  const int words[4] = {w.x, w.y, w.z, w.w};
  float s = 0.f;
  #pragma unroll
  for (int k = 0; k < 4; ++k)
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      s += q[4 * k + i] * (float)(int8_t)((words[k] >> (8 * i)) & 0xFF);
  return s;
}

template <typename T>
__global__ void decode_partial_q8(const T* Q, const int8_t* K, const int8_t* V,
                                  const float* KS, const float* VS, const int* lengths,
                                  float* pm, float* pl, float* po,
                                  int H, int Hkv, int N, int chunk, int S) {
  __shared__ float qs[D], sc[TILE], red[4], comb[D];
  const int tid = threadIdx.x, split = blockIdx.x, bh = blockIdx.y;
  const int b = bh / H, h = bh % H;
  const int L = lengths[b];
  const int start = split * chunk;
  const int end = min(L, start + chunk);
  const int kvh = h / (H / Hkv);
  const size_t row0 = ((size_t)b * Hkv + kvh) * N;          // index of this head's first cached token
  if (tid < D) qs[tid] = to_f(Q[(size_t)bh * D + tid]);
  __syncthreads();

  const int c = tid & 63, part = tid >> 6;
  const float scale = 0.125f;
  float m = -INFINITY, l = 0.0f, acc = 0.0f;

  for (int t0 = start; t0 < end; t0 += TILE) {
    const int len = min(TILE, end - t0);
    float lm = -INFINITY;
    for (int j = tid; j < len; j += TH) {
      const size_t tok = row0 + t0 + j;
      const int4* kr = reinterpret_cast<const int4*>(K + tok * D);   // 64 bytes, 16-byte aligned
      float dot = 0.0f;
      #pragma unroll
      for (int w = 0; w < 4; ++w) dot += dot16(kr[w], qs + 16 * w);
      dot *= scale * KS[tok];
      sc[j] = dot;
      lm = fmaxf(lm, dot);
    }
    const float mNew = fmaxf(m, block_max(lm, red));
    const float alpha = expf(m - mNew);
    float ls = 0.0f;
    for (int j = tid; j < len; j += TH) {
      const float p = expf(sc[j] - mNew);
      sc[j] = p;
      ls += p;
    }
    l = l * alpha + block_sum(ls, red);
    m = mNew;
    acc *= alpha;
    for (int j = part; j < len; j += 2) {
      const size_t tok = row0 + t0 + j;
      acc += sc[j] * VS[tok] * (float)V[tok * D + c];
    }
    __syncthreads();
  }
  if (part == 1) comb[c] = acc;
  __syncthreads();
  if (part == 0) po[((size_t)bh * S + split) * D + c] = acc + comb[c];
  if (tid == 0) { pm[(size_t)bh * S + split] = m; pl[(size_t)bh * S + split] = l; }
}

template <typename T>
__global__ void decode_merge_q8(const float* pm, const float* pl, const float* po, T* out, int S) {
  const int bh = blockIdx.x, c = threadIdx.x;
  float M = -INFINITY;
  for (int s = 0; s < S; ++s) M = fmaxf(M, pm[(size_t)bh * S + s]);
  float l = 0.0f, o = 0.0f;
  if (M != -INFINITY) {
    for (int s = 0; s < S; ++s) {
      const float w = expf(pm[(size_t)bh * S + s] - M);
      l += w * pl[(size_t)bh * S + s];
      o += w * po[((size_t)bh * S + s) * D + c];
    }
  }
  out[(size_t)bh * D + c] = from_f<T>((l > 0.0f) ? o / l : 0.0f);
}

template <typename T>
static void run(const void* Q, const void* K, const void* V, const float* KS, const float* VS, const int* lengths,
                float* pm, float* pl, float* po, void* out, int B, int H, int Hkv, int N, int chunk, cudaStream_t s) {
  const int S = (N + chunk - 1) / chunk;
  decode_partial_q8<T><<<dim3(S, B * H), TH, 0, s>>>((const T*)Q, (const int8_t*)K, (const int8_t*)V, KS, VS,
                                                     lengths, pm, pl, po, H, Hkv, N, chunk, S);
  decode_merge_q8<T><<<B * H, D, 0, s>>>(pm, pl, po, (T*)out, S);
}

// dtype of Q / output: 0 = FP32, 1 = FP16, 2 = BF16. K, V are int8; KS, VS are FP32 scales [B*Hkv*N].
cudaError_t decode_q8_launch(const void* Q, const void* K, const void* V, const float* KS, const float* VS,
                             const int* lengths, float* pm, float* pl, float* po, void* out,
                             int B, int H, int Hkv, int N, int chunk, int dtype, cudaStream_t s) {
  if (dtype == DT_F32)       run<float>(Q, K, V, KS, VS, lengths, pm, pl, po, out, B, H, Hkv, N, chunk, s);
  else if (dtype == DT_F16)  run<__half>(Q, K, V, KS, VS, lengths, pm, pl, po, out, B, H, Hkv, N, chunk, s);
  else if (dtype == DT_BF16) run<__nv_bfloat16>(Q, K, V, KS, VS, lengths, pm, pl, po, out, B, H, Hkv, N, chunk, s);
  else return cudaErrorInvalidValue;
  return cudaGetLastError();
}
