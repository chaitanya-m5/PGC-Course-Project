// Tiled attention with right padding. No PyTorch headers here.
// Mixed precision: Q, K, V, O and the shared-memory tiles are stored as T (FP32, FP16 or BF16);
// dot products, m, l and the output accumulator o are always FP32.
#include <cuda_runtime.h>
#include <cmath>
#include "mixed.cuh"

#ifndef ATTN_BC
#define ATTN_BC 32
#endif
constexpr int D = 64;
constexpr int BR = 128;
constexpr int BC = ATTN_BC;

template <typename T>
__global__ void attn_tiled(const T* Q, const T* K, const T* V, T* O,
                           const int* lengths, int N, int H, int causal) {
  __shared__ T ks[BC][D], vs[BC][D];
  const int tid = threadIdx.x;
  const int bh = blockIdx.y;                 // batch * H + head
  const int L = lengths[bh / H];             // valid tokens in this sequence
  const size_t base = (size_t)bh * N * D;
  const int row = (int)blockIdx.x * BR + tid;
  const bool inside = row < N;
  const bool active = row < L;
  const float scale = 1.0f / sqrtf((float)D);

  float q[D], o[D], s[BC];
  float m = -INFINITY, l = 0.0f;
  for (int c = 0; c < D; ++c) {
    q[c] = active ? to_f(Q[base + (size_t)row * D + c]) : 0.0f;
    o[c] = 0.0f;
  }
  const int lastRow = min(L, ((int)blockIdx.x + 1) * BR) - 1;
  const int keyEnd = causal ? lastRow + 1 : L;

  for (int k0 = 0; k0 < keyEnd; k0 += BC) {
    const int len = min(BC, L - k0);
    __syncthreads();
    for (int i = tid; i < len * D; i += BR) {
      ks[i / D][i % D] = K[base + (size_t)k0 * D + i];
      vs[i / D][i % D] = V[base + (size_t)k0 * D + i];
    }
    __syncthreads();
    if (!active) continue;
    const int valid = causal ? min(len, row - k0 + 1) : len;
    if (valid <= 0) continue;
    float mNew = m;
    for (int j = 0; j < valid; ++j) {
      float dot = 0.0f;
      for (int c = 0; c < D; ++c) dot += q[c] * to_f(ks[j][c]);
      s[j] = dot * scale;
      mNew = fmaxf(mNew, s[j]);
    }
    const float alpha = expf(m - mNew);
    l *= alpha;
    for (int c = 0; c < D; ++c) o[c] *= alpha;
    for (int j = 0; j < valid; ++j) {
      const float p = expf(s[j] - mNew);
      l += p;
      for (int c = 0; c < D; ++c) o[c] += p * to_f(vs[j][c]);
    }
    m = mNew;
  }
  if (inside)                                  // padded rows are written as zero
    for (int c = 0; c < D; ++c)
      O[base + (size_t)row * D + c] = from_f<T>(active ? o[c] / l : 0.0f);
}

template <typename T>
static void launch_t(const void* Q, const void* K, const void* V, void* O, const int* lengths,
                     int B, int H, int N, int causal, cudaStream_t stream) {
  attn_tiled<T><<<dim3((N + BR - 1) / BR, B * H), BR, 0, stream>>>(
      (const T*)Q, (const T*)K, (const T*)V, (T*)O, lengths, N, H, causal);
}

// dtype: 0 = FP32, 1 = FP16, 2 = BF16 (see mixed.cuh). Pointers are raw device pointers of that type.
cudaError_t attn_launch(const void* Q, const void* K, const void* V, void* O,
                        const int* lengths, int B, int H, int N, int causal,
                        int dtype, cudaStream_t stream) {
  if (dtype == DT_F32)       launch_t<float>(Q, K, V, O, lengths, B, H, N, causal, stream);
  else if (dtype == DT_F16)  launch_t<__half>(Q, K, V, O, lengths, B, H, N, causal, stream);
  else if (dtype == DT_BF16) launch_t<__nv_bfloat16>(Q, K, V, O, lengths, B, H, N, causal, stream);
  else return cudaErrorInvalidValue;
  return cudaGetLastError();
}
