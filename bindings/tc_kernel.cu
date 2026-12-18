// Tensor-core (WMMA) prefill attention for FP16 / BF16 inputs, head dimension 64.
// One warp owns 16 query rows; a block of 4 warps owns 64 rows and loops over K/V tiles of 64 keys.
// Per tile and per warp:
//   1. S = Q x K^T  : 16 x 64 scores with 4 x 4 WMMA 16x16x16 multiply-accumulates (FP32 accumulator)
//   2. online softmax on S (max, exp, sum, rescale) with ordinary cores; P is written back as T
//   3. O += P x V   : 4 x 4 WMMA multiply-accumulates; the running output o stays in FP32 registers
// Lane mapping for steps 2 and 3: lane = 2*r + h owns row r (0..15) and columns [32h, 32h+32).
// N must be a multiple of 64 (the PyTorch wrapper pads). Output is rounded to T once at the end.
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include "mixed.cuh"
using namespace nvcuda;

constexpr int D = 64, BR = 64, BC = 64, LD = 72 /*T row stride*/, LS = 68 /*float row stride*/;
constexpr float NEG = -1e30f;

template <typename T>
__global__ void __launch_bounds__(128)
attn_tc(const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, T* __restrict__ O,
        const int* __restrict__ lengths, int N, int H, int causal) {
  __shared__ __align__(32) T ks[BC * LD];
  __shared__ __align__(32) T vs[BC * LD];
  __shared__ __align__(32) T ps[4 * 16 * LD];        // probabilities P, one 16 x 64 tile per warp
  __shared__ __align__(32) float ss[4 * 16 * LS];    // scores S, then the P x V partial result

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bh = blockIdx.y;
  const int L = min(lengths[bh / H], N);
  const size_t base = (size_t)bh * N * D;
  const int row0 = blockIdx.x * BR + warp * 16;      // first query row of this warp
  const int r = lane >> 1, h = lane & 1;
  const int myrow = row0 + r;
  float* sw = ss + warp * 16 * LS;
  T* pw = ps + warp * 16 * LD;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> qf[4];
  #pragma unroll
  for (int ds = 0; ds < 4; ++ds) wmma::load_matrix_sync(qf[ds], Q + base + (size_t)row0 * D + ds * 16, D);

  float o[32];
  #pragma unroll
  for (int c = 0; c < 32; ++c) o[c] = 0.f;
  float m = NEG, l = 0.f;
  const T zero = from_f<T>(0.f);
  const int kmax = causal ? min(L, ((int)blockIdx.x + 1) * BR) : L;   // skip tiles entirely in the future

  for (int j0 = 0; j0 < kmax; j0 += BC) {
    __syncthreads();                                  // previous tile fully consumed
    for (int idx = tid; idx < BC * D; idx += 128) {   // cooperative tile load
      const int rr = idx >> 6, cc = idx & 63, key = j0 + rr;
      ks[rr * LD + cc] = key < N ? K[base + (size_t)key * D + cc] : zero;
      vs[rr * LD + cc] = key < N ? V[base + (size_t)key * D + cc] : zero;
    }
    __syncthreads();

    // 1. scores
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.f);
      #pragma unroll
      for (int ds = 0; ds < 4; ++ds) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> bf;   // K tile read as K^T
        wmma::load_matrix_sync(bf, ks + nb * 16 * LD + ds * 16, LD);
        wmma::mma_sync(acc, qf[ds], bf, acc);
      }
      wmma::store_matrix_sync(sw + nb * 16, acc, LS, wmma::mem_row_major);
    }
    __syncwarp();

    // 2. online softmax on this lane's 32 scores
    float sv[32], mx = NEG;
    const float* srow = sw + r * LS + h * 32;
    #pragma unroll
    for (int c = 0; c < 32; ++c) {
      const int key = j0 + h * 32 + c;
      const bool masked = (myrow >= L) || (key >= L) || (causal && key > myrow);
      sv[c] = masked ? NEG : srow[c] * 0.125f;        // 1 / sqrt(64)
      mx = fmaxf(mx, sv[c]);
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const float mNew = fmaxf(m, mx), alpha = __expf(m - mNew);
    float psum = 0.f;
    #pragma unroll
    for (int c = 0; c < 32; ++c) {
      const float p = (sv[c] <= -1e29f) ? 0.f : __expf(sv[c] - mNew);
      psum += p;
      pw[r * LD + h * 32 + c] = from_f<T>(p);
    }
    psum += __shfl_xor_sync(0xffffffffu, psum, 1);
    l = alpha * l + psum;
    m = mNew;
    __syncwarp();

    // 3. O += P x V (partial result goes to ss, then is merged into o with the rescale factor)
    #pragma unroll
    for (int db = 0; db < 4; ++db) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.f);
      #pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> pf;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> vf;
        wmma::load_matrix_sync(pf, pw + kk * 16, LD);
        wmma::load_matrix_sync(vf, vs + kk * 16 * LD + db * 16, LD);
        wmma::mma_sync(acc, pf, vf, acc);
      }
      wmma::store_matrix_sync(sw + db * 16, acc, LS, wmma::mem_row_major);
    }
    __syncwarp();
    #pragma unroll
    for (int c = 0; c < 32; ++c) o[c] = o[c] * alpha + sw[r * LS + h * 32 + c];
    __syncwarp();
  }
  const float inv = l > 0.f ? 1.f / l : 0.f;          // rows with no valid key are written as zero
  #pragma unroll
  for (int c = 0; c < 32; ++c) O[base + (size_t)myrow * D + h * 32 + c] = from_f<T>(o[c] * inv);
}

template <typename T>
static void launch_t(const void* Q, const void* K, const void* V, void* O, const int* lengths,
                     int B, int H, int N, int causal, cudaStream_t stream) {
  attn_tc<T><<<dim3(N / BR, B * H), 128, 0, stream>>>((const T*)Q, (const T*)K, (const T*)V, (T*)O,
                                                      lengths, N, H, causal);
}

// dtype: 1 = FP16, 2 = BF16. N must be a multiple of 64.
cudaError_t attn_tc_launch(const void* Q, const void* K, const void* V, void* O, const int* lengths,
                           int B, int H, int N, int causal, int dtype, cudaStream_t stream) {
  if (N % BR != 0) return cudaErrorInvalidValue;
  if (dtype == DT_F16)       launch_t<__half>(Q, K, V, O, lengths, B, H, N, causal, stream);
  else if (dtype == DT_BF16) launch_t<__nv_bfloat16>(Q, K, V, O, lengths, B, H, N, causal, stream);
  else return cudaErrorInvalidValue;
  return cudaGetLastError();
}
