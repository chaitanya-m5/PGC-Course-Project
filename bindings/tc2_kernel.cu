// Tensor-core (WMMA) prefill attention, version 2: head dimension 64 or 128, cp.async double-buffered K/V tiles,
// and the per-row log-sum-exp (LSE) written out so that a backward pass can recompute the probabilities.
// Data type T is FP16 or BF16; all softmax state and the running output stay in FP32.
//
// One warp owns 16 query rows, a block of 4 warps owns 64 rows (grid.x = N / 64). Per K/V tile of BC keys:
//   S = Q x K^T (WMMA, FP32 accumulate) -> online softmax -> P (as T) -> O += P x V (WMMA)
// While tile t is computed, tile t+1 is already being copied global -> shared with cp.async (16-byte copies).
// Lane mapping for the softmax and the O update: lane = 2*r + h owns row r and columns [h*BC/2, (h+1)*BC/2) of S
// and output columns [h*D/2, (h+1)*D/2).
// N must be a multiple of 64 (the PyTorch wrapper pads). Shared memory is dynamic (up to ~72 KB).
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include "mixed.cuh"
using namespace nvcuda;

constexpr float NEG = -1e30f;
constexpr int BR = 64;   // query rows per block

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int Nw> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(Nw) : "memory"); }

template <int D, int BC> struct Cfg {
  static constexpr int LD = D + 8;                              // row stride (elements) of K/V tiles
  static constexpr int LP = BC + 8;                             // row stride of P
  static constexpr int LS = (D > BC ? D : BC) + 4;              // row stride (floats) of S / partial O
  static constexpr int KV = BC * LD;                            // elements per K or V tile
  static constexpr size_t BYTES = (size_t)(4 * KV + 4 * 16 * LP) * 2 + (size_t)4 * 16 * LS * 4;
};

template <typename T, int D, int BC>
__device__ __forceinline__ void load_tile(T* kdst, T* vdst, const T* Kg, const T* Vg, int j0, int tid) {
  constexpr int CH = D / 8, TOT = BC * CH;                      // 16-byte chunks per tile
  for (int idx = tid; idx < TOT; idx += 128) {
    const int rr = idx / CH, c8 = idx % CH;
    cp_async16(kdst + rr * (D + 8) + c8 * 8, Kg + (size_t)(j0 + rr) * D + c8 * 8);
    cp_async16(vdst + rr * (D + 8) + c8 * 8, Vg + (size_t)(j0 + rr) * D + c8 * 8);
  }
}

template <typename T, int D, int BC>
__global__ void __launch_bounds__(128)
attn_tc2(const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, T* __restrict__ O,
         float* __restrict__ LSE, const int* __restrict__ lengths, int N, int H, int causal, float scale) {
  using C = Cfg<D, BC>;
  constexpr int HB = BC / 2, HD = D / 2, DS = D / 16, NB = BC / 16;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  T* ks = reinterpret_cast<T*>(smem_raw);                       // 2 buffers
  T* vs = ks + 2 * C::KV;                                       // 2 buffers
  T* ps = vs + 2 * C::KV;                                       // 4 warps x 16 x LP
  float* ss = reinterpret_cast<float*>(ps + 4 * 16 * C::LP);    // 4 warps x 16 x LS

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int bh = blockIdx.y;
  const int L = min(lengths[bh / H], N);
  const size_t base = (size_t)bh * N * D;
  const int row0 = blockIdx.x * BR + warp * 16;
  const int r = lane >> 1, h = lane & 1;
  const int myrow = row0 + r;
  float* sw = ss + warp * 16 * C::LS;
  T* pw = ps + warp * 16 * C::LP;

  wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> qf[DS];
  #pragma unroll
  for (int ds = 0; ds < DS; ++ds) wmma::load_matrix_sync(qf[ds], Q + base + (size_t)row0 * D + ds * 16, D);

  float o[HD];
  #pragma unroll
  for (int c = 0; c < HD; ++c) o[c] = 0.f;
  float m = NEG, l = 0.f;
  const int kmax = causal ? min(L, ((int)blockIdx.x + 1) * BR) : L;
  const int nt = (kmax + BC - 1) / BC;                          // uniform over the block

  if (nt > 0) { load_tile<T, D, BC>(ks, vs, K + base, V + base, 0, tid); }
  cp_commit();

  for (int t = 0; t < nt; ++t) {
    const int cur = t & 1;
    if (t + 1 < nt) {                                           // prefetch the next tile into the other buffer
      load_tile<T, D, BC>(ks + (cur ^ 1) * C::KV, vs + (cur ^ 1) * C::KV, K + base, V + base, (t + 1) * BC, tid);
      cp_commit();
      cp_wait<1>();                                             // tile t has landed, t+1 may still be in flight
    } else {
      cp_wait<0>();
    }
    __syncthreads();                                            // everyone's copies of tile t are visible
    const T* kt = ks + cur * C::KV;
    const T* vt = vs + cur * C::KV;
    const int j0 = t * BC;

    // 1. scores
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.f);
      #pragma unroll
      for (int ds = 0; ds < DS; ++ds) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> bf;
        wmma::load_matrix_sync(bf, kt + nb * 16 * C::LD + ds * 16, C::LD);
        wmma::mma_sync(acc, qf[ds], bf, acc);
      }
      wmma::store_matrix_sync(sw + nb * 16, acc, C::LS, wmma::mem_row_major);
    }
    __syncwarp();

    // 2. online softmax on this lane's BC/2 scores
    float sv[HB], mx = NEG;
    const float* srow = sw + r * C::LS + h * HB;
    #pragma unroll
    for (int c = 0; c < HB; ++c) {
      const int key = j0 + h * HB + c;
      const bool masked = (myrow >= L) || (key >= L) || (causal && key > myrow);
      sv[c] = masked ? NEG : srow[c] * scale;
      mx = fmaxf(mx, sv[c]);
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    const float mNew = fmaxf(m, mx), alpha = __expf(m - mNew);
    float psum = 0.f;
    #pragma unroll
    for (int c = 0; c < HB; ++c) {
      const float p = (sv[c] <= -1e29f) ? 0.f : __expf(sv[c] - mNew);
      psum += p;
      pw[r * C::LP + h * HB + c] = from_f<T>(p);
    }
    psum += __shfl_xor_sync(0xffffffffu, psum, 1);
    l = alpha * l + psum;
    m = mNew;
    __syncwarp();

    // 3. O += P x V
    #pragma unroll
    for (int db = 0; db < DS; ++db) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
      wmma::fill_fragment(acc, 0.f);
      #pragma unroll
      for (int kk = 0; kk < NB; ++kk) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> pf;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> vf;
        wmma::load_matrix_sync(pf, pw + kk * 16, C::LP);
        wmma::load_matrix_sync(vf, vt + kk * 16 * C::LD + db * 16, C::LD);
        wmma::mma_sync(acc, pf, vf, acc);
      }
      wmma::store_matrix_sync(sw + db * 16, acc, C::LS, wmma::mem_row_major);
    }
    __syncwarp();
    #pragma unroll
    for (int c = 0; c < HD; ++c) o[c] = o[c] * alpha + sw[r * C::LS + h * HD + c];
    __syncthreads();                                            // tile buffer `cur` may now be overwritten
  }

  const float inv = l > 0.f ? 1.f / l : 0.f;
  #pragma unroll
  for (int c = 0; c < HD; ++c) O[base + (size_t)myrow * D + h * HD + c] = from_f<T>(o[c] * inv);
  if (h == 0) LSE[(size_t)bh * N + myrow] = l > 0.f ? m + logf(l) : INFINITY;   // +inf => probabilities are 0
}

template <typename T, int D, int BC>
static cudaError_t run(const void* Q, const void* K, const void* V, void* O, float* LSE, const int* lengths,
                       int B, int H, int N, int causal, cudaStream_t stream) {
  using C = Cfg<D, BC>;
  int dev = 0, maxOptin = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if ((int)C::BYTES > maxOptin) return cudaErrorInvalidValue;
  cudaError_t e = cudaFuncSetAttribute(attn_tc2<T, D, BC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)C::BYTES);
  if (e != cudaSuccess) return e;
  attn_tc2<T, D, BC><<<dim3(N / BR, B * H), 128, C::BYTES, stream>>>(
      (const T*)Q, (const T*)K, (const T*)V, (T*)O, LSE, lengths, N, H, causal, 1.0f / sqrtf((float)D));
  return cudaGetLastError();
}

template <typename T>
static cudaError_t dispatch(const void* Q, const void* K, const void* V, void* O, float* LSE, const int* lengths,
                            int B, int H, int N, int D, int causal, int tile, cudaStream_t s) {
  if (D == 64) {
    if (tile == 0 || tile == 64) return run<T, 64, 64>(Q, K, V, O, LSE, lengths, B, H, N, causal, s);
    if (tile == 32)              return run<T, 64, 32>(Q, K, V, O, LSE, lengths, B, H, N, causal, s);
  } else if (D == 128) {
    if (tile == 0 || tile == 32) return run<T, 128, 32>(Q, K, V, O, LSE, lengths, B, H, N, causal, s);
  }
  return cudaErrorInvalidValue;
}

// dtype: 1 = FP16, 2 = BF16. D: 64 or 128. tile: 0 = automatic, else K/V keys per tile (64: 32 or 64; 128: 32).
cudaError_t attn_tc2_launch(const void* Q, const void* K, const void* V, void* O, float* LSE, const int* lengths,
                            int B, int H, int N, int D, int causal, int dtype, int tile, cudaStream_t stream) {
  if (N % BR != 0) return cudaErrorInvalidValue;
  if (dtype == DT_F16)  return dispatch<__half>(Q, K, V, O, LSE, lengths, B, H, N, D, causal, tile, stream);
  if (dtype == DT_BF16) return dispatch<__nv_bfloat16>(Q, K, V, O, LSE, lengths, B, H, N, D, causal, tile, stream);
  return cudaErrorInvalidValue;
}
