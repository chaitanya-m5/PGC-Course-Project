// Mixed precision helpers: data is stored as FP32, FP16 or BF16; ALL arithmetic is done in FP32.
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>

enum DType { DT_F32 = 0, DT_F16 = 1, DT_BF16 = 2 };

__device__ __forceinline__ float to_f(float x)         { return x; }
__device__ __forceinline__ float to_f(__half x)        { return __half2float(x); }
__device__ __forceinline__ float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }
template <typename T> __device__ __forceinline__ T from_f(float x);
template <> __device__ __forceinline__ float         from_f<float>(float x)         { return x; }
template <> __device__ __forceinline__ __half        from_f<__half>(float x)        { return __float2half_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
