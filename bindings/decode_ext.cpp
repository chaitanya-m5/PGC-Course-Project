// PyTorch binding for KV-cache decoding.
// q: [B, H, 1, 64], k and v: [B, Hkv, N, 64] (the cache, N = capacity), float32, float16 or bfloat16 CUDA (one dtype); arithmetic is FP32.
// H must be a multiple of Hkv (grouped-query attention); Hkv == H is ordinary attention.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

cudaError_t decode_launch(const void* Q, const void* K, const void* V,
                          const int* lengths, float* pm, float* pl, float* po,
                          void* out, int B, int H, int Hkv, int N, int chunk,
                          int dtype, cudaStream_t stream);

static int dtype_code(const torch::Tensor& t) {
  switch (t.scalar_type()) {
    case torch::kFloat32: return 0;
    case torch::kFloat16: return 1;
    case torch::kBFloat16: return 2;
    default: TORCH_CHECK(false, "dtype must be float32, float16 or bfloat16"); return -1;
  }
}

torch::Tensor decode(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                     torch::Tensor lengths, int64_t chunk, bool check) {
  TORCH_CHECK(q.dim() == 4 && q.size(2) == 1 && q.size(3) == 64, "q must be [B, H, 1, 64]");
  dtype_code(q);
  TORCH_CHECK(k.dim() == 4 && k.size(0) == q.size(0) && k.size(3) == 64 &&
              v.sizes() == k.sizes(), "k, v must be [B, Hkv, N, 64]");
  TORCH_CHECK(k.size(1) > 0 && q.size(1) % k.size(1) == 0,
              "query heads must be a multiple of key/value heads");
  for (const auto& t : {q, k, v}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == q.scalar_type(), "need CUDA tensors of one dtype");
    TORCH_CHECK(t.device() == q.device(), "tensors must be on one device");
  }
  const int64_t B = q.size(0), H = q.size(1), Hkv = k.size(1), N = k.size(2);
  TORCH_CHECK(N > 0 && chunk > 0, "need N > 0 and chunk > 0");
  TORCH_CHECK(lengths.dim() == 1 && lengths.size(0) == B &&
              lengths.scalar_type() == torch::kInt32, "lengths must be int32 [B]");
  if (check) {   // reads the values (a GPU sync if lengths is on the GPU); check=false skips it for speed
    TORCH_CHECK(lengths.min().item<int>() >= 0 && lengths.max().item<int>() <= N,
                "lengths must be between 0 and N");
  }

  c10::cuda::CUDAGuard guard(q.device());
  auto qc = q.contiguous(), kc = k.contiguous(), vc = v.contiguous();
  auto len = lengths.to(q.device()).contiguous();
  const int64_t S = (N + chunk - 1) / chunk;
  auto opts = qc.options().dtype(torch::kFloat32);   // partial results stay FP32
  auto pm = torch::empty({B * H, S}, opts);
  auto pl = torch::empty({B * H, S}, opts);
  auto po = torch::empty({B * H, S, 64}, opts);
  auto out = torch::empty_like(qc);
  const cudaError_t err = decode_launch(
      qc.data_ptr(), kc.data_ptr(), vc.data_ptr(),
      len.data_ptr<int>(), pm.data_ptr<float>(), pl.data_ptr<float>(),
      po.data_ptr<float>(), out.data_ptr(), (int)B, (int)H, (int)Hkv,
      (int)N, (int)chunk, dtype_code(qc), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "CUDA launch failed: ", cudaGetErrorString(err));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode", &decode, "Split-sequence KV-cache decoding (one query per head). check=False skips the lengths range check "
        "(lengths must then be int32 in [0, N]; pass them on the GPU to avoid a host-to-device copy)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("lengths"), py::arg("chunk"), py::arg("check") = true);
}
