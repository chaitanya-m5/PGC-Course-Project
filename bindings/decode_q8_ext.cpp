// PyTorch binding for INT8-KV-cache decoding.
// q: [B, H, 1, 64] float32/float16/bfloat16; kq, vq: int8 [B, Hkv, N, 64]; ks, vs: float32 [B, Hkv, N] (per-token scales).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

cudaError_t decode_q8_launch(const void* Q, const void* K, const void* V, const float* KS, const float* VS,
                             const int* lengths, float* pm, float* pl, float* po, void* out,
                             int B, int H, int Hkv, int N, int chunk, int dtype, cudaStream_t s);

torch::Tensor decode_q8(torch::Tensor q, torch::Tensor kq, torch::Tensor ks, torch::Tensor vq, torch::Tensor vs,
                        torch::Tensor lengths, int64_t chunk, bool check) {
  TORCH_CHECK(q.dim() == 4 && q.size(2) == 1 && q.size(3) == 64, "q must be [B, H, 1, 64]");
  int dtype = q.scalar_type() == torch::kFloat32 ? 0 : q.scalar_type() == torch::kFloat16 ? 1 :
              q.scalar_type() == torch::kBFloat16 ? 2 : -1;
  TORCH_CHECK(dtype >= 0, "q must be float32, float16 or bfloat16");
  TORCH_CHECK(kq.dim() == 4 && kq.size(0) == q.size(0) && kq.size(3) == 64 && vq.sizes() == kq.sizes(),
              "kq, vq must be [B, Hkv, N, 64]");
  TORCH_CHECK(kq.scalar_type() == torch::kInt8 && vq.scalar_type() == torch::kInt8, "kq, vq must be int8");
  TORCH_CHECK(ks.scalar_type() == torch::kFloat32 && vs.scalar_type() == torch::kFloat32, "scales must be float32");
  TORCH_CHECK(ks.sizes() == kq.sizes().slice(0, 3) && vs.sizes() == ks.sizes(), "scales must be [B, Hkv, N]");
  TORCH_CHECK(kq.size(1) > 0 && q.size(1) % kq.size(1) == 0, "query heads must be a multiple of K/V heads");
  for (const auto& t : {q, kq, vq, ks, vs}) {
    TORCH_CHECK(t.is_cuda() && t.device() == q.device(), "all tensors must be CUDA tensors on one device");
  }
  const int64_t B = q.size(0), H = q.size(1), Hkv = kq.size(1), N = kq.size(2);
  TORCH_CHECK(N > 0 && chunk > 0, "need N > 0 and chunk > 0");
  TORCH_CHECK(lengths.dim() == 1 && lengths.size(0) == B && lengths.scalar_type() == torch::kInt32, "lengths must be int32 [B]");
  if (check) {
    TORCH_CHECK(lengths.min().item<int>() >= 0 && lengths.max().item<int>() <= N, "lengths must be between 0 and N");
  }
  c10::cuda::CUDAGuard guard(q.device());
  auto qc = q.contiguous(), kc = kq.contiguous(), vc = vq.contiguous(), ksc = ks.contiguous(), vsc = vs.contiguous();
  auto len = lengths.to(q.device()).contiguous();
  const int64_t S = (N + chunk - 1) / chunk;
  auto opts = qc.options().dtype(torch::kFloat32);
  auto pm = torch::empty({B * H, S}, opts), pl = torch::empty({B * H, S}, opts), po = torch::empty({B * H, S, 64}, opts);
  auto out = torch::empty_like(qc);
  const cudaError_t err = decode_q8_launch(qc.data_ptr(), kc.data_ptr(), vc.data_ptr(), ksc.data_ptr<float>(),
      vsc.data_ptr<float>(), len.data_ptr<int>(), pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(),
      out.data_ptr(), (int)B, (int)H, (int)Hkv, (int)N, (int)chunk, dtype, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "CUDA launch failed: ", cudaGetErrorString(err));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode_q8", &decode_q8, "Split-sequence decoding over an INT8 KV cache (check=False skips the lengths range check)",
        py::arg("q"), py::arg("kq"), py::arg("ks"), py::arg("vq"), py::arg("vs"), py::arg("lengths"), py::arg("chunk"),
        py::arg("check") = true);
}
