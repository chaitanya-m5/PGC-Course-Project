// PyTorch binding for the version-2 tensor-core kernel. q, k, v: [B, H, N, D], D = 64 or 128, float16 / bfloat16 CUDA.
// N is padded to a multiple of 64 internally; outputs have the input shape.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <vector>

cudaError_t attn_tc2_launch(const void* Q, const void* K, const void* V, void* O, float* LSE, const int* lengths,
                            int B, int H, int N, int D, int causal, int dtype, int tile, cudaStream_t stream);

std::vector<torch::Tensor> forward_lse(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                                       torch::Tensor lengths, bool causal, int64_t tile) {
  TORCH_CHECK(q.dim() == 4 && (q.size(3) == 64 || q.size(3) == 128), "q must be [B, H, N, 64 or 128]");
  TORCH_CHECK(q.scalar_type() == torch::kFloat16 || q.scalar_type() == torch::kBFloat16,
              "tensor-core kernel needs float16 or bfloat16");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "q, k, v shapes must match");
  for (const auto& t : {q, k, v}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == q.scalar_type(), "need CUDA tensors of one dtype");
    TORCH_CHECK(t.device() == q.device(), "tensors must be on one device");
  }
  const int64_t B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(3);
  TORCH_CHECK(B > 0 && H > 0 && N > 0, "empty input");
  TORCH_CHECK(lengths.dim() == 1 && lengths.size(0) == B && lengths.scalar_type() == torch::kInt32,
              "lengths must be int32 [B]");
  TORCH_CHECK(lengths.min().item<int>() >= 0 && lengths.max().item<int>() <= N, "lengths must be between 0 and N");
  c10::cuda::CUDAGuard guard(q.device());
  const int64_t Np = (N + 63) / 64 * 64;
  auto pad = [&](const torch::Tensor& t) {
    auto c = t.contiguous();
    return Np == N ? c : torch::constant_pad_nd(c, {0, 0, 0, Np - N}, 0.0).contiguous();
  };
  auto qc = pad(q), kc = pad(k), vc = pad(v);
  auto len = lengths.to(q.device()).contiguous();
  auto out = torch::empty_like(qc);
  auto lse = torch::empty({B, H, Np}, q.options().dtype(torch::kFloat32));
  const int dtype = q.scalar_type() == torch::kFloat16 ? 1 : 2;
  const cudaError_t err = attn_tc2_launch(qc.data_ptr(), kc.data_ptr(), vc.data_ptr(), out.data_ptr(),
      lse.data_ptr<float>(), len.data_ptr<int>(), (int)B, (int)H, (int)Np, (int)D, causal ? 1 : 0, dtype,
      (int)tile, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "CUDA launch failed (check head dim / tile / shared memory): ", cudaGetErrorString(err));
  if (Np != N) { out = out.narrow(2, 0, N).contiguous(); lse = lse.narrow(2, 0, N).contiguous(); }
  return {out, lse};
}

torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor lengths,
                      bool causal, int64_t tile) {
  return forward_lse(q, k, v, lengths, causal, tile)[0];
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward_lse", &forward_lse, "Tensor-core attention; returns (out, logsumexp)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("lengths"), py::arg("causal"), py::arg("tile") = 0);
  m.def("forward", &forward, "Tensor-core attention; returns out",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("lengths"), py::arg("causal"), py::arg("tile") = 0);
}
