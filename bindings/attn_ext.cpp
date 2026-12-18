// PyTorch binding. Inputs: [B, H, N, 64] CUDA tensors of one dtype: float32, float16 or bfloat16.
// Arithmetic is FP32 in every case; the output has the input dtype.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

cudaError_t attn_launch(const void* Q, const void* K, const void* V, void* O,
                        const int* lengths, int B, int H, int N, int causal,
                        int dtype, cudaStream_t stream);

static int dtype_code(const torch::Tensor& t) {
  switch (t.scalar_type()) {
    case torch::kFloat32: return 0;
    case torch::kFloat16: return 1;
    case torch::kBFloat16: return 2;
    default: TORCH_CHECK(false, "dtype must be float32, float16 or bfloat16"); return -1;
  }
}

torch::Tensor forward(torch::Tensor q, torch::Tensor k, torch::Tensor v,
                      torch::Tensor lengths, bool causal) {
  TORCH_CHECK(q.dim() == 4 && q.size(3) == 64, "q must be [B, H, N, 64]");
  dtype_code(q);
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "q, k, v shapes must match");
  for (const auto& t : {q, k, v}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == q.scalar_type(), "need CUDA tensors of one dtype");
    TORCH_CHECK(t.device() == q.device(), "tensors must be on one device");
  }
  const int64_t B = q.size(0), H = q.size(1), N = q.size(2);
  TORCH_CHECK(B > 0 && H > 0 && N > 0, "empty input");
  TORCH_CHECK(lengths.dim() == 1 && lengths.size(0) == B &&
              lengths.scalar_type() == torch::kInt32, "lengths must be int32 [B]");
  TORCH_CHECK(lengths.min().item<int>() >= 0 && lengths.max().item<int>() <= N,
              "lengths must be between 0 and N");

  c10::cuda::CUDAGuard guard(q.device());
  auto qc = q.contiguous(), kc = k.contiguous(), vc = v.contiguous();
  auto len = lengths.to(q.device()).contiguous();
  auto out = torch::empty_like(qc);
  const cudaError_t err = attn_launch(
      qc.data_ptr(), kc.data_ptr(), vc.data_ptr(), out.data_ptr(),
      len.data_ptr<int>(), (int)B, (int)H, (int)N, causal ? 1 : 0,
      dtype_code(qc), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "CUDA launch failed: ", cudaGetErrorString(err));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "Tiled attention (forward only)");
}
