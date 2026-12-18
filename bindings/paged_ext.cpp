// PyTorch binding for paged KV-cache decoding.
// q: [B, H, 1, 64]; k_pool, v_pool: [num_blocks, Hkv, block_size, 64]; block_table: int32 [B, max_blocks];
// lengths: int32 [B]. H must be a multiple of Hkv (GQA). float32, float16 or bfloat16 (one dtype).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

cudaError_t paged_launch(const void* Q, const void* Kp, const void* Vp, const int* table, const int* lengths,
                         float* pm, float* pl, float* po, void* out, int B, int H, int Hkv, int bs, int maxb,
                         int chunk, int dtype, cudaStream_t st);

torch::Tensor decode_paged(torch::Tensor q, torch::Tensor k_pool, torch::Tensor v_pool,
                           torch::Tensor block_table, torch::Tensor lengths, int64_t chunk) {
  TORCH_CHECK(q.dim() == 4 && q.size(2) == 1 && q.size(3) == 64, "q must be [B, H, 1, 64]");
  int dtype;
  switch (q.scalar_type()) {
    case torch::kFloat32: dtype = 0; break;
    case torch::kFloat16: dtype = 1; break;
    case torch::kBFloat16: dtype = 2; break;
    default: TORCH_CHECK(false, "dtype must be float32, float16 or bfloat16");
  }
  TORCH_CHECK(k_pool.dim() == 4 && k_pool.size(3) == 64 && v_pool.sizes() == k_pool.sizes(),
              "pools must be [num_blocks, Hkv, block_size, 64]");
  for (const auto& t : {q, k_pool, v_pool}) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == q.scalar_type(), "need CUDA tensors of one dtype");
    TORCH_CHECK(t.device() == q.device(), "tensors must be on one device");
  }
  const int64_t B = q.size(0), H = q.size(1), NB = k_pool.size(0), Hkv = k_pool.size(1), bs = k_pool.size(2);
  TORCH_CHECK(Hkv > 0 && H % Hkv == 0, "query heads must be a multiple of key/value heads");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == B && block_table.scalar_type() == torch::kInt32,
              "block_table must be int32 [B, max_blocks]");
  TORCH_CHECK(lengths.dim() == 1 && lengths.size(0) == B && lengths.scalar_type() == torch::kInt32,
              "lengths must be int32 [B]");
  const int64_t maxb = block_table.size(1);
  TORCH_CHECK(bs > 0 && maxb > 0 && chunk > 0, "need block_size, max_blocks, chunk > 0");
  auto len = lengths.to(q.device()).contiguous();
  TORCH_CHECK(len.min().item<int>() >= 0 && len.max().item<int>() <= maxb * bs,
              "lengths must be between 0 and max_blocks * block_size");
  auto table = block_table.to(q.device()).contiguous();
  {  // every table entry that a sequence actually uses must point into the pool
    auto pos = torch::arange(maxb, table.options().dtype(torch::kInt64)) * bs;
    auto used = pos.unsqueeze(0) < len.to(torch::kInt64).unsqueeze(1);
    auto vals = table.masked_select(used);
    TORCH_CHECK(vals.numel() == 0 || (vals.min().item<int>() >= 0 && vals.max().item<int>() < NB),
                "block_table has an entry outside the pool");
  }
  c10::cuda::CUDAGuard guard(q.device());
  auto qc = q.contiguous(), kc = k_pool.contiguous(), vc = v_pool.contiguous();
  const int64_t S = (maxb * bs + chunk - 1) / chunk;
  auto fo = qc.options().dtype(torch::kFloat32);
  auto pm = torch::empty({B * H, S}, fo), pl = torch::empty({B * H, S}, fo), po = torch::empty({B * H, S, 64}, fo);
  auto out = torch::empty_like(qc);
  const cudaError_t err = paged_launch(qc.data_ptr(), kc.data_ptr(), vc.data_ptr(), table.data_ptr<int>(),
      len.data_ptr<int>(), pm.data_ptr<float>(), pl.data_ptr<float>(), po.data_ptr<float>(), out.data_ptr(),
      (int)B, (int)H, (int)Hkv, (int)bs, (int)maxb, (int)chunk, dtype, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == cudaSuccess, "CUDA launch failed: ", cudaGetErrorString(err));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode_paged", &decode_paged, "Split-sequence decoding over a paged KV cache");
}
