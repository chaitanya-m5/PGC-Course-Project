"""GPU tests for FP16 / BF16 storage with FP32 arithmetic. Skipped without CUDA/PyTorch.
The reference is FP64 attention on the SAME (already rounded) inputs, so the only error allowed
is the rounding of the output to the storage type."""
import pytest
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
from bindings.loader import load_ext, load_decode

TOL = {torch.float16: 2e-3, torch.bfloat16: 1.6e-2}   # ~1 ulp of the output type for values of size ~1
DTYPES = list(TOL)

def ref_prefill(q, k, v, lens, causal):
    out = torch.zeros_like(q, dtype=torch.float64)
    for b, L in enumerate(lens):
        if L:
            s = q[b, :, :L].double() @ k[b, :, :L].double().transpose(-1, -2) / 8.0
            if causal:
                s = s.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), 1), float("-inf"))
            out[b, :, :L] = s.softmax(-1) @ v[b, :, :L].double()
    return out

@pytest.fixture(scope="module")
def ext():
    return load_ext(16)

@pytest.fixture(scope="module")
def dext():
    return load_decode()

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("N", [1, 31, 33, 127, 129, 500, 2048])
def test_prefill(ext, dtype, causal, N):
    torch.manual_seed(0)
    q, k, v = (torch.randn(3, 4, N, 64, device="cuda", dtype=dtype) for _ in range(3))
    lens = [N, max(1, N // 2), 0]
    got = ext.forward(q, k, v, torch.tensor(lens, dtype=torch.int32), causal)
    assert got.dtype == dtype and torch.isfinite(got).all()
    assert (got.double() - ref_prefill(q, k, v, lens, causal)).abs().max().item() < TOL[dtype]

@pytest.mark.parametrize("dtype", DTYPES)
def test_fp32_path_unchanged(ext, dtype):
    """Mixed-precision result is close to the FP32 result on the same rounded inputs."""
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 8, 1024, 64, device="cuda", dtype=dtype) for _ in range(3))
    L = torch.tensor([1024], dtype=torch.int32)
    a = ext.forward(q, k, v, L, True).float()
    b = ext.forward(q.float(), k.float(), v.float(), L, True)
    assert (a - b).abs().max().item() < TOL[dtype]

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("H,Hkv", [(8, 8), (8, 4), (8, 2), (8, 1), (32, 8)])
@pytest.mark.parametrize("N,chunk", [(37, 16), (1000, 300), (4096, 512)])
def test_decode_gqa(dext, dtype, H, Hkv, N, chunk):
    torch.manual_seed(2)
    B = 2
    q = torch.randn(B, H, 1, 64, device="cuda", dtype=dtype)
    k, v = (torch.randn(B, Hkv, N, 64, device="cuda", dtype=dtype) for _ in range(2))
    lens = torch.tensor([N, max(1, N // 2)], dtype=torch.int32)
    got = dext.decode(q, k, v, lens, chunk)
    g = H // Hkv
    kk, vv = k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
    want = torch.zeros_like(q, dtype=torch.float64)
    for b in range(B):
        L = int(lens[b])
        want[b] = ((q[b].double() @ kk[b, :, :L].double().transpose(-1, -2) / 8.0).softmax(-1) @ vv[b, :, :L].double())
    assert got.dtype == dtype and torch.isfinite(got).all()
    assert (got.double() - want).abs().max().item() < TOL[dtype]

@pytest.mark.parametrize("dtype", DTYPES)
def test_decode_empty_cache(dext, dtype):
    q = torch.randn(1, 2, 1, 64, device="cuda", dtype=dtype)
    k, v = (torch.randn(1, 2, 128, 64, device="cuda", dtype=dtype) for _ in range(2))
    got = dext.decode(q, k, v, torch.tensor([0], dtype=torch.int32), 64)
    assert (got == 0).all()

def test_mixed_input_dtypes_rejected(ext):
    q = torch.randn(1, 1, 16, 64, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        ext.forward(q, q.float(), q.float(), torch.tensor([16], dtype=torch.int32), False)
