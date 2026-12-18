"""GPU tests for the tensor-core (WMMA) prefill kernel. Reference: FP64 attention on the same rounded inputs.
The tolerance is looser than for the scalar kernel because P is rounded to FP16/BF16 before the P x V multiply."""
import pytest
torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
    pytest.skip("needs a GPU with compute capability 8.0+", allow_module_level=True)
from bindings.loader import load_tc

TOL = {torch.float16: 5e-3, torch.bfloat16: 3e-2}

def ref(q, k, v, lens, causal):
    out = torch.zeros_like(q, dtype=torch.float64)
    for b, L in enumerate(lens):
        if L:
            s = q[b, :, :L].double() @ k[b, :, :L].double().transpose(-1, -2) / 8.0
            if causal:
                s = s.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), 1), float("-inf"))
            out[b, :, :L] = s.softmax(-1) @ v[b, :, :L].double()
    return out

@pytest.fixture(scope="module")
def tc():
    return load_tc()

@pytest.mark.parametrize("dtype", list(TOL))
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("N", [1, 16, 31, 64, 65, 127, 500, 2048])
def test_matches_reference(tc, dtype, causal, N):
    torch.manual_seed(0)
    q, k, v = (torch.randn(3, 4, N, 64, device="cuda", dtype=dtype) for _ in range(3))
    lens = [N, max(1, N // 2), 0]
    got = tc.forward(q, k, v, torch.tensor(lens, dtype=torch.int32), causal)
    assert got.shape == q.shape and got.dtype == dtype and torch.isfinite(got).all()
    assert (got.double() - ref(q, k, v, lens, causal)).abs().max().item() < TOL[dtype]

@pytest.mark.parametrize("dtype", list(TOL))
def test_close_to_scalar_kernel(tc, dtype):
    from bindings.loader import load_ext
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 8, 1024, 64, device="cuda", dtype=dtype) for _ in range(3))
    L = torch.tensor([1024], dtype=torch.int32)
    a = tc.forward(q, k, v, L, True).float()
    b = load_ext(16).forward(q, k, v, L, True).float()
    assert (a - b).abs().max().item() < TOL[dtype]

def test_fp32_rejected(tc):
    q = torch.randn(1, 1, 64, 64, device="cuda")
    with pytest.raises(RuntimeError):
        tc.forward(q, q, q, torch.tensor([64], dtype=torch.int32), False)
