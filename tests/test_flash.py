"""GPU tests for the v2 tensor-core kernel (head dim 64/128, cp.async) and the differentiable wrapper (backward)."""
import pytest
torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
    pytest.skip("needs a GPU with compute capability 8.0+", allow_module_level=True)
import torch.nn.functional as F
from bindings.loader import load_tc2
from bindings.flash import attention

TOL = {torch.float16: 5e-3, torch.bfloat16: 3e-2}
GTOL = {torch.float16: 3e-2, torch.bfloat16: 1e-1}     # gradients, relative to the largest reference entry

def ref(q, k, v, lens, causal):
    """FP64 attention with autograd; rows >= length are zero."""
    B, H, N, D = q.shape
    outs = []
    for b, L in enumerate(lens):
        if L == 0:
            outs.append(torch.zeros(H, N, D, dtype=torch.float64, device=q.device)); continue
        s = q[b, :, :L] @ k[b, :, :L].transpose(-1, -2) / D ** 0.5
        if causal:
            s = s.masked_fill(torch.triu(torch.ones(L, L, dtype=torch.bool, device=q.device), 1), float("-inf"))
        outs.append(F.pad(s.softmax(-1) @ v[b, :, :L], (0, 0, 0, N - L)))
    return torch.stack(outs)

@pytest.fixture(scope="module")
def ext():
    return load_tc2()

CASES = [(64, 0), (64, 32), (128, 0)]            # (head dim, tile)

@pytest.mark.parametrize("dtype", list(TOL))
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("D,tile", CASES)
@pytest.mark.parametrize("N", [1, 31, 64, 65, 127, 500, 2048])
def test_forward(ext, dtype, causal, D, tile, N):
    torch.manual_seed(0)
    q, k, v = (torch.randn(3, 4, N, D, device="cuda", dtype=dtype) for _ in range(3))
    lens = [N, max(1, N // 2), 0]
    out, lse = ext.forward_lse(q, k, v, torch.tensor(lens, dtype=torch.int32), causal, tile)
    assert out.shape == q.shape and lse.shape == (3, 4, N) and torch.isfinite(out).all()
    assert (out.double() - ref(q.double(), k.double(), v.double(), lens, causal)).abs().max().item() < TOL[dtype]
    assert torch.isinf(lse[2]).all()                                   # length 0 => no valid key

@pytest.mark.parametrize("D", [64, 128])
def test_lse_is_logsumexp(ext, D):
    torch.manual_seed(2)
    q, k, v = (torch.randn(1, 2, 256, D, device="cuda", dtype=torch.float16) for _ in range(3))
    _, lse = ext.forward_lse(q, k, v, torch.tensor([256], dtype=torch.int32), False, 0)
    want = torch.logsumexp(q.double() @ k.double().transpose(-1, -2) / D ** 0.5, -1)
    assert (lse.double() - want).abs().max().item() < 1e-3

def test_tiles_agree(ext):
    torch.manual_seed(3)
    q, k, v = (torch.randn(1, 4, 1024, 64, device="cuda", dtype=torch.float16) for _ in range(3))
    L = torch.tensor([1024], dtype=torch.int32)
    a, b = ext.forward(q, k, v, L, True, 64), ext.forward(q, k, v, L, True, 32)
    assert (a.float() - b.float()).abs().max().item() < 5e-3

def test_bad_arguments(ext):
    q = torch.randn(1, 1, 64, 96, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        ext.forward(q, q, q, torch.tensor([64], dtype=torch.int32), False, 0)          # head dim 96
    q = torch.randn(1, 1, 64, 64, device="cuda")
    with pytest.raises(RuntimeError):
        ext.forward(q, q, q, torch.tensor([64], dtype=torch.int32), False, 0)          # fp32
    q = torch.randn(1, 1, 64, 128, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        ext.forward(q, q, q, torch.tensor([64], dtype=torch.int32), False, 64)         # tile 64 not offered for D=128

@pytest.mark.parametrize("dtype", list(GTOL))
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("N", [64, 100, 300])
def test_backward(dtype, causal, D, N):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, N, D, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3))
    lens = [N, max(1, N // 2 + 1)]
    w = torch.randn(2, 3, N, D, device="cuda", dtype=dtype)
    out = attention(q, k, v, torch.tensor(lens, dtype=torch.int32), causal)
    (out * w).float().sum().backward()
    q2, k2, v2 = (x.detach().double().requires_grad_() for x in (q, k, v))
    (ref(q2, k2, v2, lens, causal) * w.double()).sum().backward()
    for got, want in ((q.grad, q2.grad), (k.grad, k2.grad), (v.grad, v2.grad)):
        assert got.dtype == dtype and torch.isfinite(got).all()
        assert (got.double() - want).abs().max().item() / want.abs().max().item() < GTOL[dtype]

def test_training_step_reduces_loss():
    """Normalised gradient descent on FP32 master copies (FP16 weights would swallow tiny updates)."""
    torch.manual_seed(0)
    ps = [torch.randn(1, 2, 128, 64, device="cuda", requires_grad=True) for _ in range(3)]
    target = torch.randn(1, 2, 128, 64, device="cuda")
    losses = []
    for _ in range(4):
        for x in ps: x.grad = None
        q, k, v = (x.half() for x in ps)
        loss = ((attention(q, k, v, causal=True).float() - target) ** 2).sum()
        loss.backward(); losses.append(loss.item())
        gnorm = torch.sqrt(sum((x.grad.float() ** 2).sum() for x in ps))
        assert torch.isfinite(gnorm) and gnorm > 0
        with torch.no_grad():
            for x in ps: x -= 0.05 * x.grad / gnorm
    assert losses[-1] < losses[0]
