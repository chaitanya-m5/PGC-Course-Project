"""The check=False fast path of the decode kernels gives the same result as the checked path."""
import pytest
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
from bindings.loader import load_decode
from bindings.kvquant import quantize_kv, decode_int8

@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_decode_fast_path_matches(dtype):
    torch.manual_seed(0)
    ext = load_decode()
    q = torch.randn(2, 8, 1, 64, device="cuda", dtype=dtype)
    k, v = (torch.randn(2, 2, 1500, 64, device="cuda", dtype=dtype) for _ in range(2))
    L_cpu = torch.tensor([1500, 700], dtype=torch.int32)
    base = ext.decode(q, k, v, L_cpu, 256)                                   # default: checked, CPU lengths
    fast = ext.decode(q, k, v, L_cpu.cuda(), 256, False)                     # GPU lengths, no check
    assert torch.equal(base, fast)

def test_decode_checked_path_still_rejects_bad_lengths():
    ext = load_decode()
    q = torch.randn(1, 2, 1, 64, device="cuda")
    k = torch.randn(1, 2, 16, 64, device="cuda")
    with pytest.raises(RuntimeError):
        ext.decode(q, k, k, torch.tensor([99], dtype=torch.int32), 16)       # length beyond the cache
    with pytest.raises(RuntimeError):
        ext.decode(q, k, k, torch.tensor([99], dtype=torch.int32).cuda(), 16, True)

def test_int8_fast_path_matches():
    torch.manual_seed(1)
    q = torch.randn(1, 4, 1, 64, device="cuda", dtype=torch.float16)
    k, v = (torch.randn(1, 2, 900, 64, device="cuda", dtype=torch.float16) for _ in range(2))
    kq, ks = quantize_kv(k); vq, vs = quantize_kv(v)
    L = torch.tensor([900], dtype=torch.int32)
    assert torch.equal(decode_int8(q, kq, ks, vq, vs, L, 128), decode_int8(q, kq, ks, vq, vs, L.cuda(), 128, False))
