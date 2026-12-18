"""GPU tests for the paged KV cache. The paged result must match the contiguous decode kernel on the same data,
with blocks scattered in random order in the pool."""
import pytest
torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)
from bindings.loader import load_decode, load_paged
from bindings.paged import PagedKVCache

TOL = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}

@pytest.fixture(scope="module")
def dext():
    return load_decode()

@pytest.fixture(scope="module")
def pext():
    return load_paged()

def build(B, Hkv, lens, bs, dtype, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    Nmax = max(lens)
    k = torch.randn(B, Hkv, Nmax, 64, generator=g).to(dtype).cuda()
    v = torch.randn(B, Hkv, Nmax, 64, generator=g).to(dtype).cuda()
    nblk = sum(-(-L // bs) for L in lens)
    perm = torch.randperm(nblk + 5, generator=g).tolist()      # scattered, with spare blocks
    pool = nblk + 5
    kp = torch.zeros(pool, Hkv, bs, 64, dtype=dtype, device="cuda"); vp = torch.zeros_like(kp)
    maxb = max(-(-L // bs) for L in lens)
    table = torch.zeros(B, maxb, dtype=torch.int32)
    it = iter(perm)
    for b, L in enumerate(lens):
        for j in range(-(-L // bs)):
            blk = next(it); table[b, j] = blk
            n = min(bs, L - j * bs)
            kp[blk, :, :n] = k[b, :, j * bs:j * bs + n]; vp[blk, :, :n] = v[b, :, j * bs:j * bs + n]
    return k, v, kp, vp, table.cuda()

@pytest.mark.parametrize("dtype", list(TOL))
@pytest.mark.parametrize("H,Hkv", [(8, 8), (8, 2), (32, 8)])
@pytest.mark.parametrize("bs", [16, 64, 128])
@pytest.mark.parametrize("lens,chunk", [([100, 37, 1], 64), ([1000, 513, 64, 0], 256), ([4096, 1], 512)])
def test_matches_contiguous(dext, pext, dtype, H, Hkv, bs, lens, chunk):
    B = len(lens)
    k, v, kp, vp, table = build(B, Hkv, lens, bs, dtype, seed=3)
    q = torch.randn(B, H, 1, 64, device="cuda", dtype=dtype)
    L = torch.tensor(lens, dtype=torch.int32)
    want = dext.decode(q, k, v, L, chunk)
    got = pext.decode_paged(q, kp, vp, table, L, chunk)
    assert got.dtype == dtype and torch.isfinite(got).all()
    assert (got.double() - want.double()).abs().max().item() < TOL[dtype]

def test_empty_sequence_is_zero(pext):
    kp = torch.randn(4, 2, 16, 64, device="cuda", dtype=torch.float16); vp = torch.randn_like(kp)
    q = torch.randn(1, 2, 1, 64, device="cuda", dtype=torch.float16)
    out = pext.decode_paged(q, kp, vp, torch.zeros(1, 1, dtype=torch.int32, device="cuda"),
                            torch.tensor([0], dtype=torch.int32), 64)
    assert (out == 0).all()

def test_bad_table_entry_rejected(pext):
    kp = torch.randn(2, 1, 16, 64, device="cuda", dtype=torch.float16); vp = torch.randn_like(kp)
    q = torch.randn(1, 1, 1, 64, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        pext.decode_paged(q, kp, vp, torch.tensor([[5]], dtype=torch.int32, device="cuda"),
                          torch.tensor([10], dtype=torch.int32), 64)

def test_cache_append_free_reuse(dext):
    """PagedKVCache: appending in pieces, freeing and reusing blocks gives the same answer as a contiguous cache."""
    torch.manual_seed(0)
    dt, Hkv, H = torch.float16, 2, 8
    cache = PagedKVCache(num_blocks=12, n_kv_heads=Hkv, block_size=16, dtype=dt)
    a, b = cache.new_sequence(), cache.new_sequence()
    ka, va = (torch.randn(Hkv, 70, 64, device="cuda", dtype=dt) for _ in range(2))
    kb, vb = (torch.randn(Hkv, 33, 64, device="cuda", dtype=dt) for _ in range(2))
    for s in range(0, 70, 23): cache.append(a, ka[:, s:s + 23], va[:, s:s + 23])
    cache.append(b, kb, vb)
    cache.free_sequence(b)                                   # b's blocks return to the free list
    c = cache.new_sequence(); kc, vc = (torch.randn(Hkv, 40, 64, device="cuda", dtype=dt) for _ in range(2))
    cache.append(c, kc, vc)                                  # reuses b's blocks
    q = torch.randn(2, H, 1, 64, device="cuda", dtype=dt)
    got = cache.decode(q, [a, c], chunk=64)
    K = torch.zeros(2, Hkv, 70, 64, device="cuda", dtype=dt); V = torch.zeros_like(K)
    K[0], V[0] = ka, va; K[1, :, :40], V[1, :, :40] = kc, vc
    want = dext.decode(q, K, V, torch.tensor([70, 40], dtype=torch.int32), 64)
    assert (got.double() - want.double()).abs().max().item() < TOL[dt]
    assert cache.used_bytes() == (5 + 3) * Hkv * 16 * 64 * 2 * 2   # 70 tokens -> 5 blocks, 40 tokens -> 3 blocks
