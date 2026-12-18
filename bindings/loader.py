import os
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))

def load_ext(tile=32):
    """Compile (first time) and load the extension for one K/V tile size."""
    if tile not in (16, 32, 64):
        raise ValueError("tile must be 16, 32 or 64")
    return load(
        name=f"attn_ext_bc{tile}",
        sources=[os.path.join(HERE, "attn_ext.cpp"), os.path.join(HERE, "attn_kernel.cu")],
        extra_cuda_cflags=["-O3", f"-DATTN_BC={tile}"],
        verbose=True,
    )

def load_decode():
    """Compile (first time) and load the KV-cache decoding extension."""
    return load(
        name="attn_decode_ext",
        sources=[os.path.join(HERE, "decode_ext.cpp"), os.path.join(HERE, "decode_kernel.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=True,
    )

def load_tc():
    """Tensor-core (WMMA) prefill kernel; FP16 / BF16 only. Needs a GPU with compute capability 8.0 or newer."""
    return load(
        name="attn_tc_ext",
        sources=[os.path.join(HERE, "tc_ext.cpp"), os.path.join(HERE, "tc_kernel.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=True,
    )

def load_paged():
    """Paged KV-cache decoding extension."""
    return load(
        name="attn_paged_ext",
        sources=[os.path.join(HERE, "paged_ext.cpp"), os.path.join(HERE, "paged_kernel.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=True,
    )

def load_tc2():
    """Version-2 tensor-core prefill kernel: head dim 64/128, cp.async double buffering, returns the log-sum-exp."""
    return load(
        name="attn_tc2_ext",
        sources=[os.path.join(HERE, "tc2_ext.cpp"), os.path.join(HERE, "tc2_kernel.cu")],
        extra_cuda_cflags=["-O3"],
        verbose=True,
    )
