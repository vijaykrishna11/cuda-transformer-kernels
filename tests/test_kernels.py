"""Correctness tests against PyTorch. Needs a CUDA GPU.

    pytest -q tests/test_kernels.py

References are computed in float64 on the GPU so the comparison measures our
kernels' error, not PyTorch's.
"""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from torch_ext.ctk_ext import load  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.fixture(scope="session")
def ctk():
    return load()


def rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    out = out.double()
    ref = ref.double()
    assert torch.isfinite(out).all(), "non-finite values in output"
    return ((out - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


def randn(*shape, dtype=torch.float32, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", dtype=dtype, generator=g)


# --------------------------------------------------------------------------- GEMM
ANY_SHAPE = [(1, 1, 1), (37, 45, 29), (128, 64, 300), (513, 257, 129)]
TILED_SHAPE = [(128, 128, 8), (256, 384, 128), (1024, 512, 2048)]


@pytest.mark.parametrize("algo", ["naive", "smem_tiled"])
@pytest.mark.parametrize("mnk", ANY_SHAPE + TILED_SHAPE)
def test_sgemm_any_shape(ctk, algo, mnk):
    m, n, k = mnk
    a, b = randn(m, k, seed=1), randn(k, n, seed=2)
    assert rel_err(ctk.sgemm(a, b, algo), a.double() @ b.double()) < 1e-5


@pytest.mark.parametrize("algo", ["reg_tiled_2d", "vectorized"])
@pytest.mark.parametrize("mnk", TILED_SHAPE)
def test_sgemm_tiled(ctk, algo, mnk):
    m, n, k = mnk
    a, b = randn(m, k, seed=3), randn(k, n, seed=4)
    assert rel_err(ctk.sgemm(a, b, algo), a.double() @ b.double()) < 1e-5


@pytest.mark.parametrize("algo", ["reg_tiled_2d", "vectorized"])
def test_sgemm_rejects_bad_shape(ctk, algo):
    a, b = randn(100, 100), randn(100, 100)
    with pytest.raises((ValueError, RuntimeError)):
        ctk.sgemm(a, b, algo)


@pytest.mark.parametrize("mnk", [(128, 128, 32), (256, 512, 96), (1024, 1024, 1024)])
def test_hgemm_wmma(ctk, mnk):
    if torch.cuda.get_device_capability()[0] < 7:
        pytest.skip("tensor cores need sm_70+")
    m, n, k = mnk
    a, b = randn(m, k, dtype=torch.float16, seed=5), randn(k, n, dtype=torch.float16, seed=6)
    # Inputs are exactly representable in float64; only the FP32 accumulation differs.
    assert rel_err(ctk.hgemm_wmma(a, b), a.double() @ b.double()) < 1e-3


# --------------------------------------------------------------------------- softmax
@pytest.mark.parametrize("algo", ["naive", "block_reduce", "online"])
@pytest.mark.parametrize("shape", [(1, 1), (7, 3), (64, 1000), (256, 1024), (33, 4097), (8, 16384)])
def test_softmax(ctk, algo, shape):
    x = randn(*shape, seed=7) * 5
    out = ctk.softmax(x, algo)
    ref = torch.softmax(x.double(), dim=-1)
    # naive sums a row serially in FP32, so its error grows with row length (about 2e-5 at 16384)
    rtol = 1e-4 if algo == "naive" else 1e-5
    torch.testing.assert_close(out.double(), ref, rtol=rtol, atol=1e-7 if algo != "naive" else 1e-6)


def test_softmax_large_values(ctk):
    x = randn(16, 512, seed=8) * 50 + 1000  # would overflow without the max subtraction
    for algo in ["naive", "block_reduce", "online"]:
        torch.testing.assert_close(ctk.softmax(x, algo).double(), torch.softmax(x.double(), -1), rtol=1e-5, atol=1e-7)


# --------------------------------------------------------------------------- layernorm
@pytest.mark.parametrize("algo", ["naive", "block_reduce", "warp_registers"])
@pytest.mark.parametrize("shape", [(1, 128), (5, 384), (100, 768), (64, 1024), (13, 2048)])
def test_layernorm(ctk, algo, shape):
    rows, cols = shape
    x = randn(rows, cols, seed=9) * 3 + 2
    g, b = randn(cols, seed=10), randn(cols, seed=11)
    out = ctk.layernorm(x, g, b, 1e-5, algo)
    ref = F.layer_norm(x.double(), (cols,), g.double(), b.double(), 1e-5)
    torch.testing.assert_close(out.double(), ref, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("algo", ["naive", "block_reduce"])
def test_layernorm_odd_width(ctk, algo):
    x, g, b = randn(9, 77, seed=12), randn(77, seed=13), randn(77, seed=14)
    ref = F.layer_norm(x.double(), (77,), g.double(), b.double(), 1e-5)
    torch.testing.assert_close(ctk.layernorm(x, g, b, 1e-5, algo).double(), ref, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- attention
def ref_attention(q, k, v, causal):
    q, k, v = q.double(), k.double(), v.double()
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if causal:
        n = q.shape[-2]
        mask = torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1)
        s = s.masked_fill(mask, float("-inf"))
    return torch.softmax(s, dim=-1) @ v


@pytest.mark.parametrize("algo", ["naive", "flash"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("bhnd", [(1, 1, 32, 64), (2, 4, 128, 64), (1, 8, 1024, 64)])
def test_attention(ctk, algo, causal, bhnd):
    b, h, n, d = bhnd
    q, k, v = randn(b, h, n, d, seed=15), randn(b, h, n, d, seed=16), randn(b, h, n, d, seed=17)
    out = ctk.attention(q, k, v, causal, algo)
    torch.testing.assert_close(out.double(), ref_attention(q, k, v, causal), rtol=1e-4, atol=1e-5)


def test_attention_naive_any_shape(ctk):
    q, k, v = randn(2, 3, 50, 40, seed=18), randn(2, 3, 50, 40, seed=19), randn(2, 3, 50, 40, seed=20)
    out = ctk.attention(q, k, v, True, "naive")
    torch.testing.assert_close(out.double(), ref_attention(q, k, v, True), rtol=1e-4, atol=1e-5)


def test_flash_matches_pytorch_sdpa(ctk):
    q, k, v = randn(4, 8, 512, 64, seed=21), randn(4, 8, 512, 64, seed=22), randn(4, 8, 512, 64, seed=23)
    for causal in (False, True):
        ours = ctk.attention(q, k, v, causal, "flash")
        theirs = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        torch.testing.assert_close(ours, theirs, rtol=1e-3, atol=1e-4)
