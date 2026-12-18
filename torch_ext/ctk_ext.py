"""Builds (once, cached by PyTorch) and loads the kernels as a PyTorch extension.

    from torch_ext.ctk_ext import load
    ctk = load()
    c = ctk.sgemm(a, b, "vectorized")
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_ext = None


def load(verbose: bool = False):
    global _ext
    if _ext is not None:
        return _ext
    from torch.utils.cpp_extension import load as _load

    sources = [
        ROOT / "torch_ext" / "binding.cpp",
        ROOT / "src" / "gemm.cu",
        ROOT / "src" / "norm.cu",
        ROOT / "src" / "attention.cu",
    ]
    _ext = _load(
        name="ctk_ext",
        sources=[str(s) for s in sources],
        extra_include_paths=[str(ROOT / "include")],
        extra_cflags=["-O3"],  # PyTorch picks the C++ standard it needs
        extra_cuda_cflags=["-O3", "-lineinfo"],
        build_directory=_build_dir(),
        verbose=verbose,
    )
    return _ext


def _build_dir() -> str:
    d = ROOT / "build" / "torch_ext"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


if __name__ == "__main__":
    ext = load(verbose=True)
    print("loaded", ext)
