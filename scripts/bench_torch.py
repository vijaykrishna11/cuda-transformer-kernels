"""Times our kernels next to the PyTorch operator that does the same job.

    python scripts/bench_torch.py --out results/torch_bench.csv [--quick]

Each figure is the median of --iters runs timed with CUDA events after warmup.
PyTorch's FP32 matmul calls cuBLAS; TF32 is switched off so both sides do true FP32.
"""
import argparse
import csv
import statistics
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from torch_ext.ctk_ext import load  # noqa: E402


def time_ms(fn, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/torch_bench.csv")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctk = load()
    dev = torch.cuda.get_device_name(0)
    rows = []

    def record(op, impl, shape, fn, flop=0.0, nbytes=0.0):
        ms = time_ms(fn, args.iters, args.warmup)
        row = {
            "device": dev, "op": op, "impl": impl, "shape": shape, "ms": round(ms, 5),
            "gflops": round(flop / (ms * 1e-3) / 1e9, 2) if flop else "",
            "gbps": round(nbytes / (ms * 1e-3) / 1e9, 2) if nbytes else "",
        }
        rows.append(row)
        print(f"{op:10s} {impl:22s} {shape:22s} {ms:10.4f} ms  {row['gflops']} GFLOP/s  {row['gbps']} GB/s",
              flush=True)

    # GEMM
    for n in [1024] if args.quick else [1024, 2048, 4096]:
        a, b = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
        flop, nbytes = 2.0 * n**3, 4.0 * 3 * n * n
        shape = f"{n}x{n}x{n}"
        record("sgemm", "torch.matmul", shape, lambda: a @ b, flop, nbytes)
        for algo in ["naive", "smem_tiled", "reg_tiled_2d", "vectorized"]:
            record("sgemm", f"ctk.{algo}", shape, lambda algo=algo: ctk.sgemm(a, b, algo), flop, nbytes)
        ah, bh = a.half(), b.half()
        record("hgemm", "torch.matmul_fp16", shape, lambda: ah @ bh, flop, 4.0 * n * n + 2.0 * n * n)
        record("hgemm", "ctk.wmma", shape, lambda: ctk.hgemm_wmma(ah, bh), flop, 4.0 * n * n + 4.0 * n * n)
        del a, b, ah, bh

    # softmax
    for r, c in [(1024, 1024)] if args.quick else [(4096, 1024), (8192, 2048), (4096, 8192)]:
        x = torch.randn(r, c, device="cuda") * 3
        nbytes = 2.0 * r * c * 4
        shape = f"{r}x{c}"
        record("softmax", "torch.softmax", shape, lambda: torch.softmax(x, -1), 0, nbytes)
        for algo in ["naive", "block_reduce", "online"]:
            record("softmax", f"ctk.{algo}", shape, lambda algo=algo: ctk.softmax(x, algo), 0, nbytes)

    # layernorm
    for r, c in [(1024, 768)] if args.quick else [(8192, 768), (8192, 1024), (16384, 2048)]:
        x = torch.randn(r, c, device="cuda")
        g, b = torch.randn(c, device="cuda"), torch.randn(c, device="cuda")
        nbytes = 2.0 * r * c * 4
        shape = f"{r}x{c}"
        record("layernorm", "F.layer_norm", shape, lambda: F.layer_norm(x, (c,), g, b, 1e-5), 0, nbytes)
        for algo in ["naive", "block_reduce", "warp_registers"]:
            record("layernorm", f"ctk.{algo}", shape, lambda algo=algo: ctk.layernorm(x, g, b, 1e-5, algo), 0, nbytes)

    # attention: batch 4, 8 heads, head dim 64
    for n in [512] if args.quick else [512, 1024, 2048]:
        q, k, v = (torch.randn(4, 8, n, 64, device="cuda") for _ in range(3))
        for causal in (False, True):
            flop = 4.0 * 32 * n * n * 64 * (0.5 if causal else 1.0)
            nbytes = 4.0 * 4 * 32 * n * 64
            shape = f"32x{n}x64" + ("_causal" if causal else "")
            record("attention", "F.sdpa", shape,
                   lambda causal=causal: F.scaled_dot_product_attention(q, k, v, is_causal=causal), flop, nbytes)
            for algo in ["naive", "flash"]:
                record("attention", f"ctk.{algo}", shape,
                       lambda algo=algo, causal=causal: ctk.attention(q, k, v, causal, algo), flop, nbytes)
        del q, k, v

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
