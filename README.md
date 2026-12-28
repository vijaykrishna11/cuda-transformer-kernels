<!-- Portfolio visual header: insert at top of README.md, above existing title. Keep existing content below. -->
![CUDA Transformer Kernels](docs/assets/banner.svg)

# CUDA Transformer Kernels

Hand-written CUDA C++ kernels for the core math of a transformer layer, each built up step by step from a simple version to a tuned one, checked for correctness against PyTorch and timed against cuBLAS and PyTorch.

| Op | Versions in this repo | Main ideas |
|---|---|---|
| **GEMM (FP32)** | naive → shared-memory tiling → 2-D register tiling → vectorized | data reuse through shared memory and registers, 128-bit loads, transposed A tile |
| **GEMM (FP16 → FP32)** | WMMA tensor cores | 8 warps per 128×128 tile, padded shared-memory tiles, FP32 accumulation |
| **Softmax** | one thread per row → block reduction → single-pass online softmax | warp shuffles, online max/sum merge, float4 loads |
| **LayerNorm** | one thread per row → block reduction → one warp per row in registers | read the row from DRAM once, no shared memory |
| **Attention** | naive (3 kernels, N×N scores in DRAM) → fused FlashAttention-style kernel | tiling over keys, online softmax, causal tile skipping |

Everything is plain CUDA C++ with no libraries inside the kernels. cuBLAS and PyTorch are used only as references.

## Results

All numbers in this section are written by `scripts/report.py` from the CSV files of a real run (`results/`). None are typed by hand. To reproduce, run the Colab notebook (below).

<!-- RESULTS:device -->
|  |  |
|---|---|
| GPU | Tesla T4 (compute capability 7.5, 40 SMs, 14.6 GiB) |
| Max SM clock | 1,590 MHz |
| Peak FP32 (computed) | 8,141 GFLOP/s |
| Peak FP16 tensor (computed) | 65,126 GFLOP/s |
| Driver / PyTorch / CUDA | 580.82.07 / 2.14.1+cu130 / 13.0 |
| Measured copy bandwidth | 229.5 GB/s (float4 copy kernel), 238.8 GB/s (cudaMemcpy) |
| Report generated | 2026-12-18 19:46 UTC |
<!-- /RESULTS:device -->

**Correctness.** Every kernel is compared with a float64 reference (PyTorch on the GPU, or a CPU reference in `build/bench`).

<!-- RESULTS:tests -->
`pytest tests/test_kernels.py`: 75 passed in 44.47s
<!-- /RESULTS:tests -->

### FP32 GEMM vs cuBLAS

<!-- RESULTS:gemm -->
| Kernel | 1024³ GFLOP/s (% of cuBLAS) | 2048³ GFLOP/s (% of cuBLAS) | 4096³ GFLOP/s (% of cuBLAS) | Check at largest size |
|---|---|---|---|---|
| `naive` | 575 (9%) | 460 (9%) | 440 (11%) | pass (0.0e+00) |
| `smem_tiled` | 855 (14%) | 899 (18%) | 864 (22%) | pass (0.0e+00) |
| `reg_tiled_2d` | 3,238 (52%) | 3,519 (70%) | 3,371 (85%) | pass (0.0e+00) |
| `vectorized` | 3,579 (58%) | 3,767 (74%) | 3,524 (89%) | pass (0.0e+00) |
| cuBLAS `cublasSgemm` | 6,205 | 5,060 | 3,963 | baseline |
<!-- /RESULTS:gemm -->

### FP16 GEMM on tensor cores (WMMA) vs cuBLAS

<!-- RESULTS:hgemm -->
| Kernel | 1024³ TFLOP/s | 2048³ TFLOP/s | 4096³ TFLOP/s | Check at largest size |
|---|---|---|---|---|
| `wmma` (ours) | 20.95 | 19.23 | 13.91 | pass (0.0e+00) |
| cuBLAS `cublasGemmEx` FP16 | 32.03 | 40.92 | 21.42 | baseline |
<!-- /RESULTS:hgemm -->

An error of exactly 0 means our output and cuBLAS's were bit-identical at that size. The PyTorch tests (`tests/test_kernels.py`) also check every GEMM against a float64 result, so correctness does not rest on the cuBLAS comparison alone.

### Softmax (memory-bound: compared with the GPU's measured copy bandwidth)

<!-- RESULTS:softmax -->
| Kernel | 4096x1024 GB/s (% of copy) | 8192x2048 GB/s (% of copy) | 4096x8192 GB/s (% of copy) | Check |
|---|---|---|---|---|
| `naive` | 43 (19%) | 39 (17%) | 18 (8%) | pass (2.7e-05) |
| `block_reduce` | 220 (96%) | 228 (99%) | 121 (53%) | pass (3.0e-07) |
| `online` | 231 (101%) | 228 (99%) | 162 (71%) | pass (2.4e-07) |
<!-- /RESULTS:softmax -->

### LayerNorm

<!-- RESULTS:layernorm -->
| Kernel | 8192x768 GB/s (% of copy) | 8192x1024 GB/s (% of copy) | 16384x2048 GB/s (% of copy) | Check |
|---|---|---|---|---|
| `naive` | 39 (17%) | 42 (18%) | 34 (15%) | pass (6.4e-07) |
| `block_reduce` | 231 (101%) | 228 (100%) | 223 (97%) | pass (1.4e-07) |
| `warp_registers` | 221 (97%) | 221 (96%) | 226 (99%) | pass (1.4e-07) |
<!-- /RESULTS:layernorm -->

### Attention: fused vs naive (batch × heads = 32, head dim 64)

<!-- RESULTS:attention -->
| Shape (BH x N x D) | naive ms | flash ms | speed-up | flash GFLOP/s | flash vs naive |
|---|---|---|---|---|---|
| 32x512x64 | 11.235 | 1.302 | 8.6x | 1,649 | pass (9.1e-07) |
| 32x512x64, causal | 11.277 | 0.795 | 14.2x | 1,350 | pass (2.6e-07) |
| 32x1024x64 | 45.904 | 5.845 | 7.9x | 1,470 | pass (1.8e-06) |
| 32x1024x64, causal | 45.787 | 3.131 | 14.6x | 1,372 | pass (2.0e-07) |
| 32x2048x64 | 194.698 | 22.937 | 8.5x | 1,498 | pass (2.3e-06) |
| 32x2048x64, causal | 194.572 | 12.259 | 15.9x | 1,401 | pass (2.5e-07) |

Against a float64 CPU reference (2 x 128 x 64): naive pass (6.9e-07), flash pass (7.6e-07), naive causal pass (1.5e-07), flash causal pass (2.0e-07)
<!-- /RESULTS:attention -->

### Against PyTorch's own operators

<!-- RESULTS:torch -->
| Op | Shape | Our best (ms) | PyTorch (ms) | PyTorch time / ours |
|---|---|---|---|---|
| sgemm | 1024x1024x1024 | `vectorized` 0.695 | `torch.matmul` 0.609 | 0.88x |
| hgemm | 1024x1024x1024 | `wmma` 0.122 | `torch.matmul_fp16` 0.103 | 0.84x |
| sgemm | 2048x2048x2048 | `vectorized` 4.876 | `torch.matmul` 4.051 | 0.83x |
| hgemm | 2048x2048x2048 | `wmma` 1.057 | `torch.matmul_fp16` 0.562 | 0.53x |
| sgemm | 4096x4096x4096 | `vectorized` 40.872 | `torch.matmul` 36.928 | 0.90x |
| hgemm | 4096x4096x4096 | `wmma` 10.568 | `torch.matmul_fp16` 7.139 | 0.68x |
| softmax | 4096x1024 | `online` 0.149 | `torch.softmax` 0.170 | 1.14x |
| softmax | 8192x2048 | `online` 0.602 | `torch.softmax` 0.642 | 1.07x |
| softmax | 4096x8192 | `online` 1.638 | `torch.softmax` 1.122 | 0.69x |
| layernorm | 8192x768 | `block_reduce` 0.233 | `F.layer_norm` 0.233 | 1.00x |
| layernorm | 8192x1024 | `warp_registers` 0.309 | `F.layer_norm` 0.320 | 1.04x |
| layernorm | 16384x2048 | `warp_registers` 1.192 | `F.layer_norm` 1.539 | 1.29x |
| attention | 32x512x64 | `flash` 1.424 | `F.sdpa` 0.772 | 0.54x |
| attention | 32x512x64, causal | `flash` 0.830 | `F.sdpa` 0.524 | 0.63x |
| attention | 32x1024x64 | `flash` 6.063 | `F.sdpa` 3.201 | 0.53x |
| attention | 32x1024x64, causal | `flash` 3.400 | `F.sdpa` 1.535 | 0.45x |
| attention | 32x2048x64 | `flash` 23.863 | `F.sdpa` 12.340 | 0.52x |
| attention | 32x2048x64, causal | `flash` 12.780 | `F.sdpa` 6.758 | 0.53x |

A value above 1.00x means our kernel was faster on this run.
<!-- /RESULTS:torch -->

### Charts

<!-- RESULTS:charts -->
![FP32 GEMM throughput](results/gemm_gflops.png)

![Softmax and LayerNorm bandwidth](results/bandwidth.png)

![Attention time vs sequence length](results/attention.png)

![Roofline](results/roofline.png)
<!-- /RESULTS:charts -->

## Profiling with Nsight Compute

`scripts/profile_ncu.sh` profiles one launch of each kernel and records time, SM and memory throughput (as % of peak), achieved occupancy, registers per thread, shared-memory bank conflicts and DRAM traffic. When DRAM bytes are available, the roofline chart uses them, so each kernel's arithmetic intensity is the one it actually achieved, not the theoretical minimum.

<!-- RESULTS:ncu -->
| Kernel | Time (µs) | SM throughput % | Memory throughput % | Achieved occupancy % | Registers/thread | Smem bank conflicts ld / st | DRAM MB |
|---|---|---|---|---|---|---|---|
| `attention_flash` | 3,455.4 | 89.0 | 89.0 | 34.9 | 154 | 2,633 / 1,462,218 | 25.2 |
| `hgemm_wmma` | 1,685.3 | 43.4 | 36.7 | 47.1 | 122 | 0 / 1,366,451 | 87.4 |
| `layernorm_block_reduce` | 356.8 | 54.9 | 54.9 | 93.6 | 19 | 0 / 0 | 57.3 |
| `layernorm_warp_registers` | 214.5 | 12.6 | 84.0 | 87.4 | 63 | 0 / 0 | 56.6 |
| `sgemm_naive` | 57,119.0 | 80.4 | 80.4 | 99.6 | 52 | 0 / 0 | 6,489.8 |
| `sgemm_reg_tiled_2d` | 9,869.7 | 58.4 | 42.9 | 47.0 | 127 | 33,554,432 / 0 | 228.1 |
| `sgemm_smem_tiled` | 41,959.6 | 75.3 | 75.3 | 100.0 | 42 | 0 / 0 | 1,667.7 |
| `sgemm_vectorized` | 9,613.6 | 59.8 | 45.1 | 47.1 | 119 | 33,554,432 / 2,097,152 | 210.5 |
| `softmax_block_reduce` | 227.5 | 41.1 | 52.2 | 92.7 | 16 | 0 / 0 | 37.2 |
| `softmax_online` | 180.9 | 62.7 | 63.4 | 93.0 | 20 | 0 / 0 | 36.6 |
<!-- /RESULTS:ncu -->

Nsight Compute locks the GPU clocks to base while it profiles, so the times in this table are longer than the benchmark times above. Byte counts and bank conflicts do not depend on the clock. The roofline chart therefore takes each kernel's arithmetic intensity from these DRAM bytes and its GFLOP/s from the timed benchmark.

**What each GEMM step changed on the T4 (2048³, from the table above):**

1. **naive**: every FMA needs two global loads. DRAM traffic was about 6.5 GB, over 100 times the 50 MB minimum, because the same rows of A and columns of B are fetched by many blocks. Memory throughput sits near 80% of peak while the FMA units mostly wait.
2. **smem_tiled**: each value loaded from DRAM is reused 32 times from shared memory. DRAM traffic fell about 4x, to 1.7 GB, but the kernel is now limited by shared-memory loads (two per FMA), so it only doubles the speed.
3. **reg_tiled_2d**: each thread keeps an 8×8 block of C in registers and loads 16 values from shared memory per 64 FMAs. DRAM traffic fell to 0.23 GB and speed rose about 4x. Registers per thread went to 127 and achieved occupancy to 47%, which is fine because each thread has far more independent work.
4. **vectorized**: float4 global loads and stores and a transposed A tile, so the per-k reads of A from shared memory are 128-bit too. It is about 7% faster than reg_tiled_2d.

**What the profile says to fix next.** Both register-tiled GEMMs show 33.5 million shared-memory load bank conflicts. In the inner loop the 16 column-threads of a warp read B at a stride of 8 floats, so four of them land on each bank, and the two A rows a warp reads are 64 floats apart, which is the same bank too. Giving each thread interleaved columns (thread t reads columns t, t+16, ...) or swizzling the B tile should remove most of them. The WMMA kernel and the fused attention kernel both show shared-memory store conflicts, from how their tiles are written into shared memory.

For the memory-bound kernels (softmax, LayerNorm), the target is the copy bandwidth measured on the same GPU. The best versions reach 96–101% of it at the first two sizes. The online softmax reads its input twice instead of three times; the warp-per-row LayerNorm reads it once and was the fastest at 16384×2048, 29% faster than PyTorch's `F.layer_norm` there. At 4096×8192 softmax drops to 53% (block_reduce) and 71% (online) of copy bandwidth. Each row is then 32 KB, so the rows in flight most likely no longer fit in the T4's 4 MB L2 cache and the second and third reads of a row go back to DRAM. That would make the three-read kernel move twice the minimum bytes and the two-read kernel 1.5 times, which matches the two percentages.

The fused attention kernel never writes the N×N score matrix, so its DRAM traffic grows with N·D instead of N²: 25 MB for 32×512×64, against the 34 MB that the N×N FP32 score matrices of the 32 heads would take on their own. It runs 8–16x faster than the naive kernel. It is FP32 on CUDA cores, so it is bounded by the FP32 roof, and at about 1.5 TFLOP/s it is about half the speed of PyTorch's SDPA on this GPU. 154 registers per thread hold achieved occupancy to 35%; splitting the per-thread output accumulator or moving the two matrix products to tensor cores (FP16 WMMA) are the next steps.

## How to run

### On Google Colab (free T4 GPU)

Open `notebooks/colab_run.ipynb` in Colab, pick **Runtime → Change runtime type → T4 GPU**, and run all cells. The notebook:

1. gets this repo (clone if it is public, or upload a ZIP of it),
2. builds `build/bench` with `nvcc`,
3. runs the CPU logic checks, the standalone benchmark, the PyTorch tests and the PyTorch comparison,
4. profiles with Nsight Compute where the runtime allows it,
5. writes the charts and fills in the Results section of this README,
6. zips `results/` and `README.md` for download.

### On any machine with an NVIDIA GPU

```bash
make                                   # build/bench, for the GPU in this machine
./build/bench --csv results/bench.csv  # all ops; --op gemm|hgemm|softmax|layernorm|attention|bandwidth
pip install torch pytest matplotlib
pytest -q tests/test_kernels.py        # builds the PyTorch extension on first use
python scripts/device_info.py
python scripts/bench_torch.py
bash scripts/profile_ncu.sh            # optional, needs Nsight Compute
python scripts/report.py               # charts + README tables
```

### Without a GPU

```bash
make emu-test
```

`tests/emu/emu.h` is a small CPU emulation of the CUDA execution model: each thread block runs as real threads, `__syncthreads()` is a barrier, warp shuffles go through a per-warp exchange, and WMMA fragments are emulated. It runs every kernel and host launcher in this repo against a CPU reference. It checks indexing, tiling and synchronisation logic only; it says nothing about speed.

## Using the kernels from PyTorch

```python
from torch_ext.ctk_ext import load
ctk = load()                                    # compiles once, then cached
c = ctk.sgemm(a, b, "vectorized")               # a, b: float32 CUDA tensors
y = ctk.softmax(x, "online")
y = ctk.layernorm(x, gamma, beta, 1e-5, "warp_registers")
o = ctk.attention(q, k, v, causal=True, algo="flash")  # [B, H, N, 64]
```

## Repository layout

```
include/ctk/        kernels (*.cuh) and the host API (ctk.h)
src/                host launchers: shape checks, grid/block sizes
bench/bench.cu      standalone benchmark + correctness checks (cuBLAS, CPU reference)
torch_ext/          PyTorch C++ extension binding and loader
tests/              pytest suite against PyTorch; emu/ CPU emulator and its test
scripts/            PyTorch comparison, device info, Nsight Compute, report generation
notebooks/          Colab notebook that runs everything
docs/kernels.md     design notes for each kernel
results/            filled by a run
```

## Limits

- The tiled GEMM kernels need M and N to be multiples of 128 and K a multiple of 8 (32 for WMMA); the naive and shared-memory versions take any shape.
- The fused attention kernel is the forward pass only, FP32, head dim 64 and sequence length a multiple of 32. It does not use tensor cores.
- Tile sizes were chosen for Turing (T4) and not auto-tuned for other GPUs.

## References

- S. Boehm, *How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance* (2022), the step-by-step SGEMM structure followed here.
- T. Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022).
- M. Milakov and N. Gimelshein, *Online normalizer calculation for softmax* (2018).
- NVIDIA, *CUDA C++ Programming Guide* and *Nsight Compute Kernel Profiling Guide*.

## License

MIT
