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
_Not run yet. Run `notebooks/colab_run.ipynb` on a GPU to fill this in._
<!-- /RESULTS:device -->

**Correctness.** Every kernel is compared with a float64 reference (PyTorch on the GPU, or a CPU reference in `build/bench`).

<!-- RESULTS:tests -->
_Not run yet._
<!-- /RESULTS:tests -->

### FP32 GEMM vs cuBLAS

<!-- RESULTS:gemm -->
_Not run yet._
<!-- /RESULTS:gemm -->

### FP16 GEMM on tensor cores (WMMA) vs cuBLAS

<!-- RESULTS:hgemm -->
_Not run yet._
<!-- /RESULTS:hgemm -->

### Softmax (memory-bound: compared with the GPU's measured copy bandwidth)

<!-- RESULTS:softmax -->
_Not run yet._
<!-- /RESULTS:softmax -->

### LayerNorm

<!-- RESULTS:layernorm -->
_Not run yet._
<!-- /RESULTS:layernorm -->

### Attention: fused vs naive (batch × heads = 32, head dim 64)

<!-- RESULTS:attention -->
_Not run yet._
<!-- /RESULTS:attention -->

### Against PyTorch's own operators

<!-- RESULTS:torch -->
_Not run yet._
<!-- /RESULTS:torch -->

### Charts

<!-- RESULTS:charts -->
_Charts appear here after a run._
<!-- /RESULTS:charts -->

## Profiling with Nsight Compute

`scripts/profile_ncu.sh` profiles one launch of each kernel and records time, SM and memory throughput (as % of peak), achieved occupancy, registers per thread, shared-memory bank conflicts and DRAM traffic. When DRAM bytes are available, the roofline chart uses them, so each kernel's arithmetic intensity is the one it actually achieved, not the theoretical minimum.

<!-- RESULTS:ncu -->
_Not run yet._
<!-- /RESULTS:ncu -->

**What each GEMM step changes, and the counter that should move:**

1. **naive**: every FMA needs two global loads. Expect high memory throughput, low SM throughput and DRAM traffic far above the 3·N²·4 bytes minimum, because the same rows of A and columns of B are fetched by many blocks.
2. **smem_tiled**: each value loaded from DRAM is reused 32 times from shared memory. DRAM traffic should fall sharply; the kernel becomes limited by shared-memory loads (two per FMA).
3. **reg_tiled_2d**: each thread keeps an 8×8 block of C in registers and loads 16 values from shared memory per 64 FMAs, so shared-memory traffic per FMA drops about 4×. Registers per thread rise to roughly 120; occupancy falls, and that is fine because there is far more instruction-level parallelism per thread.
4. **vectorized**: float4 global loads/stores and a transposed A tile, so the per-k reads of A from shared memory are 128-bit too. Fewer load instructions for the same bytes. The transposed store of A causes some shared-memory store bank conflicts, visible in the conflicts column; the next step would be to swizzle or pad that tile.

For the memory-bound kernels (softmax, LayerNorm), the target is the copy bandwidth measured on the same GPU, and the counter to watch is memory throughput %. The online softmax reads its input twice instead of three times; the warp-per-row LayerNorm reads it once.

The fused attention kernel never writes the N×N score matrix, so its DRAM traffic grows with N·D instead of N². It is FP32 on CUDA cores, so on a T4 it is bounded by the FP32 roof, and the full Nsight report (`attention_flash_full.ncu-rep`, in the notebook's download) shows whether shared-memory loads or FMA issue limit it.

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
