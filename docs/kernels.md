# Kernel design notes

Shapes are row-major unless stated. "Block" means a CUDA thread block.

## FP32 GEMM, C = A·B (A is M×K, B is K×N)

| Step | Block | Work per thread | Shared memory | Why it is faster than the step before |
|---|---|---|---|---|
| `naive` | 32×8 | 1 output | none | baseline: 2 global loads per FMA; adjacent threads read adjacent columns of B, so loads of B coalesce |
| `smem_tiled` | 32×32 | 1 output | 2 × 32×32 floats | each value fetched from DRAM is reused 32 times from shared memory |
| `reg_tiled_2d` | 256 threads, 128×128 tile, BK = 8 | 8×8 outputs in registers | A 128×8, B 8×128 | per k step a thread reads 8 values of A and 8 of B and does 64 FMAs: 4× less shared-memory traffic per FMA |
| `vectorized` | same | same | A stored transposed (8×128) | float4 global loads and stores; the transposed A tile makes the per-k reads of A 128-bit as well |

Limits: the two tiled kernels need M, N multiples of 128 and K a multiple of 8. The launchers check this and throw before launching.

Known next steps (not done here): double-buffered shared memory with `cp.async` (Ampere and later), warp tiling to cut shared-memory bank conflicts on the transposed A store, and autotuning the tile sizes per GPU.

## FP16 GEMM on tensor cores (`hgemm_wmma`)

FP16 inputs, FP32 accumulate and output. A 128×128 block tile with BK = 32 is split across 8 warps as 2×4; each warp owns 64×32 of C as 4×2 WMMA 16×16×16 accumulator fragments. Shared-memory tiles are padded by 8 halves per row so `load_matrix_sync` does not hit the same banks on every row. Needs M, N multiples of 128 and K a multiple of 32, and compute capability 7.0 or newer.

## Softmax over the last dimension

- `naive`: one thread per row, three passes over the row (max, sum of exp, write). Rows are not coalesced across threads, and the sum is a serial FP32 loop, so its rounding error grows with the row length (on a T4 run it reached about 3e-5 relative at 8192 to 16384 columns, against about 2e-7 for the tree reductions). The checks allow 1e-4 for this kernel and 1e-5 for the others.
- `block_reduce`: one block of 256 threads per row; max and sum use warp shuffles, then one value per warp through shared memory.
- `online`: one block per row, one pass that keeps a running (max, sum) pair per thread and merges pairs with `d = d_a·exp(m_a − m) + d_b·exp(m_b − m)` (Milakov and Gimelshein, 2018). The input is read twice instead of three times. float4 loads when the row length is a multiple of 4 and pointers are 16-byte aligned. Safe in place (the attention launcher uses it that way).

Large inputs: subtracting the row max keeps `exp` in range; a test feeds a row with a value of 60.

## LayerNorm over the last dimension

- `naive`: one thread per row, mean then variance, three passes.
- `block_reduce`: one block per row, block-wide sum for the mean, then for the variance (two-pass, which is more accurate than E[x²] − E[x]²).
- `warp_registers`: one warp per row for rows up to 2048 floats that are a multiple of 128. Each lane keeps its slice of the row in registers (up to 16 float4), so the row is read from DRAM once and written once; both reductions are warp shuffles with no shared memory and no `__syncthreads`.

## Attention, O = softmax(Q·Kᵀ / √d) · V

`naive` runs three kernels: scores (B·H × N × N written to a workspace), the online softmax in place, then P·V. Memory and traffic grow with N².

`flash` is one kernel per (32-query tile, batch·head), 128 threads, head dim 64:

1. Each query row is handled by 4 threads; each keeps its 16-wide slice of the query row and of the output accumulator in registers.
2. Loop over key tiles of 32: load K (padded to avoid bank conflicts) and V into shared memory, compute the 32×32 score tile, update the running max and sum for each row, rescale the output accumulator, and add P·V.
3. With `causal=True`, key tiles entirely above the diagonal are skipped, so causal attention does about half the work.
4. Divide by the running sum at the end and write O once.

No N×N matrix ever reaches DRAM. FP32 on CUDA cores; the next step would be an FP16 tensor-core version (WMMA or `mma.sync`) of the two inner products.

## Testing without a GPU

`tests/emu/emu.h` maps CUDA keywords onto a CPU emulation: every thread of a block is an OS thread, `__syncthreads()` is a `std::barrier`, warp shuffles go through a per-warp exchange buffer with its own barrier, and WMMA fragments are emulated per warp. Blocks run one after another, so `__shared__` can be static storage. This runs the real kernel source and the real host launchers, which catches indexing, tiling, bounds and synchronisation mistakes. It cannot catch races that depend on real GPU timing, and it says nothing about speed.
