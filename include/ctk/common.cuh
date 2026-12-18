// common.cuh - shared helpers: error checks, launch macro, warp/block reductions.
#pragma once

#ifdef CTK_EMULATE
#include "../../tests/emu/emu.h"
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#endif

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#define CTK_REQUIRE(cond, msg)                                                       \
  do {                                                                               \
    if (!(cond)) throw std::invalid_argument(std::string("ctk: ") + (msg));          \
  } while (0)

#define CUDA_CHECK(expr)                                                             \
  do {                                                                               \
    cudaError_t err__ = (expr);                                                      \
    if (err__ != cudaSuccess)                                                        \
      throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__) + \
                               " at " + __FILE__ + ":" + std::to_string(__LINE__));  \
  } while (0)

// Launch through a function pointer so templated kernels need no extra parentheses.
#ifdef CTK_EMULATE
#define CTK_LAUNCH(kernel, grid, block, stream, ...) ::emu::launch(grid, block, kernel, __VA_ARGS__)
#else
#define CTK_LAUNCH(kernel, grid, block, stream, ...) kernel<<<grid, block, 0, stream>>>(__VA_ARGS__)
#endif

namespace ctk {

constexpr unsigned kFullMask = 0xffffffffu;

__host__ __device__ __forceinline__ int ceil_div(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(kFullMask, v, off);
  return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
  return v;
}

// Block-wide reductions for 1-D blocks whose size is a multiple of 32 (<= 1024).
// Every thread gets the result. The trailing barrier lets callers reuse `smem`.
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int nwarps = blockDim.x / 32;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = (lane < nwarps) ? smem[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float r = smem[0];
  __syncthreads();
  return r;
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int nwarps = blockDim.x / 32;
  v = warp_reduce_max(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = (lane < nwarps) ? smem[lane] : -INFINITY;
    v = warp_reduce_max(v);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float r = smem[0];
  __syncthreads();
  return r;
}

}  // namespace ctk
