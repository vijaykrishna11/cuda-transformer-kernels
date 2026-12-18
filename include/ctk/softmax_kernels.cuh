// softmax_kernels.cuh - row-wise softmax, three versions.
#pragma once
#include "common.cuh"

namespace ctk {
namespace kernels {

// 1. One thread per row, three passes (max, sum, normalise). Adjacent threads
//    read addresses `cols` floats apart, so loads are not coalesced and
//    there is little parallelism when rows is small.
__global__ void softmax_naive(int rows, int cols, const float* __restrict__ x, float* __restrict__ y) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * cols;
  float* yr = y + (size_t)row * cols;
  float m = -INFINITY;
  for (int c = 0; c < cols; ++c) m = fmaxf(m, xr[c]);
  float s = 0.0f;
  for (int c = 0; c < cols; ++c) s += expf(xr[c] - m);
  const float inv = 1.0f / s;
  for (int c = 0; c < cols; ++c) yr[c] = expf(xr[c] - m) * inv;
}

// 2. One block per row; threads stride over the row (coalesced), partial
//    results are combined with warp shuffles and one shared-memory step.
//    Still three passes over the row in global memory.
__global__ void softmax_block(int rows, int cols, const float* __restrict__ x, float* __restrict__ y) {
  __shared__ float red[32];
  const float* xr = x + (size_t)blockIdx.x * cols;
  float* yr = y + (size_t)blockIdx.x * cols;

  float m = -INFINITY;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, xr[c]);
  m = block_reduce_max(m, red);

  float s = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) s += __expf(xr[c] - m);
  s = block_reduce_sum(s, red);

  const float inv = 1.0f / s;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = __expf(xr[c] - m) * inv;
}

// Online-softmax state: running max m and sum d of exp(x - m).
// Merging (m1, d1) and (m2, d2): m = max(m1, m2), d = d1 e^(m1-m) + d2 e^(m2-m).
struct MD {
  float m;
  float d;
};

__device__ __forceinline__ MD md_merge(MD a, MD b) {
  const float m = fmaxf(a.m, b.m);
  if (m == -INFINITY) return {m, 0.0f};  // both empty
  return {m, a.d * __expf(a.m - m) + b.d * __expf(b.m - m)};
}

__device__ __forceinline__ MD md_add(MD a, float x) { return md_merge(a, MD{x, 1.0f}); }

__device__ __forceinline__ MD warp_reduce_md(MD v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    MD o;
    o.m = __shfl_xor_sync(kFullMask, v.m, off);
    o.d = __shfl_xor_sync(kFullMask, v.d, off);
    v = md_merge(v, o);
  }
  return v;
}

// 3. Online softmax (Milakov & Gimelshein, 2018): max and sum in one pass,
//    then one pass to write. Reads the row twice instead of three times and
//    uses 128-bit loads when cols % 4 == 0.
// No __restrict__ here: attention runs it in place (x == y).
__global__ void softmax_online(int rows, int cols, const float* x, float* y) {
  __shared__ float sm[32];
  __shared__ float sd[32];
  const float* xr = x + (size_t)blockIdx.x * cols;
  float* yr = y + (size_t)blockIdx.x * cols;
  const bool vec = (cols % 4 == 0) && (reinterpret_cast<size_t>(x) % 16 == 0) &&
                   (reinterpret_cast<size_t>(y) % 16 == 0);

  MD md{-INFINITY, 0.0f};
  if (vec) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    for (int c = threadIdx.x; c < cols / 4; c += blockDim.x) {
      const float4 v = x4[c];
      const float vm = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
      MD local{vm, 0.0f};
      if (vm != -INFINITY)
        local.d = __expf(v.x - vm) + __expf(v.y - vm) + __expf(v.z - vm) + __expf(v.w - vm);
      md = md_merge(md, local);
    }
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) md = md_add(md, xr[c]);
  }

  // Block reduction of (m, d).
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  md = warp_reduce_md(md);
  if (lane == 0) { sm[warp] = md.m; sd[warp] = md.d; }
  __syncthreads();
  if (warp == 0) {
    MD v{-INFINITY, 0.0f};
    if (lane < (int)(blockDim.x / 32)) v = MD{sm[lane], sd[lane]};
    v = warp_reduce_md(v);
    if (lane == 0) { sm[0] = v.m; sd[0] = v.d; }
  }
  __syncthreads();
  const float m = sm[0];
  const float inv = 1.0f / sd[0];

  if (vec) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    float4* y4 = reinterpret_cast<float4*>(yr);
    for (int c = threadIdx.x; c < cols / 4; c += blockDim.x) {
      const float4 v = x4[c];
      float4 o;
      o.x = __expf(v.x - m) * inv; o.y = __expf(v.y - m) * inv;
      o.z = __expf(v.z - m) * inv; o.w = __expf(v.w - m) * inv;
      y4[c] = o;
    }
  } else {
    for (int c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = __expf(xr[c] - m) * inv;
  }
}

}  // namespace kernels
}  // namespace ctk
