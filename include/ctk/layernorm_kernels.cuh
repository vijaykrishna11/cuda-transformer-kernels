// layernorm_kernels.cuh - LayerNorm over the last dimension, three versions.
#pragma once
#include "common.cuh"

namespace ctk {
namespace kernels {

// 1. One thread per row, two passes (mean, then variance) and a write pass.
//    Uncoalesced like the naive softmax.
__global__ void layernorm_naive(int rows, int cols, const float* __restrict__ x,
                                const float* __restrict__ gamma, const float* __restrict__ beta,
                                float* __restrict__ y, float eps) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * cols;
  float* yr = y + (size_t)row * cols;
  float s = 0.0f;
  for (int c = 0; c < cols; ++c) s += xr[c];
  const float mean = s / cols;
  float q = 0.0f;
  for (int c = 0; c < cols; ++c) {
    const float d = xr[c] - mean;
    q += d * d;
  }
  const float rstd = rsqrtf(q / cols + eps);
  for (int c = 0; c < cols; ++c) yr[c] = (xr[c] - mean) * rstd * gamma[c] + beta[c];
}

// 2. One block per row, coalesced strided loops, shuffle + shared-memory
//    reductions. Two-pass variance (numerically safer than E[x^2] - E[x]^2).
__global__ void layernorm_block(int rows, int cols, const float* __restrict__ x,
                                const float* __restrict__ gamma, const float* __restrict__ beta,
                                float* __restrict__ y, float eps) {
  __shared__ float red[32];
  const float* xr = x + (size_t)blockIdx.x * cols;
  float* yr = y + (size_t)blockIdx.x * cols;
  float s = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) s += xr[c];
  const float mean = block_reduce_sum(s, red) / cols;
  float q = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float d = xr[c] - mean;
    q += d * d;
  }
  const float rstd = rsqrtf(block_reduce_sum(q, red) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    yr[c] = (xr[c] - mean) * rstd * gamma[c] + beta[c];
}

// 3. One warp per row with the row held in registers: each lane loads
//    VPL float4 values (cols = 128 * VPL), so x is read from DRAM exactly
//    once and no shared memory or __syncthreads is needed.
template <int VPL>
__global__ void layernorm_warp(int rows, int cols, const float* __restrict__ x,
                               const float* __restrict__ gamma, const float* __restrict__ beta,
                               float* __restrict__ y, float eps) {
  const int warps_per_block = blockDim.x / 32;
  const int row = blockIdx.x * warps_per_block + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= rows) return;  // the whole warp leaves together
  const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * cols);
  float4 v[VPL];
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < VPL; ++i) {
    v[i] = x4[i * 32 + lane];
    s += v[i].x + v[i].y + v[i].z + v[i].w;
  }
  const float mean = warp_reduce_sum(s) / cols;
  float q = 0.0f;
#pragma unroll
  for (int i = 0; i < VPL; ++i) {
    const float a = v[i].x - mean, b = v[i].y - mean, c = v[i].z - mean, d = v[i].w - mean;
    q += a * a + b * b + c * c + d * d;
  }
  const float rstd = rsqrtf(warp_reduce_sum(q) / cols + eps);
  const float4* g4 = reinterpret_cast<const float4*>(gamma);
  const float4* b4 = reinterpret_cast<const float4*>(beta);
  float4* y4 = reinterpret_cast<float4*>(y + (size_t)row * cols);
#pragma unroll
  for (int i = 0; i < VPL; ++i) {
    const int idx = i * 32 + lane;
    const float4 g = g4[idx], b = b4[idx];
    float4 o;
    o.x = (v[i].x - mean) * rstd * g.x + b.x;
    o.y = (v[i].y - mean) * rstd * g.y + b.y;
    o.z = (v[i].z - mean) * rstd * g.z + b.z;
    o.w = (v[i].w - mean) * rstd * g.w + b.w;
    y4[idx] = o;
  }
}

}  // namespace kernels
}  // namespace ctk
