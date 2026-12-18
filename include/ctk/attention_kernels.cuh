// attention_kernels.cuh - scaled dot-product attention, naive and fused.
// Q, K, V, O: [BH, N, D] row-major.
#pragma once
#include "common.cuh"

namespace ctk {
namespace kernels {

// ---------------------------------------------------------------- naive path
// S[bh, i, j] = scale * <Q[bh, i, :], K[bh, j, :]>, -inf above the diagonal if causal.
__global__ void attn_scores(int N, int D, const float* __restrict__ Q, const float* __restrict__ K,
                            float* __restrict__ S, float scale, bool causal) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  const int bh = blockIdx.z;
  if (i >= N || j >= N) return;
  const float* q = Q + ((size_t)bh * N + i) * D;
  const float* k = K + ((size_t)bh * N + j) * D;
  float acc = 0.0f;
  for (int d = 0; d < D; ++d) acc += q[d] * k[d];
  S[((size_t)bh * N + i) * N + j] = (causal && j > i) ? -INFINITY : acc * scale;
}

// O[bh, i, d] = sum_j P[bh, i, j] * V[bh, j, d]
__global__ void attn_pv(int N, int D, const float* __restrict__ P, const float* __restrict__ V,
                        float* __restrict__ O) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = blockIdx.y * blockDim.y + threadIdx.y;
  const int bh = blockIdx.z;
  if (i >= N || d >= D) return;
  const float* p = P + ((size_t)bh * N + i) * N;
  const float* v = V + (size_t)bh * N * D;
  float acc = 0.0f;
  for (int j = 0; j < N; ++j) acc += p[j] * v[(size_t)j * D + d];
  O[((size_t)bh * N + i) * D + d] = acc;
}

// ---------------------------------------------------------------- fused path
// FlashAttention-style forward pass (Dao et al., 2022), FP32.
//
// One block handles BR query rows of one (batch, head). It walks over the
// keys in tiles of BC rows, staging K and V tiles in shared memory, and keeps
// a running max m, running sum l and an unnormalised output o per query row
// (online softmax), so the N x N score matrix never touches DRAM.
//
// Work split inside a block of NT threads: TPR = NT / BR threads share one
// query row (consecutive lanes of one warp). Each holds the full scaled query
// row in registers, computes BC / TPR scores of the tile, and owns D / TPR
// output columns. Columns are interleaved (j, j + TPR, ...) so shared-memory
// reads of K, V and P hit distinct banks. Row padding (+1) on Ks and Ps
// avoids bank conflicts on the strided reads.
//
// Causal masking skips key tiles that lie entirely after the query tile.
// Requires N % BR == 0 and BR == BC (so every visited tile has at least one
// unmasked key per row and the running max stays finite).
template <int D, int BR, int BC, int NT>
__global__ void __launch_bounds__(NT)
    flash_attn_fwd(int N, const float* __restrict__ Q, const float* __restrict__ K,
                   const float* __restrict__ V, float* __restrict__ O, float scale, bool causal) {
  constexpr int TPR = NT / BR;   // threads per query row
  constexpr int CPT = BC / TPR;  // score columns per thread
  constexpr int DPT = D / TPR;   // output columns per thread
  static_assert(NT % BR == 0 && BC % TPR == 0 && D % TPR == 0 && D % 4 == 0, "bad tiling");
  static_assert(32 % TPR == 0, "a query row must stay inside one warp");
  static_assert(BR == BC, "causal tile skipping assumes square tiles");

  __shared__ float Ks[BC][D + 1];
  __shared__ __align__(16) float Vs[BC][D];
  __shared__ float Ps[BR][BC + 1];

  const int bh = blockIdx.y;
  const int q0 = blockIdx.x * BR;
  const int tid = threadIdx.x;
  const int r = tid / TPR;  // query row inside the tile
  const int j = tid % TPR;  // position inside the row group
  const int qi = q0 + r;

  const float* Kb = K + (size_t)bh * N * D;
  const float* Vb = V + (size_t)bh * N * D;

  // Scaled query row in registers.
  float q[D];
  {
    const float4* q4 = reinterpret_cast<const float4*>(Q + ((size_t)bh * N + qi) * D);
#pragma unroll
    for (int d4 = 0; d4 < D / 4; ++d4) {
      const float4 v = q4[d4];
      q[4 * d4 + 0] = v.x * scale; q[4 * d4 + 1] = v.y * scale;
      q[4 * d4 + 2] = v.z * scale; q[4 * d4 + 3] = v.w * scale;
    }
  }

  float m_i = -INFINITY, l_i = 0.0f;
  float o[DPT];
#pragma unroll
  for (int u = 0; u < DPT; ++u) o[u] = 0.0f;

  const int kv_end = causal ? q0 + BR : N;
  for (int k0 = 0; k0 < kv_end; k0 += BC) {
    __syncthreads();  // previous tile fully consumed before overwrite
    for (int c = tid; c < BC * D / 4; c += NT) {
      const int rr = c / (D / 4), cc = (c % (D / 4)) * 4;
      const float4 kv = reinterpret_cast<const float4*>(Kb + (size_t)(k0 + rr) * D + cc)[0];
      Ks[rr][cc + 0] = kv.x; Ks[rr][cc + 1] = kv.y; Ks[rr][cc + 2] = kv.z; Ks[rr][cc + 3] = kv.w;
      reinterpret_cast<float4*>(&Vs[rr][cc])[0] =
          reinterpret_cast<const float4*>(Vb + (size_t)(k0 + rr) * D + cc)[0];
    }
    __syncthreads();

    // Scores for this thread's columns.
    float s[CPT];
    float tile_max = -INFINITY;
#pragma unroll
    for (int t = 0; t < CPT; ++t) {
      const int c = j + t * TPR;
      float acc = 0.0f;
#pragma unroll
      for (int d = 0; d < D; ++d) acc += q[d] * Ks[c][d];
      if (causal && k0 + c > qi) acc = -INFINITY;
      s[t] = acc;
      tile_max = fmaxf(tile_max, acc);
    }
#pragma unroll
    for (int off = 1; off < TPR; off <<= 1)
      tile_max = fmaxf(tile_max, __shfl_xor_sync(kFullMask, tile_max, off));

    const float m_new = fmaxf(m_i, tile_max);  // finite: see the comment above
    const float alpha = __expf(m_i - m_new);    // 0 on the first tile
    float psum = 0.0f;
#pragma unroll
    for (int t = 0; t < CPT; ++t) {
      const float p = __expf(s[t] - m_new);
      Ps[r][j + t * TPR] = p;
      psum += p;
    }
#pragma unroll
    for (int off = 1; off < TPR; off <<= 1) psum += __shfl_xor_sync(kFullMask, psum, off);
    l_i = l_i * alpha + psum;
    m_i = m_new;
    __syncwarp();  // the row's P values come from other lanes of this warp

#pragma unroll
    for (int u = 0; u < DPT; ++u) o[u] *= alpha;
    for (int c = 0; c < BC; ++c) {
      const float p = Ps[r][c];
#pragma unroll
      for (int u = 0; u < DPT; ++u) o[u] += p * Vs[c][j + u * TPR];
    }
  }

  float* Ob = O + ((size_t)bh * N + qi) * D;
  const float inv = 1.0f / l_i;
#pragma unroll
  for (int u = 0; u < DPT; ++u) Ob[j + u * TPR] = o[u] * inv;
}

}  // namespace kernels
}  // namespace ctk
