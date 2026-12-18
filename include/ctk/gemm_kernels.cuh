// gemm_kernels.cuh - FP32 SGEMM in four steps, plus an FP16 tensor-core (WMMA) kernel.
// C[M,N] = A[M,K] * B[K,N]; everything row-major.
#pragma once
#include "common.cuh"

namespace ctk {
namespace kernels {

// --------------------------------------------------------------------------
// 1. Naive. threadIdx.x walks along a row of C, so the loads of B and the
//    stores of C are coalesced; A[row, k] is a broadcast within the warp.
//    Each FMA needs two global loads: arithmetic intensity ~0.25 FLOP/byte
//    before caches, far below the ridge point of any GPU.
// --------------------------------------------------------------------------
__global__ void sgemm_naive(int M, int N, int K, const float* __restrict__ A,
                            const float* __restrict__ B, float* __restrict__ C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

// --------------------------------------------------------------------------
// 2. Shared-memory tiling. A block of TILE x TILE threads stages a TILE x TILE
//    tile of A and of B in shared memory, so every value loaded from DRAM is
//    reused TILE times. Handles any M, N, K (out-of-range loads become zero).
// --------------------------------------------------------------------------
template <int TILE>
__global__ void sgemm_smem(int M, int N, int K, const float* __restrict__ A,
                           const float* __restrict__ B, float* __restrict__ C) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;
  float acc = 0.0f;
  for (int t = 0; t < K; t += TILE) {
    As[ty][tx] = (row < M && t + tx < K) ? A[row * K + t + tx] : 0.0f;
    Bs[ty][tx] = (t + ty < K && col < N) ? B[(t + ty) * N + col] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = acc;
}

// --------------------------------------------------------------------------
// 3. 2-D register tiling. A block computes a BM x BN tile of C with
//    (BM*BN)/(TM*TN) threads; each thread owns a TM x TN micro-tile in
//    registers. Per k step a thread loads TM + TN values from shared memory
//    and does TM*TN FMAs, so shared-memory traffic per FMA drops by ~4x for
//    8x8 micro-tiles. Needs M % BM == 0, N % BN == 0, K % BK == 0.
// --------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
    sgemm_regtile(int M, int N, int K, const float* __restrict__ A, const float* __restrict__ B,
                  float* __restrict__ C) {
  constexpr int NT = (BM * BN) / (TM * TN);
  static_assert(NT % BK == 0 && NT % BN == 0, "tile shape does not divide the thread count");
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];

  const int tid = threadIdx.x;
  const int thread_col = tid % (BN / TN);
  const int thread_row = tid / (BN / TN);

  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  const int a_row = tid / BK, a_col = tid % BK;
  constexpr int a_stride = NT / BK;
  const int b_row = tid / BN, b_col = tid % BN;
  constexpr int b_stride = NT / BN;

  float acc[TM * TN] = {0.0f};
  float reg_m[TM];
  float reg_n[TN];

  for (int bk = 0; bk < K; bk += BK) {
#pragma unroll
    for (int off = 0; off < BM; off += a_stride)
      As[(a_row + off) * BK + a_col] = A[(a_row + off) * K + a_col];
#pragma unroll
    for (int off = 0; off < BK; off += b_stride)
      Bs[(b_row + off) * BN + b_col] = B[(b_row + off) * N + b_col];
    __syncthreads();
    A += BK;
    B += BK * N;

#pragma unroll
    for (int d = 0; d < BK; ++d) {
#pragma unroll
      for (int i = 0; i < TM; ++i) reg_m[i] = As[(thread_row * TM + i) * BK + d];
#pragma unroll
      for (int j = 0; j < TN; ++j) reg_n[j] = Bs[d * BN + thread_col * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += reg_m[i] * reg_n[j];
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) C[(thread_row * TM + i) * N + thread_col * TN + j] = acc[i * TN + j];
}

// --------------------------------------------------------------------------
// 4. Vectorized. Same tiling as (3), but
//    - global loads and stores are 128-bit (float4), quartering the number of
//      load/store instructions,
//    - the A tile is stored transposed (As[k][m]) so a thread's TM values for
//      one k are contiguous and can be read as float4 from shared memory.
//    Needs M % BM == 0, N % BN == 0, K % BK == 0 (and therefore 16-byte
//    aligned rows).
// --------------------------------------------------------------------------
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM * BN) / (TM * TN))
    sgemm_vectorized(int M, int N, int K, const float* __restrict__ A, const float* __restrict__ B,
                     float* __restrict__ C) {
  constexpr int NT = (BM * BN) / (TM * TN);
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TM % 4 == 0 && TN % 4 == 0, "float4 tiling");
  static_assert(NT % (BK / 4) == 0 && NT % (BN / 4) == 0, "tile shape does not divide threads");
  __shared__ __align__(16) float As[BK * BM];  // transposed: As[k * BM + m]
  __shared__ __align__(16) float Bs[BK * BN];

  const int tid = threadIdx.x;
  const int thread_col = tid % (BN / TN);
  const int thread_row = tid / (BN / TN);

  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  const int a_row = tid / (BK / 4), a_col4 = tid % (BK / 4);
  constexpr int a_stride = NT / (BK / 4);
  const int b_row = tid / (BN / 4), b_col4 = tid % (BN / 4);
  constexpr int b_stride = NT / (BN / 4);

  float acc[TM * TN] = {0.0f};
  float reg_m[TM];
  float reg_n[TN];

  for (int bk = 0; bk < K; bk += BK) {
#pragma unroll
    for (int off = 0; off < BM; off += a_stride) {
      const float4 v = reinterpret_cast<const float4*>(&A[(a_row + off) * K + a_col4 * 4])[0];
      As[(a_col4 * 4 + 0) * BM + a_row + off] = v.x;
      As[(a_col4 * 4 + 1) * BM + a_row + off] = v.y;
      As[(a_col4 * 4 + 2) * BM + a_row + off] = v.z;
      As[(a_col4 * 4 + 3) * BM + a_row + off] = v.w;
    }
#pragma unroll
    for (int off = 0; off < BK; off += b_stride)
      reinterpret_cast<float4*>(&Bs[(b_row + off) * BN + b_col4 * 4])[0] =
          reinterpret_cast<const float4*>(&B[(b_row + off) * N + b_col4 * 4])[0];
    __syncthreads();
    A += BK;
    B += BK * N;

#pragma unroll
    for (int d = 0; d < BK; ++d) {
#pragma unroll
      for (int i = 0; i < TM; i += 4) {
        const float4 v = reinterpret_cast<const float4*>(&As[d * BM + thread_row * TM + i])[0];
        reg_m[i + 0] = v.x; reg_m[i + 1] = v.y; reg_m[i + 2] = v.z; reg_m[i + 3] = v.w;
      }
#pragma unroll
      for (int j = 0; j < TN; j += 4) {
        const float4 v = reinterpret_cast<const float4*>(&Bs[d * BN + thread_col * TN + j])[0];
        reg_n[j + 0] = v.x; reg_n[j + 1] = v.y; reg_n[j + 2] = v.z; reg_n[j + 3] = v.w;
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i * TN + j] += reg_m[i] * reg_n[j];
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; j += 4) {
      float4 v;
      v.x = acc[i * TN + j + 0]; v.y = acc[i * TN + j + 1];
      v.z = acc[i * TN + j + 2]; v.w = acc[i * TN + j + 3];
      reinterpret_cast<float4*>(&C[(thread_row * TM + i) * N + thread_col * TN + j])[0] = v;
    }
}

// --------------------------------------------------------------------------
// 5. Tensor cores via WMMA (FP16 in, FP32 accumulate). A block of 8 warps
//    computes a 128x128 tile of C; the warps form a 2 x 4 grid and each warp
//    owns 64x32 of C as 4 x 2 accumulator fragments of 16x16. A and B tiles
//    are staged in shared memory with 16-byte loads and padded rows
//    (+8 halves) to spread shared-memory banks.
//    Needs M % 128 == 0, N % 128 == 0, K % 32 == 0.
// --------------------------------------------------------------------------
namespace wmma_cfg {
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int WARPS_M = 2, WARPS_N = 4;            // 8 warps
constexpr int WM = BM / WARPS_M, WN = BN / WARPS_N;  // 64 x 32 per warp
constexpr int FM = WM / 16, FN = WN / 16;            // 4 x 2 fragments
constexpr int PAD = 8;
constexpr int NT = WARPS_M * WARPS_N * 32;           // 256 threads
}  // namespace wmma_cfg

__global__ void __launch_bounds__(wmma_cfg::NT)
    hgemm_wmma_kernel(int M, int N, int K, const __half* __restrict__ A, const __half* __restrict__ B,
                      float* __restrict__ C) {
  using namespace nvcuda;
  using namespace wmma_cfg;
  constexpr int LDA = BK + PAD;  // 40 halves = 80 bytes per row
  constexpr int LDB = BN + PAD;  // 136 halves = 272 bytes per row
  __shared__ __align__(32) __half As[BM * LDA];
  __shared__ __align__(32) __half Bs[BK * LDB];

  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
  const int block_row = blockIdx.y * BM, block_col = blockIdx.x * BN;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

  for (int k0 = 0; k0 < K; k0 += BK) {
    // A tile: BM x BK halves = 512 chunks of 8 halves (16 bytes); 2 per thread.
#pragma unroll
    for (int c = tid; c < BM * BK / 8; c += NT) {
      const int r = c / (BK / 8), cc = (c % (BK / 8)) * 8;
      reinterpret_cast<float4*>(&As[r * LDA + cc])[0] =
          reinterpret_cast<const float4*>(&A[(size_t)(block_row + r) * K + k0 + cc])[0];
    }
    // B tile: BK x BN halves = 512 chunks; 2 per thread.
#pragma unroll
    for (int c = tid; c < BK * BN / 8; c += NT) {
      const int r = c / (BN / 8), cc = (c % (BN / 8)) * 8;
      reinterpret_cast<float4*>(&Bs[r * LDB + cc])[0] =
          reinterpret_cast<const float4*>(&B[(size_t)(k0 + r) * N + block_col + cc])[0];
    }
    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag[FM];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag[FN];
#pragma unroll
      for (int i = 0; i < FM; ++i)
        wmma::load_matrix_sync(a_frag[i], &As[(warp_m * WM + i * 16) * LDA + kk], LDA);
#pragma unroll
      for (int j = 0; j < FN; ++j)
        wmma::load_matrix_sync(b_frag[j], &Bs[kk * LDB + warp_n * WN + j * 16], LDB);
#pragma unroll
      for (int i = 0; i < FM; ++i)
#pragma unroll
        for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) {
      float* dst = &C[(size_t)(block_row + warp_m * WM + i * 16) * N + block_col + warp_n * WN + j * 16];
      wmma::store_matrix_sync(dst, acc[i][j], N, wmma::mem_row_major);
    }
}

}  // namespace kernels
}  // namespace ctk
