// ctk.h - host API for the kernels. Plain C++: safe to include from .cpp files.
//
// All matrices are row-major and contiguous. All pointers are device pointers.
// Functions throw std::invalid_argument for unsupported shapes and
// std::runtime_error for CUDA launch errors.
#pragma once

#ifdef CTK_EMULATE
#include "../../tests/emu/emu.h"
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace ctk {

// ----------------------------------------------------------------- GEMM
// C[M,N] = A[M,K] * B[K,N], FP32.
enum class GemmAlgo {
  Naive,       // one thread per output element, straight from global memory
  SmemTiled,   // 32x32 tiles staged in shared memory
  RegTiled2D,  // 128x128 block tile, 8x8 outputs per thread held in registers
  Vectorized,  // RegTiled2D + float4 global loads/stores and transposed A tile
};
const char* name(GemmAlgo a);
bool supports(GemmAlgo a, int M, int N, int K);
void sgemm(GemmAlgo algo, int M, int N, int K, const float* A, const float* B, float* C,
           cudaStream_t stream = nullptr);

// C[M,N] (FP32) = A[M,K] (FP16) * B[K,N] (FP16) on tensor cores via WMMA.
// Needs M % 128 == 0, N % 128 == 0, K % 32 == 0 and sm_70 or newer.
bool supports_hgemm_wmma(int M, int N, int K);
void hgemm_wmma(int M, int N, int K, const __half* A, const __half* B, float* C,
                cudaStream_t stream = nullptr);

// ----------------------------------------------------------------- softmax
// Row-wise softmax of x[rows, cols].
enum class SoftmaxAlgo {
  Naive,        // one thread per row, three passes
  BlockReduce,  // one block per row, shuffle reductions, three passes
  Online,       // one block per row, single-pass online max/sum, float4 loads
};
const char* name(SoftmaxAlgo a);
void softmax(SoftmaxAlgo algo, int rows, int cols, const float* x, float* y,
             cudaStream_t stream = nullptr);

// ----------------------------------------------------------------- layernorm
// y = (x - mean) / sqrt(var + eps) * gamma + beta over the last dim of x[rows, cols].
enum class LayerNormAlgo {
  Naive,          // one thread per row
  BlockReduce,    // one block per row, shuffle reductions
  WarpRegisters,  // one warp per row, row cached in registers (cols % 128 == 0, <= 2048)
};
const char* name(LayerNormAlgo a);
bool supports(LayerNormAlgo a, int rows, int cols);
void layernorm(LayerNormAlgo algo, int rows, int cols, const float* x, const float* gamma,
               const float* beta, float* y, float eps, cudaStream_t stream = nullptr);

// ----------------------------------------------------------------- attention
// O = softmax(Q K^T / sqrt(D) [+ causal mask]) V for Q, K, V, O of shape [BH, N, D].
enum class AttnAlgo {
  Naive,  // three kernels; materialises the [BH, N, N] score matrix in `workspace`
  Flash,  // one fused kernel, tiled over keys with an online softmax (N % 32 == 0, D == 64)
};
const char* name(AttnAlgo a);
bool supports(AttnAlgo a, int BH, int N, int D);
// Bytes of workspace the algorithm needs (0 for Flash).
size_t attention_workspace_bytes(AttnAlgo a, int BH, int N);
void attention(AttnAlgo algo, int BH, int N, int D, const float* Q, const float* K, const float* V,
               float* O, bool causal, float* workspace, cudaStream_t stream = nullptr);

}  // namespace ctk
