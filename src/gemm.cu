// gemm.cu - host launchers for the GEMM kernels.
#include "ctk/ctk.h"
#include "ctk/gemm_kernels.cuh"

namespace ctk {

namespace {
// Tile sizes shared by RegTiled2D and Vectorized.
constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
constexpr int kRegTileThreads = (BM * BN) / (TM * TN);  // 256
constexpr int kSmemTile = 32;
}  // namespace

const char* name(GemmAlgo a) {
  switch (a) {
    case GemmAlgo::Naive: return "naive";
    case GemmAlgo::SmemTiled: return "smem_tiled";
    case GemmAlgo::RegTiled2D: return "reg_tiled_2d";
    case GemmAlgo::Vectorized: return "vectorized";
  }
  return "?";
}

bool supports(GemmAlgo a, int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) return false;
  switch (a) {
    case GemmAlgo::Naive:
    case GemmAlgo::SmemTiled: return true;
    case GemmAlgo::RegTiled2D:
    case GemmAlgo::Vectorized: return M % BM == 0 && N % BN == 0 && K % BK == 0;
  }
  return false;
}

void sgemm(GemmAlgo algo, int M, int N, int K, const float* A, const float* B, float* C,
           cudaStream_t stream) {
  CTK_REQUIRE(supports(algo, M, N, K),
              std::string(name(algo)) + " needs M, N multiples of 128 and K a multiple of 8");
  switch (algo) {
    case GemmAlgo::Naive: {
      const dim3 block(32, 8);
      const dim3 grid(ceil_div(N, 32), ceil_div(M, 8));
      auto kern = kernels::sgemm_naive;
      CTK_LAUNCH(kern, grid, block, stream, M, N, K, A, B, C);
      break;
    }
    case GemmAlgo::SmemTiled: {
      const dim3 block(kSmemTile, kSmemTile);
      const dim3 grid(ceil_div(N, kSmemTile), ceil_div(M, kSmemTile));
      auto kern = kernels::sgemm_smem<kSmemTile>;
      CTK_LAUNCH(kern, grid, block, stream, M, N, K, A, B, C);
      break;
    }
    case GemmAlgo::RegTiled2D: {
      const dim3 grid(N / BN, M / BM);
      auto kern = kernels::sgemm_regtile<BM, BN, BK, TM, TN>;
      CTK_LAUNCH(kern, grid, dim3(kRegTileThreads), stream, M, N, K, A, B, C);
      break;
    }
    case GemmAlgo::Vectorized: {
      const dim3 grid(N / BN, M / BM);
      auto kern = kernels::sgemm_vectorized<BM, BN, BK, TM, TN>;
      CTK_LAUNCH(kern, grid, dim3(kRegTileThreads), stream, M, N, K, A, B, C);
      break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

bool supports_hgemm_wmma(int M, int N, int K) {
  namespace w = kernels::wmma_cfg;
  return M > 0 && N > 0 && K > 0 && M % w::BM == 0 && N % w::BN == 0 && K % w::BK == 0;
}

void hgemm_wmma(int M, int N, int K, const __half* A, const __half* B, float* C, cudaStream_t stream) {
  namespace w = kernels::wmma_cfg;
  CTK_REQUIRE(supports_hgemm_wmma(M, N, K), "hgemm_wmma needs M, N multiples of 128 and K of 32");
  const dim3 grid(N / w::BN, M / w::BM);
  auto kern = kernels::hgemm_wmma_kernel;
  CTK_LAUNCH(kern, grid, dim3(w::NT), stream, M, N, K, A, B, C);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ctk
