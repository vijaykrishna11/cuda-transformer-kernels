// attention.cu - host launchers for attention.
#include <cmath>
#include <cstdint>

#include "ctk/attention_kernels.cuh"
#include "ctk/ctk.h"

namespace ctk {

namespace {
constexpr int kFlashD = 64, kFlashBR = 32, kFlashBC = 32, kFlashThreads = 128;
}

const char* name(AttnAlgo a) {
  switch (a) {
    case AttnAlgo::Naive: return "naive";
    case AttnAlgo::Flash: return "flash";
  }
  return "?";
}

bool supports(AttnAlgo a, int BH, int N, int D) {
  if (BH <= 0 || N <= 0 || D <= 0) return false;
  if (a == AttnAlgo::Flash) return D == kFlashD && N % kFlashBR == 0;
  return true;
}

size_t attention_workspace_bytes(AttnAlgo a, int BH, int N) {
  return a == AttnAlgo::Naive ? sizeof(float) * (size_t)BH * N * N : 0;
}

void attention(AttnAlgo algo, int BH, int N, int D, const float* Q, const float* K, const float* V,
               float* O, bool causal, float* workspace, cudaStream_t stream) {
  CTK_REQUIRE(supports(algo, BH, N, D),
              std::string(name(algo)) + ": unsupported shape (flash needs D == 64 and N % 32 == 0)");
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  switch (algo) {
    case AttnAlgo::Naive: {
      CTK_REQUIRE(workspace != nullptr, "naive attention needs a [BH, N, N] float workspace");
      CTK_REQUIRE((size_t)BH * N <= (size_t)INT32_MAX, "too many rows");
      {
        const dim3 block(16, 16);
        const dim3 grid(ceil_div(N, 16), ceil_div(N, 16), BH);
        auto kern = kernels::attn_scores;
        CTK_LAUNCH(kern, grid, block, stream, N, D, Q, K, workspace, scale, causal);
        CUDA_CHECK(cudaGetLastError());
      }
      // Row softmax over the materialised scores, in place.
      softmax(SoftmaxAlgo::Online, BH * N, N, workspace, workspace, stream);
      {
        const dim3 block(32, 8);
        const dim3 grid(ceil_div(D, 32), ceil_div(N, 8), BH);
        auto kern = kernels::attn_pv;
        CTK_LAUNCH(kern, grid, block, stream, N, D, workspace, V, O);
      }
      break;
    }
    case AttnAlgo::Flash: {
      CTK_REQUIRE(reinterpret_cast<std::uintptr_t>(Q) % 16 == 0 &&
                      reinterpret_cast<std::uintptr_t>(K) % 16 == 0 &&
                      reinterpret_cast<std::uintptr_t>(V) % 16 == 0,
                  "flash attention needs 16-byte aligned Q, K, V");
      const dim3 grid(N / kFlashBR, BH);
      auto kern = kernels::flash_attn_fwd<kFlashD, kFlashBR, kFlashBC, kFlashThreads>;
      CTK_LAUNCH(kern, grid, dim3(kFlashThreads), stream, N, Q, K, V, O, scale, causal);
      break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ctk
