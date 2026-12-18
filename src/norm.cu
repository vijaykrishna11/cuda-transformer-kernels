// norm.cu - host launchers for softmax and layernorm.
#include <cstdint>

#include "ctk/ctk.h"
#include "ctk/layernorm_kernels.cuh"
#include "ctk/softmax_kernels.cuh"

namespace ctk {

namespace {
constexpr int kRowBlock = 256;      // threads per block for one-block-per-row kernels
constexpr int kNaiveBlock = 128;    // threads per block for one-thread-per-row kernels
constexpr int kWarpsPerBlock = 4;   // layernorm_warp
constexpr int kMaxVpl = 16;         // layernorm_warp handles cols up to 16 * 128 = 2048

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }
}  // namespace

const char* name(SoftmaxAlgo a) {
  switch (a) {
    case SoftmaxAlgo::Naive: return "naive";
    case SoftmaxAlgo::BlockReduce: return "block_reduce";
    case SoftmaxAlgo::Online: return "online";
  }
  return "?";
}

void softmax(SoftmaxAlgo algo, int rows, int cols, const float* x, float* y, cudaStream_t stream) {
  CTK_REQUIRE(rows > 0 && cols > 0, "softmax needs rows > 0 and cols > 0");
  switch (algo) {
    case SoftmaxAlgo::Naive: {
      auto kern = kernels::softmax_naive;
      CTK_LAUNCH(kern, dim3(ceil_div(rows, kNaiveBlock)), dim3(kNaiveBlock), stream, rows, cols, x, y);
      break;
    }
    case SoftmaxAlgo::BlockReduce: {
      auto kern = kernels::softmax_block;
      CTK_LAUNCH(kern, dim3(rows), dim3(kRowBlock), stream, rows, cols, x, y);
      break;
    }
    case SoftmaxAlgo::Online: {
      auto kern = kernels::softmax_online;
      CTK_LAUNCH(kern, dim3(rows), dim3(kRowBlock), stream, rows, cols, x, y);
      break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

const char* name(LayerNormAlgo a) {
  switch (a) {
    case LayerNormAlgo::Naive: return "naive";
    case LayerNormAlgo::BlockReduce: return "block_reduce";
    case LayerNormAlgo::WarpRegisters: return "warp_registers";
  }
  return "?";
}

bool supports(LayerNormAlgo a, int rows, int cols) {
  if (rows <= 0 || cols <= 0) return false;
  if (a == LayerNormAlgo::WarpRegisters) return cols % 128 == 0 && cols / 128 <= kMaxVpl;
  return true;
}

namespace {
template <int VPL>
void launch_ln_warp(int rows, int cols, const float* x, const float* g, const float* b, float* y,
                    float eps, cudaStream_t stream) {
  auto kern = kernels::layernorm_warp<VPL>;
  CTK_LAUNCH(kern, dim3(ceil_div(rows, kWarpsPerBlock)), dim3(32 * kWarpsPerBlock), stream, rows, cols,
             x, g, b, y, eps);
}
}  // namespace

void layernorm(LayerNormAlgo algo, int rows, int cols, const float* x, const float* gamma,
               const float* beta, float* y, float eps, cudaStream_t stream) {
  CTK_REQUIRE(supports(algo, rows, cols),
              std::string(name(algo)) + ": unsupported shape (warp_registers needs cols % 128 == 0 "
                                        "and cols <= 2048)");
  switch (algo) {
    case LayerNormAlgo::Naive: {
      auto kern = kernels::layernorm_naive;
      CTK_LAUNCH(kern, dim3(ceil_div(rows, kNaiveBlock)), dim3(kNaiveBlock), stream, rows, cols, x,
                 gamma, beta, y, eps);
      break;
    }
    case LayerNormAlgo::BlockReduce: {
      auto kern = kernels::layernorm_block;
      CTK_LAUNCH(kern, dim3(rows), dim3(kRowBlock), stream, rows, cols, x, gamma, beta, y, eps);
      break;
    }
    case LayerNormAlgo::WarpRegisters: {
      CTK_REQUIRE(aligned16(x) && aligned16(gamma) && aligned16(beta) && aligned16(y),
                  "warp_registers needs 16-byte aligned pointers");
      switch (cols / 128) {
#define CTK_LN_CASE(V) \
  case V: launch_ln_warp<V>(rows, cols, x, gamma, beta, y, eps, stream); break;
        CTK_LN_CASE(1) CTK_LN_CASE(2) CTK_LN_CASE(3) CTK_LN_CASE(4)
        CTK_LN_CASE(5) CTK_LN_CASE(6) CTK_LN_CASE(7) CTK_LN_CASE(8)
        CTK_LN_CASE(9) CTK_LN_CASE(10) CTK_LN_CASE(11) CTK_LN_CASE(12)
        CTK_LN_CASE(13) CTK_LN_CASE(14) CTK_LN_CASE(15) CTK_LN_CASE(16)
#undef CTK_LN_CASE
        default: CTK_REQUIRE(false, "unreachable");
      }
      break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ctk
