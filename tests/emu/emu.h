// emu.h - a small CPU emulation of the CUDA execution model.
//
// Purpose: check the *indexing and synchronisation logic* of the kernels in
// include/ctk/ on a machine without an NVIDIA GPU. Each thread block runs as
// blockDim real std::threads; __syncthreads() is a std::barrier across the
// block, warp shuffles and __syncwarp() use a per-warp barrier. Blocks run one
// after another, so `__shared__` can be mapped to function-local `static`.
//
// It says nothing about performance and does not model the memory model,
// warp divergence costs or tensor-core numerics exactly. WMMA is emulated
// with full 16x16 tiles per lane (lane 0 stores). It exists only so the code
// can be tested before it reaches a real GPU; the real tests are
// tests/test_kernels.py on CUDA.
#pragma once
#ifndef CTK_EMULATE
#error "emu.h is only for CPU emulation builds (-DCTK_EMULATE)"
#endif

#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

// ---------------------------------------------------------------- keywords
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
#define __restrict__

// ---------------------------------------------------------------- vector types
struct dim3 {
  unsigned x, y, z;
  constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct alignas(16) float4 { float x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

// ---------------------------------------------------------------- half
struct __half {
  _Float16 v;
};
inline __half __float2half(float f) { return __half{static_cast<_Float16>(f)}; }
inline float __half2float(__half h) { return static_cast<float>(h.v); }
static_assert(sizeof(__half) == 2, "__half must be 2 bytes");

// ---------------------------------------------------------------- math
inline float __expf(float x) { return std::exp(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __fdividef(float a, float b) { return a / b; }
template <class T> inline T __ldg(const T* p) { return *p; }

// ---------------------------------------------------------------- runtime stubs
using cudaStream_t = void*;
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t) { return "emulated"; }

namespace emu {

struct BlockCtx {
  std::unique_ptr<std::barrier<>> block_bar;
  std::vector<std::unique_ptr<std::barrier<>>> warp_bar;
  std::vector<std::array<std::uint64_t, 32>> xchg;
};

inline thread_local dim3 tl_threadIdx;
inline thread_local dim3 tl_blockIdx;
inline thread_local int tl_lin = 0;
inline thread_local BlockCtx* tl_ctx = nullptr;
inline dim3 g_blockDim;
inline dim3 g_gridDim;

inline void syncthreads() { tl_ctx->block_bar->arrive_and_wait(); }
inline void syncwarp() { tl_ctx->warp_bar[tl_lin / 32]->arrive_and_wait(); }
inline int lane_id() { return tl_lin % 32; }

template <class T>
inline T exchange(T v, int src_lane) {
  static_assert(sizeof(T) <= 8, "shuffle of >8 byte types not emulated");
  BlockCtx& c = *tl_ctx;
  const int w = tl_lin / 32, l = tl_lin % 32;
  std::uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(T));
  c.xchg[w][l] = bits;
  c.warp_bar[w]->arrive_and_wait();
  T r;
  std::uint64_t got = c.xchg[w][src_lane & 31];
  std::memcpy(&r, &got, sizeof(T));
  c.warp_bar[w]->arrive_and_wait();
  return r;
}

template <class Kernel, class... Args>
void launch(dim3 grid, dim3 block, Kernel kernel, Args... args) {
  g_gridDim = grid;
  g_blockDim = block;
  const int nthreads = static_cast<int>(block.x * block.y * block.z);
  const int nwarps = (nthreads + 31) / 32;
  for (unsigned bz = 0; bz < grid.z; ++bz)
    for (unsigned by = 0; by < grid.y; ++by)
      for (unsigned bx = 0; bx < grid.x; ++bx) {
        BlockCtx ctx;
        ctx.block_bar = std::make_unique<std::barrier<>>(nthreads);
        for (int w = 0; w < nwarps; ++w) {
          const int n = std::min(32, nthreads - w * 32);
          ctx.warp_bar.push_back(std::make_unique<std::barrier<>>(n));
        }
        ctx.xchg.resize(nwarps);
        std::vector<std::thread> threads;
        threads.reserve(nthreads);
        for (int t = 0; t < nthreads; ++t) {
          threads.emplace_back([&, t]() {
            tl_ctx = &ctx;
            tl_lin = t;
            tl_blockIdx = dim3(bx, by, bz);
            tl_threadIdx = dim3(t % block.x, (t / block.x) % block.y, t / (block.x * block.y));
            kernel(args...);
            // A finished thread no longer takes part in barriers (as on Volta+).
            ctx.warp_bar[t / 32]->arrive_and_drop();
            ctx.block_bar->arrive_and_drop();
          });
        }
        for (auto& th : threads) th.join();
      }
}

}  // namespace emu

#define threadIdx (::emu::tl_threadIdx)
#define blockIdx (::emu::tl_blockIdx)
#define blockDim (::emu::g_blockDim)
#define gridDim (::emu::g_gridDim)
#define __syncthreads() ::emu::syncthreads()
#define __syncwarp(...) ::emu::syncwarp()

template <class T> inline T __shfl_xor_sync(unsigned, T v, int mask, int = 32) {
  return emu::exchange(v, emu::lane_id() ^ mask);
}
template <class T> inline T __shfl_sync(unsigned, T v, int src, int = 32) {
  return emu::exchange(v, src);
}
template <class T> inline T __shfl_down_sync(unsigned, T v, unsigned d, int = 32) {
  const int l = emu::lane_id();
  T other = emu::exchange(v, (l + static_cast<int>(d)) & 31);
  return (l + static_cast<int>(d) < 32) ? other : v;
}

// ---------------------------------------------------------------- WMMA
namespace nvcuda {
namespace wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment {
  static constexpr int R = std::is_same_v<Use, matrix_b> ? K : M;
  static constexpr int C = std::is_same_v<Use, matrix_a> ? K : N;
  static constexpr int num_elements = R * C;
  float x[R * C];
};

template <class Use, int M, int N, int K, class T, class L>
inline void fill_fragment(fragment<Use, M, N, K, T, L>& f, float v) {
  for (auto& e : f.x) e = v;
}

inline float to_f(float v) { return v; }
inline float to_f(__half v) { return __half2float(v); }

template <class Use, int M, int N, int K, class T, class L, class P>
inline void load_matrix_sync(fragment<Use, M, N, K, T, L>& f, const P* p, unsigned ldm) {
  using F = fragment<Use, M, N, K, T, L>;
  for (int r = 0; r < F::R; ++r)
    for (int c = 0; c < F::C; ++c)
      f.x[r * F::C + c] = std::is_same_v<L, col_major> ? to_f(p[c * ldm + r]) : to_f(p[r * ldm + c]);
}

template <int M, int N, int K, class T>
inline void load_matrix_sync(fragment<accumulator, M, N, K, T>& f, const float* p, unsigned ldm,
                             layout_t layout) {
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < N; ++c)
      f.x[r * N + c] = layout == mem_row_major ? p[r * ldm + c] : p[c * ldm + r];
}

template <int M, int N, int K, class TA, class LA, class TB, class LB, class TC>
inline void mma_sync(fragment<accumulator, M, N, K, TC>& d, const fragment<matrix_a, M, N, K, TA, LA>& a,
                     const fragment<matrix_b, M, N, K, TB, LB>& b,
                     const fragment<accumulator, M, N, K, TC>& c) {
  float tmp[M * N];
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      float acc = c.x[i * N + j];
      for (int k = 0; k < K; ++k) acc += a.x[i * K + k] * b.x[k * N + j];
      tmp[i * N + j] = acc;
    }
  std::memcpy(d.x, tmp, sizeof(tmp));
}

template <int M, int N, int K, class T>
inline void store_matrix_sync(float* p, const fragment<accumulator, M, N, K, T>& f, unsigned ldm,
                              layout_t layout) {
  if (emu::lane_id() == 0) {
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c) {
        if (layout == mem_row_major) p[r * ldm + c] = f.x[r * N + c];
        else p[c * ldm + r] = f.x[r * N + c];
      }
  }
  emu::syncwarp();  // other lanes may read the stored tile afterwards
}
}  // namespace wmma
}  // namespace nvcuda
