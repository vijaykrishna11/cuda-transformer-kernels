// test_emu.cpp - runs every kernel through the CPU emulator (emu.h) and compares
// with a plain C++ reference. Checks indexing, tiling and synchronisation logic
// only; numbers from this program say nothing about GPU speed.
//
// Build and run:  make emu-test
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "ctk/ctk.h"

namespace {

int g_failures = 0;

std::vector<float> randn(size_t n, unsigned seed, float scale = 1.0f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = dist(rng);
  return v;
}

// max |a - b| / max(1, max |b|)
double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 1.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i])) return INFINITY;
    num = std::max(num, std::fabs((double)a[i] - b[i]));
    den = std::max(den, std::fabs((double)b[i]));
  }
  return num / den;
}

void check(const std::string& what, const std::vector<float>& got, const std::vector<float>& ref,
           double tol) {
  const double e = rel_err(got, ref);
  const bool ok = e <= tol;
  if (!ok) ++g_failures;
  std::printf("%-46s rel_err=%.3e  %s\n", what.c_str(), e, ok ? "PASS" : "FAIL");
}

// ------------------------------------------------------------------ references
std::vector<float> ref_gemm(int M, int N, int K, const std::vector<float>& A, const std::vector<float>& B) {
  std::vector<float> C((size_t)M * N);
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) acc += (double)A[(size_t)i * K + k] * B[(size_t)k * N + j];
      C[(size_t)i * N + j] = (float)acc;
    }
  return C;
}

std::vector<float> ref_softmax(int rows, int cols, const std::vector<float>& x) {
  std::vector<float> y(x.size());
  for (int r = 0; r < rows; ++r) {
    double m = -INFINITY;
    for (int c = 0; c < cols; ++c) m = std::max(m, (double)x[(size_t)r * cols + c]);
    double s = 0.0;
    for (int c = 0; c < cols; ++c) s += std::exp(x[(size_t)r * cols + c] - m);
    for (int c = 0; c < cols; ++c) y[(size_t)r * cols + c] = (float)(std::exp(x[(size_t)r * cols + c] - m) / s);
  }
  return y;
}

std::vector<float> ref_layernorm(int rows, int cols, const std::vector<float>& x, const std::vector<float>& g,
                                 const std::vector<float>& b, float eps) {
  std::vector<float> y(x.size());
  for (int r = 0; r < rows; ++r) {
    double mean = 0.0, var = 0.0;
    for (int c = 0; c < cols; ++c) mean += x[(size_t)r * cols + c];
    mean /= cols;
    for (int c = 0; c < cols; ++c) var += std::pow(x[(size_t)r * cols + c] - mean, 2);
    var /= cols;
    const double rstd = 1.0 / std::sqrt(var + eps);
    for (int c = 0; c < cols; ++c)
      y[(size_t)r * cols + c] = (float)((x[(size_t)r * cols + c] - mean) * rstd * g[c] + b[c]);
  }
  return y;
}

std::vector<float> ref_attention(int BH, int N, int D, const std::vector<float>& Q, const std::vector<float>& K,
                                 const std::vector<float>& V, bool causal) {
  std::vector<float> O((size_t)BH * N * D);
  const double scale = 1.0 / std::sqrt((double)D);
  std::vector<double> s(N);
  for (int b = 0; b < BH; ++b)
    for (int i = 0; i < N; ++i) {
      double m = -INFINITY;
      for (int j = 0; j < N; ++j) {
        double acc = 0.0;
        for (int d = 0; d < D; ++d)
          acc += (double)Q[((size_t)b * N + i) * D + d] * K[((size_t)b * N + j) * D + d];
        s[j] = (causal && j > i) ? -INFINITY : acc * scale;
        m = std::max(m, s[j]);
      }
      double l = 0.0;
      for (int j = 0; j < N; ++j) { s[j] = std::exp(s[j] - m); l += s[j]; }
      for (int d = 0; d < D; ++d) {
        double acc = 0.0;
        for (int j = 0; j < N; ++j) acc += s[j] * V[((size_t)b * N + j) * D + d];
        O[((size_t)b * N + i) * D + d] = (float)(acc / l);
      }
    }
  return O;
}

}  // namespace

int main() {
  using namespace ctk;

  // ---------------------------------------------------------------- GEMM
  {
    // Odd sizes for the kernels that handle any shape.
    const int M = 37, N = 45, K = 29;
    auto A = randn((size_t)M * K, 1), B = randn((size_t)K * N, 2);
    auto ref = ref_gemm(M, N, K, A, B);
    for (auto algo : {GemmAlgo::Naive, GemmAlgo::SmemTiled}) {
      std::vector<float> C((size_t)M * N, NAN);
      sgemm(algo, M, N, K, A.data(), B.data(), C.data());
      check("sgemm " + std::string(name(algo)) + " 37x45x29", C, ref, 1e-5);
    }
  }
  {
    const int M = 256, N = 128, K = 40;
    auto A = randn((size_t)M * K, 3), B = randn((size_t)K * N, 4);
    auto ref = ref_gemm(M, N, K, A, B);
    for (auto algo : {GemmAlgo::Naive, GemmAlgo::SmemTiled, GemmAlgo::RegTiled2D, GemmAlgo::Vectorized}) {
      std::vector<float> C((size_t)M * N, NAN);
      sgemm(algo, M, N, K, A.data(), B.data(), C.data());
      check("sgemm " + std::string(name(algo)) + " 256x128x40", C, ref, 1e-5);
    }
  }
  {
    const int M = 128, N = 256, K = 64;
    auto Af = randn((size_t)M * K, 5), Bf = randn((size_t)K * N, 6);
    std::vector<__half> Ah(Af.size()), Bh(Bf.size());
    for (size_t i = 0; i < Af.size(); ++i) { Ah[i] = __float2half(Af[i]); Af[i] = __half2float(Ah[i]); }
    for (size_t i = 0; i < Bf.size(); ++i) { Bh[i] = __float2half(Bf[i]); Bf[i] = __half2float(Bh[i]); }
    auto ref = ref_gemm(M, N, K, Af, Bf);
    std::vector<float> C((size_t)M * N, NAN);
    hgemm_wmma(M, N, K, Ah.data(), Bh.data(), C.data());
    check("hgemm wmma 128x256x64", C, ref, 1e-5);
  }

  // ---------------------------------------------------------------- softmax
  for (auto shape : {std::pair<int, int>{5, 300}, {3, 1024}, {4, 7}}) {
    const int rows = shape.first, cols = shape.second;
    auto x = randn((size_t)rows * cols, 7, 4.0f);
    x[0] = 60.0f;  // large values must not overflow
    auto ref = ref_softmax(rows, cols, x);
    for (auto algo : {SoftmaxAlgo::Naive, SoftmaxAlgo::BlockReduce, SoftmaxAlgo::Online}) {
      std::vector<float> y(x.size(), NAN);
      softmax(algo, rows, cols, x.data(), y.data());
      check("softmax " + std::string(name(algo)) + " " + std::to_string(rows) + "x" + std::to_string(cols),
            y, ref, 1e-6);
    }
  }

  // ---------------------------------------------------------------- layernorm
  for (auto shape : {std::pair<int, int>{6, 384}, {9, 128}, {3, 2048}}) {
    const int rows = shape.first, cols = shape.second;
    auto x = randn((size_t)rows * cols, 8, 3.0f);
    for (auto& v : x) v += 5.0f;  // non-zero mean
    auto g = randn(cols, 9), b = randn(cols, 10);
    auto ref = ref_layernorm(rows, cols, x, g, b, 1e-5f);
    for (auto algo : {LayerNormAlgo::Naive, LayerNormAlgo::BlockReduce, LayerNormAlgo::WarpRegisters}) {
      std::vector<float> y(x.size(), NAN);
      layernorm(algo, rows, cols, x.data(), g.data(), b.data(), y.data(), 1e-5f);
      check("layernorm " + std::string(name(algo)) + " " + std::to_string(rows) + "x" + std::to_string(cols),
            y, ref, 1e-5);
    }
  }
  {
    const int rows = 4, cols = 77;  // odd width: only the general kernels
    auto x = randn((size_t)rows * cols, 11), g = randn(cols, 12), b = randn(cols, 13);
    auto ref = ref_layernorm(rows, cols, x, g, b, 1e-5f);
    for (auto algo : {LayerNormAlgo::Naive, LayerNormAlgo::BlockReduce}) {
      std::vector<float> y(x.size(), NAN);
      layernorm(algo, rows, cols, x.data(), g.data(), b.data(), y.data(), 1e-5f);
      check("layernorm " + std::string(name(algo)) + " 4x77", y, ref, 1e-5);
    }
  }

  // ---------------------------------------------------------------- attention
  for (bool causal : {false, true}) {
    const int BH = 2, N = 96, D = 64;
    auto Q = randn((size_t)BH * N * D, 14), K = randn((size_t)BH * N * D, 15), V = randn((size_t)BH * N * D, 16);
    auto ref = ref_attention(BH, N, D, Q, K, V, causal);
    for (auto algo : {AttnAlgo::Naive, AttnAlgo::Flash}) {
      std::vector<float> O(Q.size(), NAN);
      std::vector<float> ws(attention_workspace_bytes(algo, BH, N) / sizeof(float) + 1);
      attention(algo, BH, N, D, Q.data(), K.data(), V.data(), O.data(), causal, ws.data());
      check(std::string("attention ") + name(algo) + (causal ? " causal" : "") + " 2x96x64", O, ref, 1e-5);
    }
  }

  // ---------------------------------------------------------------- shape checks
  {
    bool threw = false;
    try {
      std::vector<float> a(100 * 100), c(100 * 100);
      sgemm(GemmAlgo::Vectorized, 100, 100, 100, a.data(), a.data(), c.data());
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw) ++g_failures;
    std::printf("%-46s %s\n", "unsupported shape is rejected", threw ? "PASS" : "FAIL");
  }

  std::printf("\n%s (%d failure%s)\n", g_failures ? "FAILED" : "ALL PASSED", g_failures,
              g_failures == 1 ? "" : "s");
  return g_failures ? 1 : 0;
}
