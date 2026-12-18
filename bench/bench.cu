// bench.cu - standalone benchmark and correctness check for every kernel.
//
//   ./build/bench                      # everything, default sizes
//   ./build/bench --op gemm --sizes 1024,2048
//   ./build/bench --op gemm --sizes 2048 --algo vectorized --iters 1 --warmup 1   # for ncu
//
// GEMM results are checked against cuBLAS and timed next to it. Softmax and
// layernorm are checked against a double-precision CPU reference. Attention is
// checked against a CPU reference on a small shape and flash vs naive on the
// benchmark shapes. Times are the median of --iters runs measured with CUDA
// events after --warmup runs.
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "ctk/ctk.h"

#define CUBLAS_CHECK(expr)                                                       \
  do {                                                                           \
    cublasStatus_t st__ = (expr);                                                \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                         \
      std::fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st__, __FILE__, __LINE__); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

#define CK(expr)                                                                 \
  do {                                                                           \
    cudaError_t e__ = (expr);                                                    \
    if (e__ != cudaSuccess) {                                                    \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

namespace {

struct Options {
  std::string op = "all";
  std::string algo;  // empty: all
  std::vector<int> sizes = {1024, 2048, 4096};
  int iters = 20;
  int warmup = 3;
  std::string csv;
  bool quick = false;
};

struct Row {
  std::string op, algo, shape;
  double ms = 0, gflops = 0, gbps = 0, rel_err = 0;
  std::string reference, status;
};

std::vector<Row> g_rows;
Options g_opt;

bool want(const std::string& algo) { return g_opt.algo.empty() || g_opt.algo == algo; }

template <class T>
struct DevBuf {
  T* p = nullptr;
  size_t n = 0;
  explicit DevBuf(size_t count) : n(count) { CK(cudaMalloc(&p, count * sizeof(T))); }
  ~DevBuf() { cudaFree(p); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void upload(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
  std::vector<T> download() const {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

std::vector<float> randn(size_t n, unsigned seed, float scale = 1.0f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<float> v(n);
  for (auto& x : v) x = d(rng);
  return v;
}

double rel_err(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 1e-30;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i])) return INFINITY;
    num = std::max(num, std::fabs((double)a[i] - b[i]));
    den = std::max(den, std::fabs((double)b[i]));
  }
  return num / den;
}

// Median time in ms of `fn` over g_opt.iters runs.
double time_ms(const std::function<void()>& fn) {
  for (int i = 0; i < g_opt.warmup; ++i) fn();
  CK(cudaDeviceSynchronize());
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  std::vector<float> t;
  for (int i = 0; i < std::max(1, g_opt.iters); ++i) {
    CK(cudaEventRecord(a));
    fn();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    t.push_back(ms);
  }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

void add(Row r, double tol) {
  if (r.status.empty()) r.status = (r.rel_err <= tol) ? "PASS" : "FAIL";
  std::printf("%-10s %-16s %-22s %10.4f ms %9.1f GFLOP/s %8.1f GB/s  err=%.2e vs %-8s %s\n", r.op.c_str(),
              r.algo.c_str(), r.shape.c_str(), r.ms, r.gflops, r.gbps, r.rel_err, r.reference.c_str(),
              r.status.c_str());
  std::fflush(stdout);
  g_rows.push_back(r);
}

// ------------------------------------------------------------------ bandwidth
__global__ void copy_kernel(const float4* __restrict__ in, float4* __restrict__ out, size_t n4) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x)
    out[i] = in[i];
}

void bench_bandwidth() {
  const size_t bytes = size_t(256) << 20;
  DevBuf<float> a(bytes / 4), b(bytes / 4);
  CK(cudaMemset(a.p, 0, bytes));
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  {
    Row r{"bandwidth", "copy_kernel", "256MiB"};
    r.ms = time_ms([&] {
      copy_kernel<<<sms * 8, 256>>>(reinterpret_cast<const float4*>(a.p), reinterpret_cast<float4*>(b.p),
                                    bytes / 16);
    });
    r.gbps = 2.0 * bytes / (r.ms * 1e-3) / 1e9;
    r.reference = "-";
    r.status = "OK";
    add(r, 0);
  }
  {
    Row r{"bandwidth", "cudaMemcpyD2D", "256MiB"};
    r.ms = time_ms([&] { CK(cudaMemcpyAsync(b.p, a.p, bytes, cudaMemcpyDeviceToDevice)); });
    r.gbps = 2.0 * bytes / (r.ms * 1e-3) / 1e9;
    r.reference = "-";
    r.status = "OK";
    add(r, 0);
  }
}

// ------------------------------------------------------------------ GEMM
void bench_gemm(cublasHandle_t handle) {
  using ctk::GemmAlgo;
  for (int n : g_opt.sizes) {
    const int M = n, N = n, K = n;
    const std::string shape = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
    const double flop = 2.0 * M * N * K;
    const double min_bytes = 4.0 * ((double)M * K + (double)K * N + (double)M * N);
    DevBuf<float> A((size_t)M * K), B((size_t)K * N), C((size_t)M * N), Cref((size_t)M * N);
    A.upload(randn(A.n, 1));
    B.upload(randn(B.n, 2));

    // Row-major C = A B is column-major C^T = B^T A^T.
    const float one = 1.0f, zero = 0.0f;
    auto run_cublas = [&] {
      CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B.p, N, A.p, K, &zero, Cref.p, N));
    };
    run_cublas();
    CK(cudaDeviceSynchronize());
    const auto ref = Cref.download();
    if (want("cublas")) {
      Row r{"sgemm", "cublas", shape};
      r.ms = time_ms(run_cublas);
      r.gflops = flop / (r.ms * 1e-3) / 1e9;
      r.gbps = min_bytes / (r.ms * 1e-3) / 1e9;
      r.reference = "-";
      r.status = "BASELINE";
      add(r, 0);
    }
    for (auto algo : {GemmAlgo::Naive, GemmAlgo::SmemTiled, GemmAlgo::RegTiled2D, GemmAlgo::Vectorized}) {
      if (!want(ctk::name(algo)) || !ctk::supports(algo, M, N, K)) continue;
      Row r{"sgemm", ctk::name(algo), shape};
      CK(cudaMemset(C.p, 0, C.n * sizeof(float)));
      ctk::sgemm(algo, M, N, K, A.p, B.p, C.p);
      CK(cudaDeviceSynchronize());
      r.rel_err = rel_err(C.download(), ref);
      r.ms = time_ms([&] { ctk::sgemm(algo, M, N, K, A.p, B.p, C.p); });
      r.gflops = flop / (r.ms * 1e-3) / 1e9;
      r.gbps = min_bytes / (r.ms * 1e-3) / 1e9;
      r.reference = "cublas";
      add(r, 1e-4);
    }
  }
}

void bench_hgemm(cublasHandle_t handle) {
  for (int n : g_opt.sizes) {
    const int M = n, N = n, K = n;
    if (!ctk::supports_hgemm_wmma(M, N, K)) continue;
    const std::string shape = std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
    const double flop = 2.0 * M * N * K;
    const double min_bytes = 2.0 * ((double)M * K + (double)K * N) + 4.0 * M * N;
    auto to_half = [](const std::vector<float>& v) {
      std::vector<__half> h(v.size());
      for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
      return h;
    };
    DevBuf<__half> A((size_t)M * K), B((size_t)K * N);
    DevBuf<float> C((size_t)M * N), Cref((size_t)M * N);
    A.upload(to_half(randn(A.n, 3)));
    B.upload(to_half(randn(B.n, 4)));
    const float one = 1.0f, zero = 0.0f;
    auto run_cublas = [&] {
      CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B.p, CUDA_R_16F, N, A.p,
                                CUDA_R_16F, K, &zero, Cref.p, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    };
    run_cublas();
    CK(cudaDeviceSynchronize());
    const auto ref = Cref.download();
    if (want("cublas_fp16")) {
      Row r{"hgemm", "cublas_fp16", shape};
      r.ms = time_ms(run_cublas);
      r.gflops = flop / (r.ms * 1e-3) / 1e9;
      r.gbps = min_bytes / (r.ms * 1e-3) / 1e9;
      r.reference = "-";
      r.status = "BASELINE";
      add(r, 0);
    }
    if (want("wmma")) {
      Row r{"hgemm", "wmma", shape};
      ctk::hgemm_wmma(M, N, K, A.p, B.p, C.p);
      CK(cudaDeviceSynchronize());
      r.rel_err = rel_err(C.download(), ref);
      r.ms = time_ms([&] { ctk::hgemm_wmma(M, N, K, A.p, B.p, C.p); });
      r.gflops = flop / (r.ms * 1e-3) / 1e9;
      r.gbps = min_bytes / (r.ms * 1e-3) / 1e9;
      r.reference = "cublas";
      add(r, 1e-3);
    }
  }
}

// ------------------------------------------------------------------ softmax / layernorm
std::vector<float> cpu_softmax(int rows, int cols, const std::vector<float>& x) {
  std::vector<float> y(x.size());
  for (int r = 0; r < rows; ++r) {
    const float* xr = &x[(size_t)r * cols];
    double m = -INFINITY, s = 0;
    for (int c = 0; c < cols; ++c) m = std::max(m, (double)xr[c]);
    for (int c = 0; c < cols; ++c) s += std::exp(xr[c] - m);
    for (int c = 0; c < cols; ++c) y[(size_t)r * cols + c] = (float)(std::exp(xr[c] - m) / s);
  }
  return y;
}

void bench_softmax() {
  using ctk::SoftmaxAlgo;
  std::vector<std::pair<int, int>> shapes = {{4096, 1024}, {8192, 2048}, {4096, 8192}};
  if (g_opt.quick) shapes = {{1024, 1024}};
  for (const auto& sh : shapes) {
    const int rows = sh.first, cols = sh.second;
    const std::string shape = std::to_string(rows) + "x" + std::to_string(cols);
    const double bytes = 2.0 * rows * cols * 4;
    const auto hx = randn((size_t)rows * cols, 5, 3.0f);
    const auto ref = cpu_softmax(rows, cols, hx);
    DevBuf<float> x(hx.size()), y(hx.size());
    x.upload(hx);
    for (auto algo : {SoftmaxAlgo::Naive, SoftmaxAlgo::BlockReduce, SoftmaxAlgo::Online}) {
      if (!want(ctk::name(algo))) continue;
      Row r{"softmax", ctk::name(algo), shape};
      ctk::softmax(algo, rows, cols, x.p, y.p);
      CK(cudaDeviceSynchronize());
      r.rel_err = rel_err(y.download(), ref);
      r.ms = time_ms([&] { ctk::softmax(algo, rows, cols, x.p, y.p); });
      r.gbps = bytes / (r.ms * 1e-3) / 1e9;
      r.reference = "cpu_fp64";
      // The naive kernel sums each row serially in FP32, so its rounding error grows with the
      // row length; the tree reductions in the other two stay near 1e-7. See docs/kernels.md.
      add(r, algo == SoftmaxAlgo::Naive ? 1e-4 : 1e-5);
    }
  }
}

std::vector<float> cpu_layernorm(int rows, int cols, const std::vector<float>& x, const std::vector<float>& g,
                                 const std::vector<float>& b, float eps) {
  std::vector<float> y(x.size());
  for (int r = 0; r < rows; ++r) {
    const float* xr = &x[(size_t)r * cols];
    double mean = 0, var = 0;
    for (int c = 0; c < cols; ++c) mean += xr[c];
    mean /= cols;
    for (int c = 0; c < cols; ++c) var += (xr[c] - mean) * (xr[c] - mean);
    var /= cols;
    const double rstd = 1.0 / std::sqrt(var + eps);
    for (int c = 0; c < cols; ++c) y[(size_t)r * cols + c] = (float)((xr[c] - mean) * rstd * g[c] + b[c]);
  }
  return y;
}

void bench_layernorm() {
  using ctk::LayerNormAlgo;
  std::vector<std::pair<int, int>> shapes = {{8192, 768}, {8192, 1024}, {16384, 2048}};
  if (g_opt.quick) shapes = {{1024, 768}};
  const float eps = 1e-5f;
  for (const auto& sh : shapes) {
    const int rows = sh.first, cols = sh.second;
    const std::string shape = std::to_string(rows) + "x" + std::to_string(cols);
    const double bytes = 2.0 * rows * cols * 4 + 2.0 * cols * 4;
    auto hx = randn((size_t)rows * cols, 6, 2.0f);
    for (auto& v : hx) v += 1.0f;
    const auto hg = randn(cols, 7), hb = randn(cols, 8);
    const auto ref = cpu_layernorm(rows, cols, hx, hg, hb, eps);
    DevBuf<float> x(hx.size()), y(hx.size()), g(cols), b(cols);
    x.upload(hx);
    g.upload(hg);
    b.upload(hb);
    for (auto algo : {LayerNormAlgo::Naive, LayerNormAlgo::BlockReduce, LayerNormAlgo::WarpRegisters}) {
      if (!want(ctk::name(algo)) || !ctk::supports(algo, rows, cols)) continue;
      Row r{"layernorm", ctk::name(algo), shape};
      ctk::layernorm(algo, rows, cols, x.p, g.p, b.p, y.p, eps);
      CK(cudaDeviceSynchronize());
      r.rel_err = rel_err(y.download(), ref);
      r.ms = time_ms([&] { ctk::layernorm(algo, rows, cols, x.p, g.p, b.p, y.p, eps); });
      r.gbps = bytes / (r.ms * 1e-3) / 1e9;
      r.reference = "cpu_fp64";
      add(r, 1e-4);
    }
  }
}

// ------------------------------------------------------------------ attention
std::vector<float> cpu_attention(int BH, int N, int D, const std::vector<float>& Q, const std::vector<float>& K,
                                 const std::vector<float>& V, bool causal) {
  std::vector<float> O((size_t)BH * N * D);
  std::vector<double> s(N);
  const double scale = 1.0 / std::sqrt((double)D);
  for (int b = 0; b < BH; ++b)
    for (int i = 0; i < N; ++i) {
      double m = -INFINITY, l = 0;
      for (int j = 0; j < N; ++j) {
        double acc = 0;
        for (int d = 0; d < D; ++d) acc += (double)Q[((size_t)b * N + i) * D + d] * K[((size_t)b * N + j) * D + d];
        s[j] = (causal && j > i) ? -INFINITY : acc * scale;
        m = std::max(m, s[j]);
      }
      for (int j = 0; j < N; ++j) { s[j] = std::exp(s[j] - m); l += s[j]; }
      for (int d = 0; d < D; ++d) {
        double acc = 0;
        for (int j = 0; j < N; ++j) acc += s[j] * V[((size_t)b * N + j) * D + d];
        O[((size_t)b * N + i) * D + d] = (float)(acc / l);
      }
    }
  return O;
}

void bench_attention() {
  using ctk::AttnAlgo;
  const int D = 64;
  // Small shape checked against the CPU.
  for (bool causal : {false, true}) {
    const int BH = 2, N = 128;
    const auto hq = randn((size_t)BH * N * D, 9), hk = randn((size_t)BH * N * D, 10),
               hv = randn((size_t)BH * N * D, 11);
    const auto ref = cpu_attention(BH, N, D, hq, hk, hv, causal);
    DevBuf<float> q(hq.size()), k(hk.size()), v(hv.size()), o(hq.size());
    DevBuf<float> ws(ctk::attention_workspace_bytes(AttnAlgo::Naive, BH, N) / 4);
    q.upload(hq); k.upload(hk); v.upload(hv);
    for (auto algo : {AttnAlgo::Naive, AttnAlgo::Flash}) {
      if (!want(ctk::name(algo))) continue;
      ctk::attention(algo, BH, N, D, q.p, k.p, v.p, o.p, causal, ws.p);
      CK(cudaDeviceSynchronize());
      Row r{"attn_check", ctk::name(algo), "2x128x64" + std::string(causal ? "_causal" : "")};
      r.rel_err = rel_err(o.download(), ref);
      r.reference = "cpu_fp64";
      r.ms = 0;
      add(r, 1e-4);
    }
  }
  // Benchmark shapes: batch 4 x 8 heads.
  std::vector<int> lens = {512, 1024, 2048};
  if (g_opt.quick) lens = {512};
  const int BH = 32;
  for (int N : lens)
    for (bool causal : {false, true}) {
      const std::string shape = "32x" + std::to_string(N) + "x64" + (causal ? "_causal" : "");
      const double flop = 4.0 * BH * (double)N * N * D * (causal ? 0.5 : 1.0);
      const double min_bytes = 4.0 * 4.0 * BH * N * D;
      DevBuf<float> q((size_t)BH * N * D), k(q.n), v(q.n), o(q.n), o_ref(q.n);
      DevBuf<float> ws(ctk::attention_workspace_bytes(AttnAlgo::Naive, BH, N) / 4);
      q.upload(randn(q.n, 12)); k.upload(randn(k.n, 13)); v.upload(randn(v.n, 14));
      ctk::attention(AttnAlgo::Naive, BH, N, D, q.p, k.p, v.p, o_ref.p, causal, ws.p);
      CK(cudaDeviceSynchronize());
      const auto ref = o_ref.download();
      for (auto algo : {AttnAlgo::Naive, AttnAlgo::Flash}) {
        if (!want(ctk::name(algo))) continue;
        Row r{"attention", ctk::name(algo), shape};
        ctk::attention(algo, BH, N, D, q.p, k.p, v.p, o.p, causal, ws.p);
        CK(cudaDeviceSynchronize());
        r.rel_err = rel_err(o.download(), ref);
        r.ms = time_ms([&] { ctk::attention(algo, BH, N, D, q.p, k.p, v.p, o.p, causal, ws.p); });
        r.gflops = flop / (r.ms * 1e-3) / 1e9;
        r.gbps = min_bytes / (r.ms * 1e-3) / 1e9;
        r.reference = algo == AttnAlgo::Naive ? "-" : "naive";
        if (algo == AttnAlgo::Naive) r.status = "BASELINE";
        add(r, 1e-4);
      }
    }
}

std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) v.push_back(std::stoi(item));
  return v;
}

void usage() {
  std::printf(
      "usage: bench [--op all|gemm|hgemm|softmax|layernorm|attention|bandwidth] [--algo NAME]\n"
      "             [--sizes 1024,2048,4096] [--iters N] [--warmup N] [--csv FILE] [--quick]\n");
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { usage(); std::exit(2); }
      return argv[++i];
    };
    if (a == "--op") g_opt.op = next();
    else if (a == "--algo") g_opt.algo = next();
    else if (a == "--sizes") g_opt.sizes = parse_ints(next());
    else if (a == "--iters") g_opt.iters = std::stoi(next());
    else if (a == "--warmup") g_opt.warmup = std::stoi(next());
    else if (a == "--csv") g_opt.csv = next();
    else if (a == "--quick") { g_opt.quick = true; g_opt.sizes = {1024}; }
    else { usage(); return a == "--help" || a == "-h" ? 0 : 2; }
  }

  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  int rt = 0, drv = 0;
  CK(cudaRuntimeGetVersion(&rt));
  CK(cudaDriverGetVersion(&drv));
  std::printf("# device: %s (sm_%d%d, %d SMs), CUDA runtime %d, driver %d\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount, rt, drv);

  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  const std::string op = g_opt.op;
  try {
    if (op == "all" || op == "bandwidth") bench_bandwidth();
    if (op == "all" || op == "gemm") bench_gemm(handle);
    if (op == "all" || op == "hgemm") bench_hgemm(handle);
    if (op == "all" || op == "softmax") bench_softmax();
    if (op == "all" || op == "layernorm") bench_layernorm();
    if (op == "all" || op == "attention") bench_attention();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  CUBLAS_CHECK(cublasDestroy(handle));

  int failures = 0;
  for (const auto& r : g_rows) failures += (r.status == "FAIL");
  if (!g_opt.csv.empty()) {
    std::ofstream f(g_opt.csv);
    f << "device,op,algo,shape,ms,gflops,gbps,rel_err,reference,status\n";
    for (const auto& r : g_rows)
      f << '"' << prop.name << "\"," << r.op << ',' << r.algo << ',' << r.shape << ',' << r.ms << ',' << r.gflops
        << ',' << r.gbps << ',' << r.rel_err << ',' << r.reference << ',' << r.status << '\n';
    std::printf("# wrote %s\n", g_opt.csv.c_str());
  }
  std::printf("# %d check(s) failed\n", failures);
  return failures ? 1 : 0;
}
