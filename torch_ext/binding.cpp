// binding.cpp - exposes the kernels to PyTorch for testing and benchmarking.
// Built on the fly by torch_ext/ctk_ext.py with torch.utils.cpp_extension.load.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <string>

#include "ctk/ctk.h"

namespace {

cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }

void check_cuda(const torch::Tensor& t, const char* what, torch::ScalarType dtype) {
  TORCH_CHECK(t.is_cuda(), what, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), what, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == dtype, what, " has the wrong dtype");
}

ctk::GemmAlgo gemm_algo(const std::string& s) {
  if (s == "naive") return ctk::GemmAlgo::Naive;
  if (s == "smem_tiled") return ctk::GemmAlgo::SmemTiled;
  if (s == "reg_tiled_2d") return ctk::GemmAlgo::RegTiled2D;
  if (s == "vectorized") return ctk::GemmAlgo::Vectorized;
  TORCH_CHECK(false, "unknown gemm algo: ", s);
}

ctk::SoftmaxAlgo softmax_algo(const std::string& s) {
  if (s == "naive") return ctk::SoftmaxAlgo::Naive;
  if (s == "block_reduce") return ctk::SoftmaxAlgo::BlockReduce;
  if (s == "online") return ctk::SoftmaxAlgo::Online;
  TORCH_CHECK(false, "unknown softmax algo: ", s);
}

ctk::LayerNormAlgo layernorm_algo(const std::string& s) {
  if (s == "naive") return ctk::LayerNormAlgo::Naive;
  if (s == "block_reduce") return ctk::LayerNormAlgo::BlockReduce;
  if (s == "warp_registers") return ctk::LayerNormAlgo::WarpRegisters;
  TORCH_CHECK(false, "unknown layernorm algo: ", s);
}

ctk::AttnAlgo attn_algo(const std::string& s) {
  if (s == "naive") return ctk::AttnAlgo::Naive;
  if (s == "flash") return ctk::AttnAlgo::Flash;
  TORCH_CHECK(false, "unknown attention algo: ", s);
}

torch::Tensor sgemm(torch::Tensor a, torch::Tensor b, const std::string& algo) {
  check_cuda(a, "a", torch::kFloat32);
  check_cuda(b, "b", torch::kFloat32);
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "sgemm needs a[M,K] and b[K,N]");
  const int M = a.size(0), K = a.size(1), N = b.size(1);
  auto c = torch::empty({M, N}, a.options());
  ctk::sgemm(gemm_algo(algo), M, N, K, a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), stream());
  return c;
}

torch::Tensor hgemm_wmma(torch::Tensor a, torch::Tensor b) {
  check_cuda(a, "a", torch::kFloat16);
  check_cuda(b, "b", torch::kFloat16);
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "hgemm needs a[M,K] and b[K,N]");
  const int M = a.size(0), K = a.size(1), N = b.size(1);
  auto c = torch::empty({M, N}, a.options().dtype(torch::kFloat32));
  ctk::hgemm_wmma(M, N, K, reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
                  reinterpret_cast<const __half*>(b.data_ptr<at::Half>()), c.data_ptr<float>(), stream());
  return c;
}

torch::Tensor softmax(torch::Tensor x, const std::string& algo) {
  check_cuda(x, "x", torch::kFloat32);
  TORCH_CHECK(x.dim() >= 1, "softmax needs at least 1 dim");
  const int cols = x.size(-1);
  const int rows = x.numel() / cols;
  auto y = torch::empty_like(x);
  ctk::softmax(softmax_algo(algo), rows, cols, x.data_ptr<float>(), y.data_ptr<float>(), stream());
  return y;
}

torch::Tensor layernorm(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, double eps,
                        const std::string& algo) {
  check_cuda(x, "x", torch::kFloat32);
  check_cuda(gamma, "gamma", torch::kFloat32);
  check_cuda(beta, "beta", torch::kFloat32);
  const int cols = x.size(-1);
  TORCH_CHECK(gamma.numel() == cols && beta.numel() == cols, "gamma/beta must match the last dim");
  const int rows = x.numel() / cols;
  auto y = torch::empty_like(x);
  ctk::layernorm(layernorm_algo(algo), rows, cols, x.data_ptr<float>(), gamma.data_ptr<float>(),
                 beta.data_ptr<float>(), y.data_ptr<float>(), static_cast<float>(eps), stream());
  return y;
}

// q, k, v: [B, H, N, D] (or any [..., N, D]) float32, contiguous.
torch::Tensor attention(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal, const std::string& algo) {
  check_cuda(q, "q", torch::kFloat32);
  check_cuda(k, "k", torch::kFloat32);
  check_cuda(v, "v", torch::kFloat32);
  TORCH_CHECK(q.sizes() == k.sizes() && q.sizes() == v.sizes(), "q, k, v must have the same shape");
  TORCH_CHECK(q.dim() >= 2, "attention needs [..., N, D]");
  const int D = q.size(-1), N = q.size(-2);
  const int BH = q.numel() / ((int64_t)N * D);
  const auto a = attn_algo(algo);
  auto o = torch::empty_like(q);
  torch::Tensor ws;
  float* ws_ptr = nullptr;
  const size_t ws_bytes = ctk::attention_workspace_bytes(a, BH, N);
  if (ws_bytes) {
    ws = torch::empty({(int64_t)(ws_bytes / sizeof(float))}, q.options());
    ws_ptr = ws.data_ptr<float>();
  }
  ctk::attention(a, BH, N, D, q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), o.data_ptr<float>(),
                 causal, ws_ptr, stream());
  return o;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Hand-written CUDA transformer kernels";
  m.def("sgemm", &sgemm, "FP32 GEMM", py::arg("a"), py::arg("b"), py::arg("algo") = "vectorized");
  m.def("hgemm_wmma", &hgemm_wmma, "FP16 GEMM on tensor cores (FP32 out)", py::arg("a"), py::arg("b"));
  m.def("softmax", &softmax, "Row softmax over the last dim", py::arg("x"), py::arg("algo") = "online");
  m.def("layernorm", &layernorm, "LayerNorm over the last dim", py::arg("x"), py::arg("gamma"), py::arg("beta"),
        py::arg("eps") = 1e-5, py::arg("algo") = "warp_registers");
  m.def("attention", &attention, "Scaled dot-product attention", py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("causal") = false, py::arg("algo") = "flash");
}
