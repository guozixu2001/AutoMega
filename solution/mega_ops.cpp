#include <torch/extension.h>

void qwen35_token(torch::Tensor token,
                  torch::Tensor position,
                  torch::Tensor ptrs,
                  torch::Tensor layer_types,
                  torch::Tensor hidden,
                  torch::Tensor residual,
                  torch::Tensor normed,
                  torch::Tensor qkv,
                  torch::Tensor zbuf,
                  torch::Tensor abuf,
                  torch::Tensor attn,
                  torch::Tensor mlp_gate,
                  torch::Tensor mlp_up,
                  torch::Tensor conv_cache,
                  torch::Tensor recurrent_cache,
                  torch::Tensor key_cache,
                  torch::Tensor value_cache,
                  torch::Tensor partial_vals,
                  torch::Tensor partial_idxs,
                  torch::Tensor out_token);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qwen35_token", &qwen35_token, "Naive full-token Qwen3.5-0.8B CUDA path");
}
