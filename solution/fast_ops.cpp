#include <torch/extension.h>

void argmax_last_token_out(torch::Tensor logits, torch::Tensor output);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("argmax_last_token_out", &argmax_last_token_out,
        "Argmax over the final token logits into a preallocated int64 output");
}
