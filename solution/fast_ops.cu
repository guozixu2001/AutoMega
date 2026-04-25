#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

namespace {

constexpr int kThreads = 256;

template <typename scalar_t>
__device__ __forceinline__ float to_float_device(scalar_t x) {
  return static_cast<float>(x);
}

template <>
__device__ __forceinline__ float to_float_device<c10::Half>(c10::Half x) {
  return __half2float(*reinterpret_cast<__half*>(&x));
}

template <>
__device__ __forceinline__ float to_float_device<c10::BFloat16>(c10::BFloat16 x) {
  return __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&x));
}

template <typename scalar_t>
__global__ void argmax_last_token_kernel(const scalar_t* __restrict__ logits,
                                         int64_t vocab_size,
                                         int64_t* __restrict__ output) {
  __shared__ float best_vals[kThreads];
  __shared__ int64_t best_idxs[kThreads];

  float best_val = -INFINITY;
  int64_t best_idx = 0;

  for (int64_t idx = threadIdx.x; idx < vocab_size; idx += blockDim.x) {
    float value = to_float_device(logits[idx]);
    if (value > best_val || (value == best_val && idx < best_idx)) {
      best_val = value;
      best_idx = idx;
    }
  }

  best_vals[threadIdx.x] = best_val;
  best_idxs[threadIdx.x] = best_idx;
  __syncthreads();

  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      float other_val = best_vals[threadIdx.x + stride];
      int64_t other_idx = best_idxs[threadIdx.x + stride];
      if (other_val > best_vals[threadIdx.x] ||
          (other_val == best_vals[threadIdx.x] && other_idx < best_idxs[threadIdx.x])) {
        best_vals[threadIdx.x] = other_val;
        best_idxs[threadIdx.x] = other_idx;
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    output[0] = best_idxs[0];
  }
}

}  // namespace

void argmax_last_token_out(torch::Tensor logits, torch::Tensor output) {
  TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
  TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");
  TORCH_CHECK(output.scalar_type() == torch::kInt64, "output must be int64");
  TORCH_CHECK(output.numel() >= 1, "output must have at least one element");
  TORCH_CHECK(logits.dim() == 3, "logits must have shape [batch, seq, vocab]");
  TORCH_CHECK(logits.size(0) == 1, "only batch=1 is supported");
  TORCH_CHECK(logits.size(1) >= 1, "logits sequence dimension must be non-empty");
  TORCH_CHECK(logits.is_contiguous(), "logits must be contiguous");

  const c10::cuda::CUDAGuard device_guard(logits.device());
  const int64_t vocab_size = logits.size(2);
  const int64_t offset = (logits.size(1) - 1) * vocab_size;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, logits.scalar_type(),
      "argmax_last_token_out", [&] {
        argmax_last_token_kernel<scalar_t><<<1, kThreads, 0, stream>>>(
            logits.data_ptr<scalar_t>() + offset, vocab_size, output.data_ptr<int64_t>());
      });

  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
