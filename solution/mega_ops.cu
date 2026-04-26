#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cooperative_groups.h>
#include <stdint.h>

namespace {
namespace cg = cooperative_groups;

constexpr int H = 1024;
constexpr int LAYERS = 24;
constexpr int INTER = 3584;
constexpr int VOCAB = 248320;
constexpr int LIN_QKV = 6144;
constexpr int LIN_V = 2048;
constexpr int LIN_HEADS = 16;
constexpr int LIN_D = 128;
constexpr int FULL_HEADS = 8;
constexpr int KV_HEADS = 2;
constexpr int HEAD_D = 256;
constexpr int ROT_D = 64;
constexpr int MAX_SEQ = 128;
constexpr int GRID_BLOCKS = 82;
constexpr int THREADS_PER_BLOCK = 512;
constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
constexpr float EPS = 1.0e-6f;

__device__ __constant__ float ROPE_INV_FREQ[ROT_D / 2] = {
    1.000000000e+00f, 6.042963902e-01f, 3.651741273e-01f, 2.206734069e-01f,
    1.333521432e-01f, 8.058421878e-02f, 4.869675252e-02f, 2.942727176e-02f,
    1.778279410e-02f, 1.074607828e-02f, 6.493816316e-03f, 3.924189758e-03f,
    2.371373706e-03f, 1.433012570e-03f, 8.659643234e-04f, 5.232991147e-04f,
    3.162277660e-04f, 1.910952975e-04f, 1.154781985e-04f, 6.978305849e-05f,
    4.216965034e-05f, 2.548296748e-05f, 1.539926526e-05f, 9.305720409e-06f,
    5.623413252e-06f, 3.398208329e-06f, 2.053525026e-06f, 1.240937761e-06f,
    7.498942093e-07f, 4.531583638e-07f, 2.738419634e-07f, 1.654817100e-07f};

enum PtrSlot {
  EMBED = 0,
  FINAL_NORM = 1,
  LM_HEAD = 2,
  INPUT_LN = 3,
  POST_LN = INPUT_LN + LAYERS,
  MLP_GATE = POST_LN + LAYERS,
  MLP_UP = MLP_GATE + LAYERS,
  MLP_DOWN = MLP_UP + LAYERS,
  LIN_DT = MLP_DOWN + LAYERS,
  LIN_A_LOG = LIN_DT + LAYERS,
  LIN_CONV = LIN_A_LOG + LAYERS,
  LIN_NORM = LIN_CONV + LAYERS,
  LIN_OUT = LIN_NORM + LAYERS,
  LIN_QKV_W = LIN_OUT + LAYERS,
  LIN_Z = LIN_QKV_W + LAYERS,
  LIN_B = LIN_Z + LAYERS,
  LIN_A = LIN_B + LAYERS,
  FULL_Q = LIN_A + LAYERS,
  FULL_K = FULL_Q + LAYERS,
  FULL_V = FULL_K + LAYERS,
  FULL_O = FULL_V + LAYERS,
  FULL_QN = FULL_O + LAYERS,
  FULL_KN = FULL_QN + LAYERS,
  PTR_COUNT = FULL_KN + LAYERS
};

__device__ __forceinline__ float bf16_to_float(const void* base, int64_t idx) {
  const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(base);
  return __bfloat162float(p[idx]);
}

__device__ __forceinline__ uint4 load_bf16x8(const __nv_bfloat16* p) {
  uint4 out;
  asm volatile("ld.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
               : "l"(reinterpret_cast<const uint4*>(p)));
  return out;
}

__device__ __forceinline__ float dot_bf16x8_float(uint4 packed, const float* x, int base) {
  const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(&packed);
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    sum = fmaf(x[base + j], __bfloat162float(w[j]), sum);
  }
  return sum;
}

__device__ __forceinline__ const void* ptr_at(const int64_t* ptrs, int slot) {
  return reinterpret_cast<const void*>(static_cast<uintptr_t>(ptrs[slot]));
}

__device__ __forceinline__ float silu(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, offset);
  }
  return v;
}

__device__ float dot_bf16(const float* x, const void* w, int row, int n) {
  __shared__ float red[THREADS_PER_BLOCK];
  float sum = 0.0f;
  int64_t off = static_cast<int64_t>(row) * n;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    sum = fmaf(x[i], bf16_to_float(w, off + i), sum);
  }
  red[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
    __syncthreads();
  }
  return red[0];
}

__device__ void matvec_grid(float* out, const float* x, const void* w, int out_dim, int in_dim,
                            cg::grid_group grid) {
  const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(w);
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  for (int row = blockIdx.x * WARPS_PER_BLOCK + warp_id; row < out_dim;
       row += gridDim.x * WARPS_PER_BLOCK) {
    float sum = 0.0f;
    int64_t off = static_cast<int64_t>(row) * in_dim;
    for (int i = lane * 8; i < in_dim; i += 32 * 8) {
      sum += dot_bf16x8_float(load_bf16x8(wb + off + i), x, i);
    }
    sum = warp_sum(sum);
    if (lane == 0) out[row] = sum;
  }
  grid.sync();
}

__device__ void rmsnorm(float* out, const float* x, const void* w, int n) {
  __shared__ float red[THREADS_PER_BLOCK];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
  red[threadIdx.x] = ss;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
    __syncthreads();
  }
  float scale = rsqrtf(red[0] / static_cast<float>(n) + EPS);
  for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * scale * (1.0f + bf16_to_float(w, i));
  __syncthreads();
}

__device__ void rmsnorm_head(float* out, const float* x, const void* w, int base) {
  __shared__ float red[THREADS_PER_BLOCK];
  float ss = 0.0f;
  for (int i = threadIdx.x; i < HEAD_D; i += blockDim.x) ss = fmaf(x[base + i], x[base + i], ss);
  red[threadIdx.x] = ss;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) red[threadIdx.x] += red[threadIdx.x + stride];
    __syncthreads();
  }
  float scale = rsqrtf(red[0] / static_cast<float>(HEAD_D) + EPS);
  for (int i = threadIdx.x; i < HEAD_D; i += blockDim.x) out[base + i] = x[base + i] * scale * (1.0f + bf16_to_float(w, i));
  __syncthreads();
}

__device__ void apply_rope(float* q, float* k, int position) {
  constexpr int ROT_PAIRS = ROT_D / 2;
  constexpr int Q_PAIRS = FULL_HEADS * ROT_PAIRS;
  constexpr int K_PAIRS = KV_HEADS * ROT_PAIRS;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < Q_PAIRS + K_PAIRS;
       idx += blockDim.x * gridDim.x) {
    bool is_q = idx < Q_PAIRS;
    int local = is_q ? idx : idx - Q_PAIRS;
    int h = local / ROT_PAIRS;
    int i = local - h * ROT_PAIRS;
    int base = h * HEAD_D;
    float ang = static_cast<float>(position) * ROPE_INV_FREQ[i];
    float c = cosf(ang);
    float s = sinf(ang);
    float* buf = is_q ? q : k;
    int i0 = base + i;
    int i1 = base + i + ROT_PAIRS;
    float x0 = buf[i0], x1 = buf[i1];
    buf[i0] = x0 * c - x1 * s;
    buf[i1] = x1 * c + x0 * s;
  }
}

__device__ void run_mlp(int layer, const int64_t* ptrs, cg::grid_group grid, float* hidden,
                        float* residual, float* normed, float* gate, float* up) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) residual[i] = hidden[i];
  grid.sync();
  rmsnorm(normed, hidden, ptr_at(ptrs, POST_LN + layer), H);
  grid.sync();

  const void* gate_w = ptr_at(ptrs, MLP_GATE + layer);
  const void* up_w = ptr_at(ptrs, MLP_UP + layer);
  const void* down_w = ptr_at(ptrs, MLP_DOWN + layer);
  matvec_grid(gate, normed, gate_w, INTER, H, grid);
  matvec_grid(up, normed, up_w, INTER, H, grid);
  for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < INTER; j += blockDim.x * gridDim.x) {
    gate[j] = silu(gate[j]) * up[j];
  }
  grid.sync();
  matvec_grid(up, gate, down_w, H, INTER, grid);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) {
    hidden[i] = residual[i] + up[i];
  }
  grid.sync();
}

__device__ void run_linear_layer(int layer, const int64_t* ptrs, cg::grid_group grid, int position, float* hidden,
                                 float* residual, float* normed, float* qkv, float* zbuf,
                                 float* abuf, float* attn, float* mlp_gate, float* mlp_up,
                                 float* conv_cache, float* recurrent_cache) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) residual[i] = hidden[i];
  grid.sync();
  rmsnorm(normed, hidden, ptr_at(ptrs, INPUT_LN + layer), H);
  grid.sync();

  const void* qkv_w = ptr_at(ptrs, LIN_QKV_W + layer);
  const void* z_w = ptr_at(ptrs, LIN_Z + layer);
  const void* b_w = ptr_at(ptrs, LIN_B + layer);
  const void* a_w = ptr_at(ptrs, LIN_A + layer);
  const void* conv_w = ptr_at(ptrs, LIN_CONV + layer);
  const void* norm_w = ptr_at(ptrs, LIN_NORM + layer);
  const void* out_w = ptr_at(ptrs, LIN_OUT + layer);
  const void* dt_w = ptr_at(ptrs, LIN_DT + layer);
  const void* alog_w = ptr_at(ptrs, LIN_A_LOG + layer);

  matvec_grid(qkv, normed, qkv_w, LIN_QKV, H, grid);
  matvec_grid(zbuf, normed, z_w, LIN_V, H, grid);
  matvec_grid(abuf, normed, b_w, LIN_HEADS, H, grid);
  matvec_grid(abuf + LIN_HEADS, normed, a_w, LIN_HEADS, H, grid);

  float* conv = conv_cache + static_cast<int64_t>(layer) * LIN_QKV * 4;
  for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < LIN_QKV; c += blockDim.x * gridDim.x) {
    conv[c * 4 + 0] = conv[c * 4 + 1];
    conv[c * 4 + 1] = conv[c * 4 + 2];
    conv[c * 4 + 2] = conv[c * 4 + 3];
    conv[c * 4 + 3] = qkv[c];
    float v = 0.0f;
    for (int k = 0; k < 4; ++k) v = fmaf(conv[c * 4 + k], bf16_to_float(conv_w, c * 4 + k), v);
    qkv[c] = silu(v);
  }
  for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < LIN_HEADS; h += blockDim.x * gridDim.x) {
    mlp_gate[h] = 1.0f / (1.0f + __expf(-abuf[h]));
    float g = -__expf(bf16_to_float(alog_w, h)) * softplus(abuf[LIN_HEADS + h] + bf16_to_float(dt_w, h));
    mlp_gate[LIN_HEADS + h] = __expf(g);
  }
  grid.sync();

  float* state = recurrent_cache + static_cast<int64_t>(layer) * LIN_HEADS * LIN_D * LIN_D;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < LIN_HEADS * LIN_D;
       idx += blockDim.x * gridDim.x) {
    int h = idx / LIN_D;
    int v = idx - h * LIN_D;
    int qb = h * LIN_D;
    int kb = LIN_V + h * LIN_D;
    int vb = 2 * LIN_V + h * LIN_D;
    float qn = 0.0f;
    float kn = 0.0f;
    for (int d = 0; d < LIN_D; ++d) {
      qn = fmaf(qkv[qb + d], qkv[qb + d], qn);
      kn = fmaf(qkv[kb + d], qkv[kb + d], kn);
    }
    qn = rsqrtf(qn + EPS) * rsqrtf(static_cast<float>(LIN_D));
    kn = rsqrtf(kn + EPS);
    float beta = mlp_gate[h];
    float decay = mlp_gate[LIN_HEADS + h];
    float* s = state + h * LIN_D * LIN_D;
    float kv_mem = 0.0f;
    for (int d = 0; d < LIN_D; ++d) {
      float sv = s[d * LIN_D + v] * decay;
      s[d * LIN_D + v] = sv;
      kv_mem = fmaf(sv, qkv[kb + d] * kn, kv_mem);
    }
    float delta = (qkv[vb + v] - kv_mem) * beta;
    for (int d = 0; d < LIN_D; ++d) s[d * LIN_D + v] += qkv[kb + d] * kn * delta;
    float o = 0.0f;
    for (int d = 0; d < LIN_D; ++d) o = fmaf(s[d * LIN_D + v], qkv[qb + d] * qn, o);
    attn[h * LIN_D + v] = o;
  }
  grid.sync();

  if (blockIdx.x < LIN_HEADS) {
    __shared__ float lin_red[THREADS_PER_BLOCK];
    int h = blockIdx.x;
    int base = h * LIN_D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < LIN_D; d += blockDim.x) {
      ss = fmaf(attn[base + d], attn[base + d], ss);
    }
    lin_red[threadIdx.x] = ss;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) lin_red[threadIdx.x] += lin_red[threadIdx.x + stride];
      __syncthreads();
    }
    float scale = rsqrtf(lin_red[0] / static_cast<float>(LIN_D) + EPS);
    for (int d = threadIdx.x; d < LIN_D; d += blockDim.x) {
      attn[base + d] = attn[base + d] * scale * bf16_to_float(norm_w, d) * silu(zbuf[base + d]);
    }
  }
  grid.sync();
  matvec_grid(normed, attn, out_w, H, LIN_V, grid);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) {
    hidden[i] = residual[i] + normed[i];
  }
  grid.sync();

  run_mlp(layer, ptrs, grid, hidden, residual, normed, mlp_gate, mlp_up);
}

__device__ void run_full_layer(int layer, const int64_t* ptrs, cg::grid_group grid, int position, float* hidden,
                               float* residual, float* normed, float* qkv, float* zbuf,
                               float* attn, float* mlp_gate, float* mlp_up,
                               float* key_cache, float* value_cache) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) residual[i] = hidden[i];
  grid.sync();
  rmsnorm(normed, hidden, ptr_at(ptrs, INPUT_LN + layer), H);
  grid.sync();

  const void* qw = ptr_at(ptrs, FULL_Q + layer);
  const void* kw = ptr_at(ptrs, FULL_K + layer);
  const void* vw = ptr_at(ptrs, FULL_V + layer);
  const void* ow = ptr_at(ptrs, FULL_O + layer);
  matvec_grid(qkv, normed, qw, 2 * FULL_HEADS * HEAD_D, H, grid);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    for (int h = 0; h < FULL_HEADS; ++h) {
      for (int d = 0; d < HEAD_D; ++d) {
        attn[h * HEAD_D + d] = qkv[h * HEAD_D * 2 + d];
        attn[FULL_HEADS * HEAD_D + h * HEAD_D + d] = qkv[h * HEAD_D * 2 + HEAD_D + d];
      }
    }
    for (int i = 0; i < 2 * FULL_HEADS * HEAD_D; ++i) qkv[i] = attn[i];
  }
  grid.sync();
  matvec_grid(zbuf, normed, kw, KV_HEADS * HEAD_D, H, grid);
  matvec_grid(zbuf + KV_HEADS * HEAD_D, normed, vw, KV_HEADS * HEAD_D, H, grid);
  if (blockIdx.x < FULL_HEADS) {
    rmsnorm_head(qkv, qkv, ptr_at(ptrs, FULL_QN + layer), blockIdx.x * HEAD_D);
  } else if (blockIdx.x < FULL_HEADS + KV_HEADS) {
    int h = blockIdx.x - FULL_HEADS;
    rmsnorm_head(zbuf, zbuf, ptr_at(ptrs, FULL_KN + layer), h * HEAD_D);
  }
  grid.sync();
  apply_rope(qkv, zbuf, position);
  grid.sync();

  float* kc = key_cache + static_cast<int64_t>(layer) * MAX_SEQ * KV_HEADS * HEAD_D;
  float* vc = value_cache + static_cast<int64_t>(layer) * MAX_SEQ * KV_HEADS * HEAD_D;
  int pos = position < MAX_SEQ ? position : MAX_SEQ - 1;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < KV_HEADS * HEAD_D; i += blockDim.x * gridDim.x) {
    kc[pos * KV_HEADS * HEAD_D + i] = zbuf[i];
    vc[pos * KV_HEADS * HEAD_D + i] = zbuf[KV_HEADS * HEAD_D + i];
  }
  grid.sync();

  __shared__ float full_red[THREADS_PER_BLOCK];
  if (blockIdx.x < FULL_HEADS) {
    int h = blockIdx.x;
    int kvh = h / 4;
    float maxv = -INFINITY;
    for (int t = 0; t <= pos; ++t) {
      float s = 0.0f;
      for (int d = threadIdx.x; d < HEAD_D; d += blockDim.x) {
        s = fmaf(qkv[h * HEAD_D + d], kc[t * KV_HEADS * HEAD_D + kvh * HEAD_D + d], s);
      }
      full_red[threadIdx.x] = s;
      __syncthreads();
      for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) full_red[threadIdx.x] += full_red[threadIdx.x + stride];
        __syncthreads();
      }
      if (threadIdx.x == 0) {
        float score = full_red[0] * rsqrtf(static_cast<float>(HEAD_D));
        attn[h * MAX_SEQ + t] = score;
        maxv = fmaxf(maxv, score);
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      float denom = 0.0f;
      for (int t = 0; t <= pos; ++t) {
        float p = __expf(attn[h * MAX_SEQ + t] - maxv);
        attn[h * MAX_SEQ + t] = p;
        denom += p;
      }
      full_red[0] = 1.0f / denom;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < HEAD_D; d += blockDim.x) {
      float o = 0.0f;
      for (int t = 0; t <= pos; ++t) {
        o = fmaf(attn[h * MAX_SEQ + t] * full_red[0], vc[t * KV_HEADS * HEAD_D + kvh * HEAD_D + d], o);
      }
      zbuf[h * HEAD_D + d] = o * (1.0f / (1.0f + __expf(-qkv[FULL_HEADS * HEAD_D + h * HEAD_D + d])));
    }
  }
  grid.sync();
  matvec_grid(normed, zbuf, ow, H, FULL_HEADS * HEAD_D, grid);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) {
    hidden[i] = residual[i] + normed[i];
  }
  grid.sync();

  run_mlp(layer, ptrs, grid, hidden, residual, normed, mlp_gate, mlp_up);
}

__global__ void qwen35_token_kernel(const int64_t* token, const int64_t* position,
                                    const int64_t* ptrs, const int32_t* layer_types,
                                    float* hidden, float* residual, float* normed, float* qkv,
                                    float* zbuf, float* abuf, float* attn, float* mlp_gate,
                                    float* mlp_up, float* conv_cache, float* recurrent_cache,
                                    float* key_cache, float* value_cache, float* partial_vals,
                                    int64_t* partial_idxs, int64_t* out_token) {
  cg::grid_group grid = cg::this_grid();

  const void* embed = ptr_at(ptrs, EMBED);
  int64_t tok = token[0];
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < H; i += blockDim.x * gridDim.x) {
    hidden[i] = bf16_to_float(embed, tok * H + i);
  }
  grid.sync();

  int pos = static_cast<int>(position[0]);
  for (int layer = 0; layer < LAYERS; ++layer) {
    if (layer_types[layer] == 0) {
      run_linear_layer(layer, ptrs, grid, pos, hidden, residual, normed, qkv, zbuf, abuf, attn,
                       mlp_gate, mlp_up, conv_cache, recurrent_cache);
    } else {
      run_full_layer(layer, ptrs, grid, pos, hidden, residual, normed, qkv, zbuf, attn, mlp_gate,
                     mlp_up, key_cache, value_cache);
    }
  }

  rmsnorm(normed, hidden, ptr_at(ptrs, FINAL_NORM), H);
  grid.sync();

  const void* lm = ptr_at(ptrs, LM_HEAD);
  __shared__ float block_vals[WARPS_PER_BLOCK];
  __shared__ int64_t block_idxs[WARPS_PER_BLOCK];
  int warp_id = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  float best = -INFINITY;
  int64_t best_idx = 0;
  for (int v = blockIdx.x * WARPS_PER_BLOCK + warp_id; v < VOCAB;
       v += gridDim.x * WARPS_PER_BLOCK) {
    float score = 0.0f;
    int64_t off = static_cast<int64_t>(v) * H;
    for (int i = lane; i < H; i += 32) {
      score = fmaf(normed[i], bf16_to_float(lm, off + i), score);
    }
    score = warp_sum(score);
    if (lane == 0 && score > best) {
      best = score;
      best_idx = v;
    }
  }
  if (threadIdx.x == 0) {
    block_vals[0] = -INFINITY;
    block_idxs[0] = 0;
  }
  if (lane == 0) {
    block_vals[warp_id] = best;
    block_idxs[warp_id] = best_idx;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float bbest = block_vals[0];
    int64_t bidx = block_idxs[0];
    for (int i = 1; i < WARPS_PER_BLOCK; ++i) {
      if (block_vals[i] > bbest) {
        bbest = block_vals[i];
        bidx = block_idxs[i];
      }
    }
    partial_vals[blockIdx.x] = bbest;
    partial_idxs[blockIdx.x] = bidx;
  }
  grid.sync();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    float global_best = partial_vals[0];
    int64_t global_idx = partial_idxs[0];
    for (int b = 1; b < gridDim.x; ++b) {
      if (partial_vals[b] > global_best) {
        global_best = partial_vals[b];
        global_idx = partial_idxs[b];
      }
    }
    out_token[0] = global_idx;
  }
}

}  // namespace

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
                  torch::Tensor out_token) {
  TORCH_CHECK(token.is_cuda() && position.is_cuda() && ptrs.is_cuda(), "metadata tensors must be CUDA");
  TORCH_CHECK(out_token.is_cuda() && out_token.scalar_type() == torch::kInt64, "out_token must be CUDA int64");
  const c10::cuda::CUDAGuard guard(token.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto token_p = token.data_ptr<int64_t>();
  auto position_p = position.data_ptr<int64_t>();
  auto ptrs_p = ptrs.data_ptr<int64_t>();
  auto layer_types_p = layer_types.data_ptr<int32_t>();
  auto hidden_p = hidden.data_ptr<float>();
  auto residual_p = residual.data_ptr<float>();
  auto normed_p = normed.data_ptr<float>();
  auto qkv_p = qkv.data_ptr<float>();
  auto zbuf_p = zbuf.data_ptr<float>();
  auto abuf_p = abuf.data_ptr<float>();
  auto attn_p = attn.data_ptr<float>();
  auto mlp_gate_p = mlp_gate.data_ptr<float>();
  auto mlp_up_p = mlp_up.data_ptr<float>();
  auto conv_cache_p = conv_cache.data_ptr<float>();
  auto recurrent_cache_p = recurrent_cache.data_ptr<float>();
  auto key_cache_p = key_cache.data_ptr<float>();
  auto value_cache_p = value_cache.data_ptr<float>();
  auto partial_vals_p = partial_vals.data_ptr<float>();
  auto partial_idxs_p = partial_idxs.data_ptr<int64_t>();
  auto out_token_p = out_token.data_ptr<int64_t>();
  void* kernel_args[] = {
      &token_p, &position_p, &ptrs_p, &layer_types_p, &hidden_p, &residual_p,
      &normed_p, &qkv_p, &zbuf_p, &abuf_p, &attn_p, &mlp_gate_p, &mlp_up_p,
      &conv_cache_p, &recurrent_cache_p, &key_cache_p, &value_cache_p,
      &partial_vals_p, &partial_idxs_p, &out_token_p};
  cudaLaunchCooperativeKernel(reinterpret_cast<void*>(qwen35_token_kernel),
                              dim3(GRID_BLOCKS), dim3(THREADS_PER_BLOCK), kernel_args, 0, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
