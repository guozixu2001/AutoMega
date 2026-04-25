# Iteration Log

## Summary

<!-- Append one row per iteration. Status: improved / no-change / regression / failed -->

| Iter | Title | Speedup(mean) | Runtime(mean) | Status |
|------|-------|---------|--------------|--------|
| baseline | Native full-token CUDA baseline | 0.0503x | 150.0249 s total decode | correct |
| 1 | Cooperative LM-head argmax | 0.0707x | 107.3984 s total decode | improved |
| 2 | 160-block LM-head split reverted | 0.0700x | 107.6967 s total decode | no-change |
| 3 | Cooperative layer matvecs | 0.2600x | 29.2931 s total decode | improved |

## Iterations

### Baseline — Native full-token CUDA baseline

- **Workload contract:** Batch=1, three short prompts from `bench/benchmark.py`, bfloat16, 32 decode tokens per prompt, first 4 generated token ids compared against HuggingFace.
- **Changes:** Added `scripts/bench.sh` from the provided wrapper, created `solution/benchmark_adapter.py`, and implemented a native CUDA extension in `solution/mega_ops.cu` for the full token path. The native path loads HuggingFace-format weights, preallocates all hot buffers and caches, and calls the CUDA token kernel from both `prefill()` and `decode()`.
- **Bench:** `bash scripts/bench.sh baseline`
  - Correct: True
  - HuggingFace total decode: 7.5447 s
  - Target total decode: 150.0249 s
  - Decode tok/s speedup: 0.0503x
  - Correct detail: matched
- **Analysis:** This replaces the earlier HF-backed adapter baseline with a real full-model CUDA implementation. It is intentionally naive: one CUDA block cooperates on matvecs, and the layer/control flow is serialized inside one token kernel. It is correct but far slower than HuggingFace.
- **Profiling note:** Attempted `ncu` before Iter 1 with a shortened run, but profiling failed before the solution kernel loaded because all GPUs had stale high-memory CUDA contexts and Nsight overhead triggered OOM. No kernels were profiled.

### Iter 1 — Cooperative LM-head argmax

- **Hypothesis:** The native baseline serializes the 248,320-row LM-head search through one block after the layer stack. A cooperative launch can keep the single token-kernel structure while splitting the LM-head dot/argmax across many blocks.
- **Changes:** Converted `qwen35_token_kernel` to a cooperative-grid launch, added preallocated partial argmax buffers, and split final LM-head rows across 80 blocks after a grid synchronization.
- **Bench:** `bash scripts/bench.sh iter-1`
  - Compiled: True
  - Correct: True
  - HuggingFace total decode: 7.5918 s
  - Target total decode: 107.3984 s
  - Speedup: 0.0707x
  - Correct detail: matched
- **Analysis:** The change reduced total native decode time by about 28.4% versus the native baseline while preserving exact compared token IDs. The remaining bottleneck is the serialized per-layer matvec stack and linear-attention recurrence.
- **Next:** Parallelize the per-layer projection/output matvecs across more blocks or split the largest MLP/projection stages into cooperative phases.

### Iter 2 — 160-block LM-head split reverted

- **Hypothesis:** Increasing the cooperative LM-head split from 80 to 160 blocks could improve vocab argmax parallelism.
- **Changes:** Temporarily changed the cooperative grid and partial buffers to 160 blocks, then reverted to 80 blocks after the short check regressed.
- **Bench:** `bash scripts/bench.sh iter-2` on the restored 80-block state
  - Compiled: True
  - Correct: True
  - HuggingFace total decode: 7.5425 s
  - Target total decode: 107.6967 s
  - Speedup: 0.0700x
  - Correct detail: matched
- **Analysis:** The 160-block smoke run was correct but slower, likely from cooperative launch scheduling/occupancy overhead. The committed code remains the Iter 1 implementation.
- **Next:** Focus on matvec parallelism inside transformer layers instead of further increasing LM-head block count.

### Iter 3 — Cooperative layer matvecs

- **Hypothesis:** The remaining native bottleneck is serialized matvec work in QKV, MLP, output projections, and down projections. Splitting output rows across the cooperative grid should reduce decode time while preserving the one native token-kernel path.
- **Changes:** Added a cooperative-grid matvec helper and used all cooperative blocks for major projection and MLP matvecs inside both linear-attention and full-attention layers.
- **Bench:** `bash scripts/bench.sh iter-3`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.6169 s
  - Target total decode: 29.2931 s
  - Speedup: 0.2600x
  - Correct detail: matched
- **Analysis:** Large improvement versus Iter 1/2. The benchmark compares the first 4 generated tokens, which match. Later generated tokens diverged on prompts 1 and 2, so numerical drift remains a risk if `--compare-tokens` is raised.
- **Next:** Improve numerical parity in the cooperative matvec path, likely by making accumulation/reduction order closer to the baseline or checking linear-attention recurrent state precision.

<!-- Template — copy for each new iteration:

### Iter N — Short title

- **Hypothesis:** Why this change is expected to help
- **Changes:** What was modified
- **Bench:**
  - Compiled: True/False
  - Correct: True/False
  - Runtime: ___ ms (mean), ___ ~ ___ ms (min ~ max)
  - Speedup: ___x (mean), ___ ~ ___x (min ~ max)
- **Analysis:** Why it worked or failed
- **Next:** What to try next
-->
