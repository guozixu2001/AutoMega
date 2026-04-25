# Iteration Log

## Summary

<!-- Append one row per iteration. Status: improved / no-change / regression / failed -->

| Iter | Title | Speedup(mean) | Runtime(mean) | Status |
|------|-------|---------|--------------|--------|
| baseline | Native full-token CUDA baseline | 0.0503x | 150.0249 s total decode | correct |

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
- **Profiling note:** `ncu` still needs to be run before Iter 1 per `HINTS.md`.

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
