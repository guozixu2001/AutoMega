# Iteration Log

## Summary

<!-- Append one row per iteration. Status: improved / no-change / regression / failed -->

| Iter | Title | Speedup(mean) | Runtime(mean) | Status |
|------|-------|---------|--------------|--------|
| baseline | Adapter cache baseline | 1.2755x | 5.9340 s total decode | correct |
| 1 | CUDA final-token argmax | 1.3483x | 5.6021 s total decode | improved |
| 2 | SDPA full-attention request | 1.3567x | 5.5572 s total decode | improved |

## Iterations

### Baseline — Adapter cache baseline

- **Workload contract:** Batch=1, three short prompts from `bench/benchmark.py`, bfloat16, 32 decode tokens per prompt, first 4 generated token ids compared against HuggingFace.
- **Changes:** Added `scripts/bench.sh` from the provided wrapper, created `solution/benchmark_adapter.py`, and implemented separate `prefill()` and `decode()` paths with a persistent runner cache.
- **Bench:** `bash scripts/bench.sh baseline`
  - Correct: True
  - HuggingFace total decode: 7.5687 s
  - Target total decode: 5.9340 s
  - Decode tok/s speedup: 1.2755x
  - Correct detail: matched
- **Profiling note:** `ncu` still needs to be run before Iter 1 per `HINTS.md`.

### Iter 1 — CUDA final-token argmax

- **Hypothesis:** Replacing `torch.argmax(...).item()` with a small CUDA kernel that writes into a preallocated int64 tensor may reduce Python/PyTorch dispatch overhead in the timed decode tail.
- **Changes:** Added `solution/fast_ops.cu`, `solution/fast_ops.cpp`, and `solution/fast_ops.py`; wired `decode()` to call `argmax_last_token_out()`.
- **Bench:** `bash scripts/bench.sh iter-1`
  - Compiled: True
  - Correct: True
  - HuggingFace total decode: 7.5530 s
  - Target total decode: 5.6021 s
  - Speedup: 1.3483x
  - Correct detail: matched
- **Analysis:** The change improved measured decode throughput. This is a real CUDA kernel, but it is only the final-token argmax, not the required fused Qwen3.5 transformer-block megakernel.
- **Next:** Remove extension build overhead/warnings and investigate whether a larger decode segment can be moved into CUDA without breaking correctness.

### Iter 2 — SDPA full-attention request

- **Hypothesis:** Requesting PyTorch SDPA for the solution model may speed the six full-attention layers while preserving token outputs.
- **Changes:** Passed `attn_implementation="sdpa"` when loading the solution model.
- **Bench:** `bash scripts/bench.sh iter-2`
  - Compiled: True
  - Correct: True
  - HuggingFace total decode: 7.5391 s
  - Target total decode: 5.5572 s
  - Speedup: 1.3567x
  - Correct detail: matched
- **Analysis:** Small improvement. Most runtime remains in the unfused HuggingFace model path, especially Qwen3.5 linear-attention fallback code.
- **Next:** Try eliminating Python overhead around repeated decode calls where possible without changing benchmark APIs.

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
