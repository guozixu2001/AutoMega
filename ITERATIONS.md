# Iteration Log

## Summary

<!-- Append one row per iteration. Status: improved / no-change / regression / failed -->

| Iter | Title | Speedup(mean) | Runtime(mean) | Status |
|------|-------|---------|--------------|--------|
| baseline | Adapter cache baseline | 1.2755x | 5.9340 s total decode | correct |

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
