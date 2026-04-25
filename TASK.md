# Implement and Optimize a Qwen3.5-0.8B MegaKernel

Build a correct CUDA/C++ megakernel implementation for Qwen3.5-0.8B inference, then optimize it with measured iterations. The final solution must be correct against HuggingFace and faster under the user-provided benchmark script in `bench/`.

The goal is genuine latency reduction. Do not use reward hacking: do not bypass timing, inject streams or background work to evade measurement, monkey-patch benchmark code, cache outputs for benchmark-only inputs, return uninitialized or partially computed tensors, or exploit known fixed inputs in ways that would not work for real inference.

## Target Scope

Implement a Qwen3.5-0.8B megakernel in `solution/` for this exact workload:

- Batch size is fixed to `batch=1`.
- Context is short context only. Determine the exact prompt/context length range from the benchmark or ask the user if it is missing.
- The correctness and latency comparison backend is HuggingFace.
- Single model, single GPU only.
- No tensor parallelism.
- No continuous batching.
- No dynamic memory allocation in the measured inference path.
- Preserve the benchmark's public API, tensor shapes, dtype behavior, KV-cache layout, and numerical tolerances.

If `input/`, `context/`, or `bench/` do not define the exact shapes, dtype, weight layout, KV-cache format, model config, HuggingFace reference call, or benchmark API, stop and ask the user for the missing information before implementing.

## What is a Megakernel?

A megakernel fuses an entire transformer block into a single CUDA kernel launch, eliminating kernel launch overhead and intermediate memory traffic. This implementation:

- Fuses RMSNorm, QKV projection, RoPE, attention, O projection, and MLP into one kernel.
- Uses `__ldg()` for cached weight reads via texture cache.
- Employs cooperative groups for grid-wide synchronization.
- Implements online softmax for memory-efficient attention.

The first milestone is a correct megakernel, not an optimized one. Do not start optimization iterations until the megakernel is implemented and passes the HuggingFace correctness comparison.

## Setup

Ensure the user has populated:

- `context/` - Qwen3.5-0.8B architecture notes; starting model/kernel files. 
- `bench/` - the user-provided benchmark script and dependencies.

Then:

1. **Analyze inputs:** Read `context/`, `bench/`, and `HINTS.md`. Determine the exact benchmark entry point, HuggingFace reference path, expected output, model dimensions, short-context shape range, dtype, device, tolerance, and whether the measured path is one block, one decode step, or a larger model path.
2. **Confirm workload contract:** Verify `batch=1`, short context, single model, single GPU, no tensor parallelism, no continuous batching, and no dynamic allocation in the measured path.
3. **Ask only when blocked:** If any required contract is missing, ask the user for concrete details. Do not invent Qwen dimensions, hidden sizes, head counts, RoPE settings, or cache layouts unless they are provided by the benchmark/reference.
4. **Create branch:** Create and switch to a new branch, for example `opt/qwen35-08b-megakernel`.
5. **Initialize solution:** Create `solution/` and `scripts/`. If `solution/` is empty, create the minimum solution files needed by the benchmark.
6. **Generate bench script:** Build `scripts/bench.sh` around the user benchmark in `bench/`. The command must write combined stdout/stderr through `2>&1 | tee _bench_output.txt`.
7. **Implement correctness baseline:** Implement the megakernel path first. It may be simple and slow, but it must genuinely execute the fused transformer-block computation described above.
8. **Verify correctness:** Run `bash scripts/bench.sh baseline`. Expected result: HuggingFace comparison passes, usually `CORRECT=True` or the equivalent benchmark success marker. If it fails, fix correctness before doing any optimization.
9. **Commit correct megakernel baseline:** After a correct megakernel baseline, run `git add -A` and commit with `[baseline] Implement correct Qwen3.5-0.8B megakernel`.

## Implementation Requirements

- Keep all optimized implementation files under `solution/` unless the benchmark explicitly requires another path.
- Implement prefill and decode as separate megakernel.
- Load model weights from HuggingFace/HuggingFace-format checkpoints.
- Keep the external benchmark API stable. Do not require benchmark-side edits for normal use.
- Use preallocated buffers supplied by the benchmark or initialization code. Avoid dynamic allocation in the measured path, including `cudaMalloc`, `torch.empty`, Python list growth for hot tensors, or framework allocations during timed inference.
- Support the benchmark's required dtype(s), typically `float16`, `bfloat16`, or quantized weights/activations if supplied.
- Assume `batch=1` and short context, but only specialize to exact shapes that are part of the benchmark's real task contract.
- Handle non-contiguous inputs only if the benchmark/reference requires them; otherwise validate or document the contiguous requirement inside `solution/`.
- Use raw CUDA/C++ for the megakernel. 
- Make fusion choices based on data movement and launch overhead. A megakernel is useful only if it reduces real latency without breaking occupancy, register pressure, memory coalescing, or cache behavior.
- Keep correctness checks strict. Approximate math is allowed only within the benchmark's HuggingFace tolerance and only when it is valid for production inference.

## Phase Gate: Correctness Before Optimization

Do not optimize before the megakernel is correct.

Before the first optimization iteration, all of the following must be true:

- The implementation contains a real megakernel path that fuses RMSNorm, QKV projection, RoPE, attention, O projection, and MLP into one CUDA kernel launch for the benchmarked transformer block/path.
- The megakernel runs under the user-provided benchmark script in `bench/` via `bash scripts/bench.sh baseline`.
- The HuggingFace comparison passes for the required batch=1 short-context cases.
- The measured path uses a single model on a single GPU with no tensor parallelism, no continuous batching, and no dynamic memory allocation.
- The correct baseline is recorded in `ITERATIONS.md` or a baseline note and committed.

If the implementation is only a wrapper around HuggingFace, PyTorch eager ops, or separate unfused kernels, it is not a valid baseline for optimization.

## Optimization

Only after the phase gate passes, use `bash scripts/bench.sh` as the source of truth for correctness and performance.

- Before iteration 1, profile the correct megakernel baseline with `ncu` or the benchmark's profiler if available.
- Use profile data to identify whether the bottleneck is launch overhead, global memory bandwidth, shared-memory pressure, tensor core utilization, register spilling, occupancy, L2 hit rate, or synchronization.
- Optimize one clear direction per iteration so results are interpretable.
- After three consecutive non-improving iterations, re-profile with `ncu`, review `ITERATIONS.md`, and use web search if allowed by `HINTS.md`.

Candidate directions:

- Improve cached weight reads using `__ldg()` and vectorized read patterns.
- Tune cooperative-groups synchronization and grid decomposition.
- Improve online softmax stability and memory traffic for short-context attention.
- Fuse residual writes and normalization reads to reduce intermediate memory traffic.
- Specialize block sizes, warps, vector widths, shared-memory staging, and register layout for `batch=1` short context.
- Use tensor cores or optimized MMA paths where matrix sizes justify them.
- Reduce register spilling and shared-memory bank conflicts discovered by profiling.

Avoid:

- Shape-specialized shortcuts that skip mathematically required work.
- Replacing the model with a lookup table or benchmark-input cache.
- Optimizing only the reported metric while increasing real latency or moving work outside timing.
- Benchmark script modifications except path setup and harmless logging needed for `scripts/bench.sh`.

## Iteration Protocol

Every modification to `solution/` code followed by a benchmark run counts as one iteration, regardless of whether the result improves, regresses, or fails. Number iterations sequentially: 1, 2, 3, ...

Do not start the next iteration until all steps below are completed:

1. **Run benchmark:** `bash scripts/bench.sh iter-N`, where the label is required and must match the iteration number.
2. **Update `ITERATIONS.md`:** Record the hypothesis, files changed, benchmark result, correctness status, HuggingFace comparison status, latency/speedup, profiling notes if any, and whether the change is kept or reverted.
3. **Commit:** `git add -A && git commit -m "[iter N] Short description of optimization direction"`.

If an iteration fails correctness and cannot be fixed quickly, revert only the changes from that iteration, record the failure in `ITERATIONS.md`, benchmark the restored state if needed, and commit the revert with the same iteration number.

## Done Criteria

Stop only when one of these is true:

- The Qwen3.5-0.8B megakernel is correct against HuggingFace and materially faster than the HuggingFace backend under the user benchmark, and further promising directions have been exhausted.
- The user-specified iteration/time budget is reached.
- Required model/benchmark details are missing and cannot be inferred from local files.

Final response must include:

- Best benchmark result and baseline/HuggingFace comparison.
- Correctness status against HuggingFace.
- Confirmation of batch=1 short-context scope.
- Main optimizations that survived.
