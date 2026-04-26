# AutoMega Agent Guide

This repository is set up for an agent-driven CUDA optimization loop for
Qwen3.5-0.8B megakernel inference. The agent should follow `TASK.md` first, use
`HINTS.md` as persistent guidance, and record every measured optimization in
`ITERATIONS.md`.

## Scope

- Model: `Qwen/Qwen3.5-0.8B`
- Workload: batch size 1, short-context decode, single GPU
- Implementation: CUDA/C++ megakernel code under `solution/`
- Benchmark entry point: `bash scripts/bench.sh <label>`
- Default comparison backend: `luce-megakernel`
- Decode policy: greedy argmax with stable settings (`temperature=0.0`,
  `top_k=0`, `top_p=1.0`, `do_sample=False`)

The benchmark excludes prompt/cache preparation from decode timing for both
backends. Do not move work outside timing, cache benchmark answers, monkey-patch
the benchmark, or specialize to fixed prompts.

## Quick Start

Run the standard benchmark:

```bash
bash scripts/bench.sh baseline-check
```

Run a short direct benchmark:

```bash
python3 bench/benchmark.py \
  --decode-tokens 4 \
  --compare-tokens 4 \
  --prompt "The capital of France is"
```

Compare against HuggingFace instead of luce:

```bash
python3 bench/benchmark.py \
  --reference-backend hf \
  --decode-tokens 4 \
  --compare-tokens 4 \
  --prompt "The capital of France is"
```

Generate from a custom prompt and compare AutoMega with HuggingFace:

```bash
python3 generate.py --prompt "Explain CUDA cooperative groups in one sentence."
```

## Agent Workflow

1. Read `TASK.md`, `HINTS.md`, `ITERATIONS.md`, and the relevant benchmark code
   before changing CUDA code.
2. Keep normal implementation changes under `solution/`.
3. Make one clear optimization change at a time.
4. Run the benchmark with a numbered label:

```bash
bash scripts/bench.sh iter-N
```

5. Update `ITERATIONS.md` with the hypothesis, files changed, correctness,
   latency, speedup, whether the change was kept or reverted, and next step.
6. Commit the iteration:

```bash
git add -A
git commit -m "[iter N] Short description"
```

Every modification to `solution/` followed by a benchmark run counts as an
iteration, even if it fails or is reverted.

## Profiling

Use Nsight Compute when a direction is unclear or after three consecutive
non-improving iterations:

```bash
ncu --target-processes all \
  --kernel-name qwen35_token_kernel \
  --launch-count 1 \
  --section SpeedOfLight \
  --section LaunchStats \
  --section Occupancy \
  --force-overwrite \
  --export trajectory/ncu_iterN \
  python3 bench/benchmark.py --decode-tokens 4 --compare-tokens 4 \
    --prompt "The capital of France is"
```

Inspect the report:

```bash
ncu --import trajectory/ncu_iterN.ncu-rep
```

## Files

- `TASK.md`: full task contract and iteration rules
- `HINTS.md`: persistent optimization guidance
- `ITERATIONS.md`: measured optimization history
- `solution/mega_ops.cu`: CUDA megakernel implementation
- `solution/benchmark_adapter.py`: Python adapter that loads weights and calls
  the CUDA extension
- `bench/benchmark.py`: benchmark and correctness comparison
- `bench/GUIDE.md`: benchmark-specific notes
- `generate.py`: prompt-driven generation comparison tool

## Current Best Result

The latest retained optimization is Iter 29:

- Correct against luce reference in the standard benchmark
- Correct against HuggingFace in a short verification run
- Standard benchmark AutoMega decode: `188.19 tok/s`
- Standard benchmark AutoMega total decode: `0.5101 s`
- Relative to luce: `0.4475x`

Check `ITERATIONS.md` for the full history and the latest committed state.
