# Qwen3.5 Megakernel Benchmark Guide

Use this benchmark for the Qwen3.5-0.8B megakernel task. Do not use KernelBench.

## Benchmark Command

Because `bench-wrapper.sh` runs from inside `scripts/`, the command for `scripts/bench.sh` should be:

```bash
cd .. && python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B 2>&1 | tee _bench_output.txt
```

If the model is stored in a local HuggingFace-format directory, pass that path instead:

```bash
cd .. && python3 bench/benchmark.py --model-name /path/to/Qwen3.5-0.8B 2>&1 | tee _bench_output.txt
```

The script defaults to offline HuggingFace loading (`--local-files-only`). To allow downloading from HuggingFace during setup, use:

```bash
cd .. && python3 bench/benchmark.py --no-local-files-only 2>&1 | tee _bench_output.txt
```

## Scope

- Batch size: `batch=1`
- Context: short prompts only
- Reference backend: `luce-megakernel` by default (`--reference-backend hf` keeps the HuggingFace fallback available)
- Target backend: `solution/benchmark_adapter.py` calling the megakernel implementation
- Single model, single GPU
- No tensor parallelism
- No continuous batching
- No dynamic memory allocation in the measured path

## Correctness

The benchmark uses deterministic greedy decode and compares generated token ids against the selected reference backend.

Defaults:

- `--reference-backend luce`
- `--context-len 32`
- `--decode-tokens 32`
- `--compare-tokens 4`
- `--warmup-runs 1`
- `--dtype bfloat16`

Correctness requires at least the first 4 generated tokens to match the reference. The script prints:

```text
CORRECT=True
```

or:

```text
CORRECT=False
CORRECT_DETAIL=...
```

For stricter checks, increase `--compare-tokens`, keeping it `<= --decode-tokens`.

## Required Adapter Interface

Create `solution/benchmark_adapter.py` with separate prefill and decode entry points:

```python
def load_runner(model_name: str, tokenizer, args):
    """Load weights from HuggingFace/HuggingFace-format checkpoint and initialize buffers."""
    ...


def prefill(runner, input_ids: list[int], args):
    """Run the prefill path for all prompt tokens except the final decode input token."""
    ...


def decode(runner, token_id: int, position: int, args) -> int:
    """Run one decode step and return the next token id as an int."""
    ...
```

Optional hooks:

```python
def reset(runner, args):
    """Reset KV cache and per-prompt state before each prompt."""
    ...


def prepare_prompt(runner, tokenizer, prompt: str, args) -> list[int]:
    """Override prompt tokenization if the runner owns the tokenizer."""
    ...


def peak_memory_bytes(runner) -> int | None:
    """Return target backend peak memory if tracked by the runner."""
    ...
```

The benchmark times only the decode loop for megakernel latency. `prefill()` is run before timed decode so the implementation must keep prefill and decode as separate paths/functions.

## Output Metrics

The script prints a markdown table plus machine-readable lines:

```text
CORRECT=True
CORRECT_DETAIL=matched
TTFT_SPEEDUP=...
DECODE_TOKS_PER_S_SPEEDUP=...
TOTAL_DECODE_SPEEDUP=...
REFERENCE_TOKENS=...
MEGAKERNEL_TOKENS=...
```

When the reference is luce, `TOTAL_DECODE_SPEEDUP` below 1 means AutoMega is slower than luce. Use `DECODE_TOKS_PER_S_SPEEDUP` and `TOTAL_DECODE_SPEEDUP` as relative metrics after correctness passes.
