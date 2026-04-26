"""Batch=1 short-context benchmark for Qwen3.5-0.8B megakernel.

This benchmark compares the solution megakernel against luce-megakernel by default
on a single GPU, batch=1, short prompts, deterministic greedy decode. A
HuggingFace reference remains available with ``--reference-backend hf``.

Required solution interface
---------------------------
Create `solution/benchmark_adapter.py` with:

    def load_runner(model_name: str, tokenizer, args): ...
    def prefill(runner, input_ids: list[int], args): ...
    def decode(runner, token_id: int, position: int, args) -> int: ...

Optional hooks:

    def reset(runner, args): ...
    def prepare_prompt(runner, tokenizer, prompt: str, args) -> list[int]: ...
    def peak_memory_bytes(runner) -> int | None: ...

The benchmark times `decode` separately from `prefill`. Prefill and decode must be
implemented as separate paths/functions in the adapter and underlying solution.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
SOLUTION_DIR = REPO_ROOT / "solution"
DEFAULT_LUCE_DIR = Path(os.environ.get("LUCE_MEGAKERNEL_DIR", "/home/guozixu/github/luce-megakernel"))
DEFAULT_MODEL_NAME = os.environ.get("QWEN_MODEL_NAME", "Qwen/Qwen3.5-0.8B")
DEFAULT_PROMPTS = [
    "The capital of France is",
    "Explain overfitting briefly.",
    "List three GPU benefits.",
]


def _configure_determinism(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@dataclasses.dataclass
class RunResult:
    name: str
    supported: bool
    correct: Optional[bool]
    ttft_s: Optional[float]
    decode_toks_per_s: Optional[float]
    total_decode_s: Optional[float]
    memory_bytes: Optional[int]
    token_ids: Optional[List[List[int]]]
    error: Optional[str] = None


def _torch_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _max_memory_allocated() -> int:
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def _format_ms(value_s: Optional[float]) -> str:
    if value_s is None:
        return "n/a"
    return f"{value_s * 1e3:.3f}"


def _format_float(value: Optional[float], precision: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def _format_bytes(value: Optional[int]) -> str:
    if value is None:
        return "n/a"
    return f"{value / (1024 ** 2):.1f} MB"


def _load_hf(model_name: str, local_files_only: bool, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="cuda",
        local_files_only=local_files_only,
    )
    model.eval()
    return model, tokenizer


def _load_tokenizer(model_name: str, local_files_only: bool):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)


def _prompt_input_ids(tokenizer, prompt: str, context_len: int = 0) -> List[int]:
    text = prompt
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    if context_len > 0:
        while len(input_ids) < context_len:
            text += prompt
            input_ids = tokenizer.encode(text, add_special_tokens=False)
        input_ids = input_ids[:context_len]
    input_ids = [int(x) for x in input_ids]
    if not input_ids:
        raise ValueError("prompt produced no tokens")
    return input_ids


@torch.no_grad()
def _hf_generate_one(model, tokenizer, prompt: str, decode_tokens: int, args) -> Dict[str, Any]:
    input_ids = torch.tensor([_prompt_input_ids(tokenizer, prompt, args.context_len)], dtype=torch.long, device="cuda")

    past = None
    if input_ids.shape[1] > 1:
        prefill_ids = input_ids[:, :-1]
        prefill_out = model(prefill_ids, use_cache=True)
        past = prefill_out.past_key_values
    current_token = input_ids[:, -1:]

    _torch_sync()
    t0 = time.perf_counter()
    generated = []
    for step in range(decode_tokens):
        out = model(current_token, use_cache=True, past_key_values=past)
        next_token = out.logits[:, -1, :].argmax(dim=-1)
        past = out.past_key_values
        _torch_sync()
        if step == 0:
            t1 = time.perf_counter()
        generated.append(int(next_token.item()))
        current_token = next_token.unsqueeze(0)
    _torch_sync()
    t2 = time.perf_counter()

    return {
        "token_ids": generated,
        "ttft_s": t1 - t0,
        "decode_s": t2 - t0,
        "peak_memory_bytes": None,
    }


def _run_hf(args) -> tuple[RunResult, Any]:
    if not torch.cuda.is_available():
        return RunResult("HuggingFace", False, None, None, None, None, None, None, "cuda not available"), None

    try:
        _reset_peak_memory()
        model, tokenizer = _load_hf(args.model_name, args.local_files_only, _parse_dtype(args.dtype))
    except Exception as exc:
        return RunResult("HuggingFace", False, None, None, None, None, None, None, f"load error: {exc}"), None

    per_prompt = []
    try:
        for _ in range(args.warmup_runs):
            for prompt in args.prompts:
                _hf_generate_one(model, tokenizer, prompt, args.decode_tokens, args)
        _reset_peak_memory()
        for prompt in args.prompts:
            per_prompt.append(_hf_generate_one(model, tokenizer, prompt, args.decode_tokens, args))
    except Exception as exc:
        return RunResult("HuggingFace", False, None, None, None, None, None, None, f"run error: {exc}"), tokenizer

    memory_bytes = _max_memory_allocated()
    token_ids = [p["token_ids"] for p in per_prompt]
    ttft_s = statistics.mean(p["ttft_s"] for p in per_prompt)
    total_decode_s = sum(p["decode_s"] for p in per_prompt)
    decode_toks_per_s = (len(args.prompts) * args.decode_tokens) / total_decode_s

    del model
    torch.cuda.empty_cache()

    return RunResult(
        "HuggingFace",
        True,
        True,
        ttft_s,
        decode_toks_per_s,
        total_decode_s,
        memory_bytes,
        token_ids,
    ), tokenizer


def _load_luce(args):
    luce_dir = Path(args.luce_dir).resolve()
    if not luce_dir.exists():
        raise FileNotFoundError(f"luce-megakernel path does not exist: {luce_dir}")
    sys.path.insert(0, str(luce_dir))
    try:
        from model import Decoder
    finally:
        try:
            sys.path.remove(str(luce_dir))
        except ValueError:
            pass
    return Decoder(model_name=args.model_name, verbose=bool(args.verbose_luce_load))


@torch.inference_mode()
def _luce_generate_one(decoder, tokenizer, prompt: str, decode_tokens: int, args) -> Dict[str, Any]:
    input_ids = _prompt_input_ids(tokenizer, prompt, args.context_len)

    decoder.reset()
    for token_id in input_ids[:-1]:
        decoder.step(int(token_id))
    _torch_sync()

    current_token = int(input_ids[-1])
    generated: List[int] = []
    _torch_sync()
    t0 = time.perf_counter()
    for step in range(decode_tokens):
        current_token = int(decoder.step(current_token))
        _torch_sync()
        if step == 0:
            t1 = time.perf_counter()
        generated.append(current_token)
    _torch_sync()
    t2 = time.perf_counter()

    return {
        "token_ids": generated,
        "ttft_s": t1 - t0,
        "decode_s": t2 - t0,
        "peak_memory_bytes": None,
    }


def _run_luce(args, tokenizer) -> RunResult:
    if not torch.cuda.is_available():
        return RunResult("luce-megakernel", False, None, None, None, None, None, None, "cuda not available")

    try:
        _reset_peak_memory()
        decoder = _load_luce(args)
    except Exception as exc:
        return RunResult("luce-megakernel", False, None, None, None, None, None, None, f"load error: {exc}")

    per_prompt = []
    try:
        for _ in range(args.warmup_runs):
            for prompt in args.prompts:
                _luce_generate_one(decoder, tokenizer, prompt, args.decode_tokens, args)
        _reset_peak_memory()
        for prompt in args.prompts:
            per_prompt.append(_luce_generate_one(decoder, tokenizer, prompt, args.decode_tokens, args))
    except Exception as exc:
        return RunResult("luce-megakernel", False, None, None, None, None, None, None, f"run error: {exc}")

    memory_bytes = _max_memory_allocated()
    token_ids = [p["token_ids"] for p in per_prompt]
    ttft_s = statistics.mean(p["ttft_s"] for p in per_prompt)
    total_decode_s = sum(p["decode_s"] for p in per_prompt)
    decode_toks_per_s = (len(args.prompts) * args.decode_tokens) / total_decode_s

    del decoder
    torch.cuda.empty_cache()

    return RunResult(
        "luce-megakernel",
        True,
        True,
        ttft_s,
        decode_toks_per_s,
        total_decode_s,
        memory_bytes,
        token_ids,
    )


def _load_solution_adapter(args, tokenizer):
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(SOLUTION_DIR))

    try:
        adapter = importlib.import_module("benchmark_adapter")
        _validate_adapter(adapter)
        runner = adapter.load_runner(args.model_name, tokenizer, args)
        return adapter, runner
    except ModuleNotFoundError as exc:
        if exc.name != "benchmark_adapter":
            raise
    except Exception:
        raise

    chat_mod = importlib.import_module("chat")
    chat = chat_mod.MegakernelChat()
    return _MegaQwenFallbackAdapter(chat_mod), chat


def _validate_adapter(adapter) -> None:
    missing = [name for name in ("load_runner", "prefill", "decode") if not callable(getattr(adapter, name, None))]
    if missing:
        raise AttributeError(
            "solution/benchmark_adapter.py must define separate load_runner, prefill, and decode functions; "
            f"missing: {', '.join(missing)}"
        )


def _adapter_input_ids(adapter, runner, tokenizer, prompt: str, args) -> List[int]:
    if callable(getattr(adapter, "prepare_prompt", None)):
        input_ids = adapter.prepare_prompt(runner, tokenizer, prompt, args)
    else:
        input_ids = _prompt_input_ids(tokenizer, prompt, args.context_len)
    input_ids = [int(x) for x in input_ids]
    if not input_ids:
        raise ValueError("prompt produced no tokens")
    return input_ids


def _adapter_reset(adapter, runner, args) -> None:
    if callable(getattr(adapter, "reset", None)):
        adapter.reset(runner, args)


def _adapter_peak_memory(adapter, runner) -> Optional[int]:
    if callable(getattr(adapter, "peak_memory_bytes", None)):
        value = adapter.peak_memory_bytes(runner)
        if value is not None:
            return int(value)
    return None


class _MegaQwenFallbackAdapter:
    def __init__(self, chat_mod):
        self.chat_mod = chat_mod

    def reset(self, runner, args) -> None:
        runner.k_cache.zero_()
        runner.v_cache.zero_()

    def prepare_prompt(self, runner, tokenizer, prompt: str, args) -> List[int]:
        return [int(x) for x in runner.tokenizer.encode(prompt)]

    def prefill(self, runner, input_ids: List[int], args) -> None:
        for pos, token_id in enumerate(input_ids[:-1]):
            self._decode_ldg(runner, token_id, pos)

    def decode(self, runner, token_id: int, position: int, args) -> int:
        return int(self._decode_ldg(runner, token_id, position))

    def _decode_ldg(self, chat, token_id: int, position: int):
        num_layers = getattr(self.chat_mod, "NUM_LAYERS")
        max_seq_len = getattr(self.chat_mod, "MAX_SEQ_LEN")
        return chat.kernel.decode_ldg(
            token_id, chat.final_norm_weight, chat.lm_head_weight,
            chat.cos_table, chat.sin_table,
            chat.k_cache, chat.v_cache,
            chat.hidden_buffer, chat.g_activations, chat.g_residual,
            chat.g_q, chat.g_k, chat.g_v, chat.g_attn_out,
            chat.g_mlp_intermediate, chat.g_normalized,
            chat.block_max_vals, chat.block_max_idxs,
            num_layers, position, position + 1, max_seq_len,
        )


def _solution_generate_one(adapter, runner, tokenizer, prompt: str, decode_tokens: int, args) -> Dict[str, Any]:
    _adapter_reset(adapter, runner, args)
    input_ids = _adapter_input_ids(adapter, runner, tokenizer, prompt, args)

    adapter.prefill(runner, input_ids, args)
    current_token = int(input_ids[-1])
    current_pos = len(input_ids) - 1
    generated: List[int] = []

    _torch_sync()
    t0 = time.perf_counter()
    for step in range(decode_tokens):
        next_token = int(adapter.decode(runner, current_token, current_pos, args))
        _torch_sync()
        if step == 0:
            t1 = time.perf_counter()
        generated.append(next_token)
        current_token = next_token
        current_pos += 1
    _torch_sync()
    t2 = time.perf_counter()

    return {
        "token_ids": generated,
        "ttft_s": t1 - t0,
        "decode_s": t2 - t0,
        "peak_memory_bytes": _adapter_peak_memory(adapter, runner),
    }


def _run_solution(args, tokenizer) -> RunResult:
    if not torch.cuda.is_available():
        return RunResult("Megakernel", False, None, None, None, None, None, None, "cuda not available")

    try:
        _reset_peak_memory()
        adapter, runner = _load_solution_adapter(args, tokenizer)
    except Exception as exc:
        return RunResult("Megakernel", False, None, None, None, None, None, None, f"load error: {exc}")

    per_prompt = []
    try:
        for _ in range(args.warmup_runs):
            for prompt in args.prompts:
                _solution_generate_one(adapter, runner, tokenizer, prompt, args.decode_tokens, args)
        _reset_peak_memory()
        for prompt in args.prompts:
            per_prompt.append(_solution_generate_one(adapter, runner, tokenizer, prompt, args.decode_tokens, args))
    except Exception as exc:
        return RunResult("Megakernel", False, None, None, None, None, None, None, f"run error: {exc}")

    memory_bytes = _max_memory_allocated()
    adapter_memory = [p.get("peak_memory_bytes") for p in per_prompt if p.get("peak_memory_bytes") is not None]
    if adapter_memory:
        memory_bytes = max(memory_bytes, max(int(x) for x in adapter_memory))

    token_ids = [[int(x) for x in p["token_ids"]] for p in per_prompt]
    ttft_s = statistics.mean(float(p["ttft_s"]) for p in per_prompt)
    total_decode_s = sum(float(p["decode_s"]) for p in per_prompt)
    decode_toks_per_s = (len(args.prompts) * args.decode_tokens) / total_decode_s

    return RunResult(
        "Megakernel",
        True,
        None,
        ttft_s,
        decode_toks_per_s,
        total_decode_s,
        memory_bytes,
        token_ids,
    )


def _compare_tokens(reference_tokens: Sequence[Sequence[int]], mega_tokens: Sequence[Sequence[int]], compare_tokens: int) -> tuple[bool, str]:
    if len(reference_tokens) != len(mega_tokens):
        return False, f"prompt count mismatch: reference={len(reference_tokens)} Megakernel={len(mega_tokens)}"
    for prompt_idx, (ref_seq, mega_seq) in enumerate(zip(reference_tokens, mega_tokens)):
        n = min(compare_tokens, len(ref_seq), len(mega_seq))
        if n < compare_tokens:
            return False, f"prompt {prompt_idx}: expected {compare_tokens} tokens, got reference={len(ref_seq)} Megakernel={len(mega_seq)}"
        for token_idx in range(n):
            if int(ref_seq[token_idx]) != int(mega_seq[token_idx]):
                return (
                    False,
                    f"prompt {prompt_idx}, token {token_idx}: reference={ref_seq[token_idx]} Megakernel={mega_seq[token_idx]}",
                )
    return True, "matched"


def _parse_dtype(name: str) -> torch.dtype:
    table = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return table[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype: {name}") from exc


def _print_result_table(results: Sequence[RunResult]) -> None:
    print("| Backend | Correct | TTFT ms | Decode tok/s | Total decode s | Peak mem | Status |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for r in results:
        status = "ok" if r.supported else (r.error or "failed")
        correct = "n/a" if r.correct is None else str(r.correct)
        print(
            f"| {r.name} | {correct} | {_format_ms(r.ttft_s)} | "
            f"{_format_float(r.decode_toks_per_s, 2)} | {_format_float(r.total_decode_s, 4)} | "
            f"{_format_bytes(r.memory_bytes)} | {status} |"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3.5 batch=1 short-context megakernel benchmark")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--reference-backend", choices=("luce", "hf"), default=os.environ.get("REFERENCE_BACKEND", "luce"))
    parser.add_argument("--luce-dir", default=str(DEFAULT_LUCE_DIR))
    parser.add_argument("--verbose-luce-load", action="store_true")
    parser.add_argument("--dtype", default=os.environ.get("QWEN_DTYPE", "bfloat16"))
    parser.add_argument("--context-len", type=int, default=int(os.environ.get("CONTEXT_LEN", "32")))
    parser.add_argument("--decode-tokens", type=int, default=int(os.environ.get("DECODE_TOKENS", "32")))
    parser.add_argument("--compare-tokens", type=int, default=int(os.environ.get("COMPARE_TOKENS", "4")))
    parser.add_argument("--warmup-runs", type=int, default=int(os.environ.get("WARMUP_RUNS", "1")))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("QWEN_SEED", "0")))
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--prompt", action="append", dest="prompts", help="Prompt to benchmark; can be passed multiple times")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-missing-solution", action="store_true", help="Only run HuggingFace even if solution is missing")
    args = parser.parse_args()
    if args.decode_tokens < 1:
        parser.error("--decode-tokens must be >= 1")
    if args.context_len < 0:
        parser.error("--context-len must be >= 0")
    if args.compare_tokens < 4:
        parser.error("--compare-tokens must be >= 4")
    if args.compare_tokens > args.decode_tokens:
        parser.error("--compare-tokens must be <= --decode-tokens")
    if args.warmup_runs < 0:
        parser.error("--warmup-runs must be >= 0")
    if args.temperature != 0.0:
        parser.error("benchmark uses deterministic greedy decode; --temperature must be 0.0")
    if args.top_k != 0:
        parser.error("benchmark uses deterministic greedy decode; --top-k must be 0")
    if args.top_p != 1.0:
        parser.error("benchmark uses deterministic greedy decode; --top-p must be 1.0")
    if args.prompts is None:
        args.prompts = DEFAULT_PROMPTS
    return args


def main() -> int:
    args = _parse_args()
    _configure_determinism(args.seed)

    print("=" * 72)
    print("Qwen3.5 Megakernel Benchmark - batch=1 short context")
    print("=" * 72)
    print(f"Model: {args.model_name}")
    print(f"Dtype: {args.dtype}")
    print(f"Prompts: {len(args.prompts)}")
    print(f"Context tokens per prompt: {'natural prompt length' if args.context_len == 0 else args.context_len}")
    print(f"Decode tokens per prompt: {args.decode_tokens}")
    print(f"Correctness compare tokens: {args.compare_tokens}")
    print(f"Warmup runs per backend: {args.warmup_runs}")
    print("Decode policy: greedy argmax, do_sample=False, temperature=0.0, top_k=0, top_p=1.0")
    print(f"Seed: {args.seed}")
    print(f"Reference backend: {args.reference_backend}")
    if args.reference_backend == "luce":
        print(f"luce-megakernel path: {Path(args.luce_dir).resolve()}")
    print("Scope: single model, single GPU, no TP, no continuous batching")
    print("Solution interface: separate prefill() and decode() adapter functions")
    print()

    tokenizer = _load_tokenizer(args.model_name, args.local_files_only)
    if args.reference_backend == "hf":
        reference_result, _ = _run_hf(args)
    else:
        reference_result = _run_luce(args, tokenizer)
    if not reference_result.supported:
        _print_result_table([reference_result])
        print("CORRECT=False")
        print(f"ERROR=Reference failed: {reference_result.error}")
        return 2

    mega_result = _run_solution(args, tokenizer)
    if not mega_result.supported:
        _print_result_table([reference_result, mega_result])
        print("CORRECT=False")
        print(f"ERROR=Megakernel failed: {mega_result.error}")
        return 0 if args.allow_missing_solution else 3

    correct, detail = _compare_tokens(reference_result.token_ids or [], mega_result.token_ids or [], args.compare_tokens)
    mega_result.correct = correct

    _print_result_table([reference_result, mega_result])
    print()
    print(f"CORRECT={correct}")
    print(f"CORRECT_DETAIL={detail}")

    if reference_result.ttft_s and mega_result.ttft_s:
        print(f"TTFT_SPEEDUP={reference_result.ttft_s / mega_result.ttft_s:.4f}")
    if reference_result.decode_toks_per_s and mega_result.decode_toks_per_s:
        print(f"DECODE_TOKS_PER_S_SPEEDUP={mega_result.decode_toks_per_s / reference_result.decode_toks_per_s:.4f}")
    if reference_result.total_decode_s and mega_result.total_decode_s:
        print(f"TOTAL_DECODE_SPEEDUP={reference_result.total_decode_s / mega_result.total_decode_s:.4f}")

    print(f"REFERENCE_TOKENS={reference_result.token_ids}")
    print(f"MEGAKERNEL_TOKENS={mega_result.token_ids}")

    return 0 if correct else 1


if __name__ == "__main__":
    raise SystemExit(main())
