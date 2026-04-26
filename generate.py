"""
  python3 generate.py "The capital of France is" --max-new-tokens 16 --show-token-ids
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parent
SOLUTION_DIR = REPO_ROOT / "solution"
if str(SOLUTION_DIR) not in sys.path:
    sys.path.insert(0, str(SOLUTION_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import benchmark_adapter  # noqa: E402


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


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def configure_determinism(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@torch.inference_mode()
def generate_hf(model_name: str, tokenizer, prompt: str, max_new_tokens: int, args) -> tuple[List[int], float]:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=_parse_dtype(args.dtype),
        device_map="cuda",
        local_files_only=args.local_files_only,
    )
    model.eval()

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
    generated: List[int] = []

    _sync()
    t0 = time.perf_counter()
    out = model(input_ids, use_cache=True)
    next_token = out.logits[:, -1, :].argmax(dim=-1)
    generated.append(int(next_token.item()))
    past = out.past_key_values

    for _ in range(max_new_tokens - 1):
        out = model(next_token.unsqueeze(0), use_cache=True, past_key_values=past)
        next_token = out.logits[:, -1, :].argmax(dim=-1)
        past = out.past_key_values
        generated.append(int(next_token.item()))
    _sync()
    elapsed = time.perf_counter() - t0

    del model
    torch.cuda.empty_cache()
    return generated, elapsed


@torch.inference_mode()
def generate_mega(model_name: str, tokenizer, prompt: str, max_new_tokens: int, args) -> tuple[List[int], float]:
    adapter_args = SimpleNamespace(dtype=args.dtype, local_files_only=args.local_files_only)
    runner = benchmark_adapter.load_runner(model_name, tokenizer, adapter_args)
    benchmark_adapter.reset(runner, adapter_args)

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
    input_ids = [int(x) for x in input_ids]
    if not input_ids:
        raise ValueError("prompt produced no tokens")

    benchmark_adapter.prefill(runner, input_ids, adapter_args)
    current_token = int(input_ids[-1])
    current_pos = len(input_ids) - 1
    generated: List[int] = []

    _sync()
    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        next_token = int(benchmark_adapter.decode(runner, current_token, current_pos, adapter_args))
        generated.append(next_token)
        current_token = next_token
        current_pos += 1
    _sync()
    elapsed = time.perf_counter() - t0

    del runner
    torch.cuda.empty_cache()
    return generated, elapsed


def first_mismatch(left: List[int], right: List[int]) -> str:
    n = min(len(left), len(right))
    for i in range(n):
        if int(left[i]) != int(right[i]):
            return f"token {i}: HF={left[i]} MEGA={right[i]}"
    if len(left) != len(right):
        return f"length mismatch: HF={len(left)} MEGA={len(right)}"
    return "matched"


def decode_generated(tokenizer, prompt: str, generated: List[int]) -> str:
    prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
    return tokenizer.decode(prompt_ids + generated, skip_special_tokens=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate with Qwen3.5-0.8B megakernel and compare against HF.")
    parser.add_argument("prompt", nargs="?", help="Prompt text. If omitted, use --prompt.")
    parser.add_argument("--prompt", dest="prompt_flag", help="Prompt text.")
    parser.add_argument("--model-name", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-token-ids", action="store_true")
    args = parser.parse_args()
    args.prompt = args.prompt_flag if args.prompt_flag is not None else args.prompt
    if not args.prompt:
        parser.error("provide a prompt as a positional argument or with --prompt")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be >= 1")
    if args.temperature != 0.0:
        parser.error("this script uses deterministic greedy decode; --temperature must be 0.0")
    if args.top_k != 0:
        parser.error("this script uses deterministic greedy decode; --top-k must be 0")
    if args.top_p != 1.0:
        parser.error("this script uses deterministic greedy decode; --top-p must be 1.0")
    return args


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        print("ERROR: CUDA is required.", file=sys.stderr)
        return 2
    configure_determinism(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)

    print(f"Model: {args.model_name}")
    print(f"Dtype: {args.dtype}")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Prompt: {args.prompt!r}")
    print("Decode policy: greedy argmax, do_sample=False, temperature=0.0, top_k=0, top_p=1.0")
    print(f"Seed: {args.seed}")
    print()

    hf_tokens, hf_s = generate_hf(args.model_name, tokenizer, args.prompt, args.max_new_tokens, args)
    mega_tokens, mega_s = generate_mega(args.model_name, tokenizer, args.prompt, args.max_new_tokens, args)

    print("HF_TEXT:")
    print(decode_generated(tokenizer, args.prompt, hf_tokens))
    print()
    print("MEGAKERNEL_TEXT:")
    print(decode_generated(tokenizer, args.prompt, mega_tokens))
    print()

    print(f"HF_SECONDS={hf_s:.6f}")
    print(f"MEGAKERNEL_SECONDS={mega_s:.6f}")
    print(f"SPEEDUP={hf_s / mega_s:.4f}" if mega_s > 0 else "SPEEDUP=inf")
    print(f"MATCH={hf_tokens == mega_tokens}")
    print(f"MATCH_DETAIL={first_mismatch(hf_tokens, mega_tokens)}")

    if args.show_token_ids:
        print(f"HF_TOKENS={hf_tokens}")
        print(f"MEGAKERNEL_TOKENS={mega_tokens}")

    return 0 if hf_tokens == mega_tokens else 1


if __name__ == "__main__":
    raise SystemExit(main())
