from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import torch

try:
    from . import fast_ops
except ImportError:
    import fast_ops


def _parse_dtype(name: str) -> torch.dtype:
    table = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return table.get(str(name).lower(), torch.bfloat16)


@dataclass
class Runner:
    model: Any
    device: torch.device
    input_buf: torch.Tensor
    next_token_buf: torch.Tensor
    past_key_values: Optional[Any] = None
    peak_memory: Optional[int] = None


def load_runner(model_name: str, tokenizer, args) -> Runner:
    from transformers import AutoModelForCausalLM

    dtype = _parse_dtype(getattr(args, "dtype", "bfloat16"))
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="cuda",
        local_files_only=bool(getattr(args, "local_files_only", True)),
        attn_implementation="sdpa",
    )
    model.eval()
    input_buf = torch.empty((1, 1), dtype=torch.long, device="cuda")
    next_token_buf = torch.empty((1,), dtype=torch.long, device="cuda")
    fast_ops.extension()
    return Runner(model=model, device=torch.device("cuda"), input_buf=input_buf, next_token_buf=next_token_buf)


def reset(runner: Runner, args) -> None:
    runner.past_key_values = None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def prefill(runner: Runner, input_ids: List[int], args) -> None:
    if len(input_ids) <= 1:
        runner.past_key_values = None
        return
    ids = torch.tensor([input_ids[:-1]], dtype=torch.long, device=runner.device)
    out = runner.model(ids, use_cache=True)
    runner.past_key_values = out.past_key_values
    if torch.cuda.is_available():
        runner.peak_memory = int(torch.cuda.max_memory_allocated())


@torch.inference_mode()
def decode(runner: Runner, token_id: int, position: int, args) -> int:
    runner.input_buf[0, 0] = int(token_id)
    out = runner.model(runner.input_buf, use_cache=True, past_key_values=runner.past_key_values)
    runner.past_key_values = out.past_key_values
    fast_ops.argmax_last_token_out(out.logits, runner.next_token_buf)
    next_token = int(runner.next_token_buf.item())
    if torch.cuda.is_available():
        runner.peak_memory = max(runner.peak_memory or 0, int(torch.cuda.max_memory_allocated()))
    return next_token


def peak_memory_bytes(runner: Runner) -> int | None:
    return runner.peak_memory
