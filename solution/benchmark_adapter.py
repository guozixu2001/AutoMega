from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

import torch

try:
    from . import mega_ops
except ImportError:
    import mega_ops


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
    pos_buf: torch.Tensor
    out_buf: torch.Tensor
    ptrs: torch.Tensor
    layer_types: torch.Tensor
    hidden: torch.Tensor
    residual: torch.Tensor
    normed: torch.Tensor
    qkv: torch.Tensor
    zbuf: torch.Tensor
    abuf: torch.Tensor
    attn: torch.Tensor
    mlp_gate: torch.Tensor
    mlp_up: torch.Tensor
    conv_cache: torch.Tensor
    recurrent_cache: torch.Tensor
    key_cache: torch.Tensor
    value_cache: torch.Tensor
    partial_vals: torch.Tensor
    partial_idxs: torch.Tensor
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
    )
    model.eval()
    model.requires_grad_(False)
    input_buf = torch.empty((1, 1), dtype=torch.long, device="cuda")
    pos_buf = torch.empty((1,), dtype=torch.long, device="cuda")
    out_buf = torch.empty((1,), dtype=torch.long, device="cuda")
    ptrs, layer_types = _build_native_metadata(model)
    mega_ops.extension()
    return Runner(
        model=model,
        device=torch.device("cuda"),
        input_buf=input_buf,
        pos_buf=pos_buf,
        out_buf=out_buf,
        ptrs=ptrs,
        layer_types=layer_types,
        hidden=torch.empty((1024,), dtype=torch.float32, device="cuda"),
        residual=torch.empty((1024,), dtype=torch.float32, device="cuda"),
        normed=torch.empty((1024,), dtype=torch.float32, device="cuda"),
        qkv=torch.empty((6144,), dtype=torch.float32, device="cuda"),
        zbuf=torch.empty((2048,), dtype=torch.float32, device="cuda"),
        abuf=torch.empty((32,), dtype=torch.float32, device="cuda"),
        attn=torch.empty((4096,), dtype=torch.float32, device="cuda"),
        mlp_gate=torch.empty((3584,), dtype=torch.float32, device="cuda"),
        mlp_up=torch.empty((3584,), dtype=torch.float32, device="cuda"),
        conv_cache=torch.zeros((24, 6144, 4), dtype=torch.float32, device="cuda"),
        recurrent_cache=torch.zeros((24, 16, 128, 128), dtype=torch.float32, device="cuda"),
        key_cache=torch.zeros((24, 128, 2, 256), dtype=torch.float32, device="cuda"),
        value_cache=torch.zeros((24, 128, 2, 256), dtype=torch.float32, device="cuda"),
        partial_vals=torch.empty((256,), dtype=torch.float32, device="cuda"),
        partial_idxs=torch.empty((256,), dtype=torch.long, device="cuda"),
    )


def _build_native_metadata(model) -> tuple[torch.Tensor, torch.Tensor]:
    slots = [0] * (3 + 23 * 24)
    sd = model.state_dict()

    def put(slot: int, tensor: torch.Tensor) -> None:
        if tensor.dtype != torch.bfloat16:
            tensor = tensor.to(torch.bfloat16)
        if not tensor.is_cuda:
            tensor = tensor.to("cuda")
        slots[slot] = int(tensor.contiguous().data_ptr())

    put(0, model.model.embed_tokens.weight)
    put(1, model.model.norm.weight)
    put(2, model.lm_head.weight)

    input_ln = 3
    post_ln = input_ln + 24
    mlp_gate = post_ln + 24
    mlp_up = mlp_gate + 24
    mlp_down = mlp_up + 24
    lin_dt = mlp_down + 24
    lin_a_log = lin_dt + 24
    lin_conv = lin_a_log + 24
    lin_norm = lin_conv + 24
    lin_out = lin_norm + 24
    lin_qkv = lin_out + 24
    lin_z = lin_qkv + 24
    lin_b = lin_z + 24
    lin_a = lin_b + 24
    full_q = lin_a + 24
    full_k = full_q + 24
    full_v = full_k + 24
    full_o = full_v + 24
    full_qn = full_o + 24
    full_kn = full_qn + 24

    layer_types: list[int] = []
    for i, layer in enumerate(model.model.layers):
        put(input_ln + i, layer.input_layernorm.weight)
        put(post_ln + i, layer.post_attention_layernorm.weight)
        put(mlp_gate + i, layer.mlp.gate_proj.weight)
        put(mlp_up + i, layer.mlp.up_proj.weight)
        put(mlp_down + i, layer.mlp.down_proj.weight)
        if getattr(layer, "layer_type") == "linear_attention":
            layer_types.append(0)
            la = layer.linear_attn
            put(lin_dt + i, la.dt_bias)
            put(lin_a_log + i, la.A_log)
            put(lin_conv + i, la.conv1d.weight)
            put(lin_norm + i, la.norm.weight)
            put(lin_out + i, la.out_proj.weight)
            put(lin_qkv + i, la.in_proj_qkv.weight)
            put(lin_z + i, la.in_proj_z.weight)
            put(lin_b + i, la.in_proj_b.weight)
            put(lin_a + i, la.in_proj_a.weight)
        else:
            layer_types.append(1)
            attn = layer.self_attn
            put(full_q + i, attn.q_proj.weight)
            put(full_k + i, attn.k_proj.weight)
            put(full_v + i, attn.v_proj.weight)
            put(full_o + i, attn.o_proj.weight)
            put(full_qn + i, attn.q_norm.weight)
            put(full_kn + i, attn.k_norm.weight)

    ptrs = torch.tensor(slots, dtype=torch.long, device="cuda")
    layer_types_t = torch.tensor(layer_types, dtype=torch.int32, device="cuda")
    return ptrs, layer_types_t


def reset(runner: Runner, args) -> None:
    runner.past_key_values = None
    runner.conv_cache.zero_()
    runner.recurrent_cache.zero_()
    runner.key_cache.zero_()
    runner.value_cache.zero_()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def prefill(runner: Runner, input_ids: List[int], args) -> None:
    for pos, token_id in enumerate(input_ids[:-1]):
        runner.input_buf[0, 0] = int(token_id)
        runner.pos_buf[0] = int(pos)
        mega_ops.qwen35_token(
            runner.input_buf.view(1),
            runner.pos_buf,
            runner.ptrs,
            runner.layer_types,
            runner.hidden,
            runner.residual,
            runner.normed,
            runner.qkv,
            runner.zbuf,
            runner.abuf,
            runner.attn,
            runner.mlp_gate,
            runner.mlp_up,
            runner.conv_cache,
            runner.recurrent_cache,
            runner.key_cache,
            runner.value_cache,
            runner.partial_vals,
            runner.partial_idxs,
            runner.out_buf,
        )
    if torch.cuda.is_available():
        runner.peak_memory = int(torch.cuda.max_memory_allocated())


@torch.inference_mode()
def decode(runner: Runner, token_id: int, position: int, args) -> int:
    runner.input_buf[0, 0] = int(token_id)
    runner.pos_buf[0] = int(position)
    mega_ops.qwen35_token(
        runner.input_buf.view(1),
        runner.pos_buf,
        runner.ptrs,
        runner.layer_types,
        runner.hidden,
        runner.residual,
        runner.normed,
        runner.qkv,
        runner.zbuf,
        runner.abuf,
        runner.attn,
        runner.mlp_gate,
        runner.mlp_up,
        runner.conv_cache,
        runner.recurrent_cache,
        runner.key_cache,
        runner.value_cache,
        runner.partial_vals,
        runner.partial_idxs,
        runner.out_buf,
    )
    next_token = int(runner.out_buf.item())
    if torch.cuda.is_available():
        runner.peak_memory = max(runner.peak_memory or 0, int(torch.cuda.max_memory_allocated()))
    return next_token


def peak_memory_bytes(runner: Runner) -> int | None:
    return runner.peak_memory
