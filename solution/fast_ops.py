from __future__ import annotations

from pathlib import Path

from torch.utils.cpp_extension import load


_ROOT = Path(__file__).resolve().parent
_EXT = None


def extension():
    global _EXT
    if _EXT is None:
        _EXT = load(
            name="automega_fast_ops",
            sources=[str(_ROOT / "fast_ops.cpp"), str(_ROOT / "fast_ops.cu")],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _EXT


def argmax_last_token_out(logits, output) -> None:
    extension().argmax_last_token_out(logits, output)
