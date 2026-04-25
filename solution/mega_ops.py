from __future__ import annotations

from pathlib import Path

from torch.utils.cpp_extension import load

_ROOT = Path(__file__).resolve().parent
_EXT = None


def extension():
    global _EXT
    if _EXT is None:
        _EXT = load(
            name="automega_qwen35_mega_ops",
            sources=[str(_ROOT / "mega_ops.cpp"), str(_ROOT / "mega_ops.cu")],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _EXT


def qwen35_token(*args):
    return extension().qwen35_token(*args)
