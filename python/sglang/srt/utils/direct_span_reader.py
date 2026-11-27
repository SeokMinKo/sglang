"""Batched ``O_DIRECT`` reads of equal-length spans from a file (host C++ extension).

See ``direct_span_reader.cpp``: the spans' blocks are deduplicated, merged into
extents of up to 64 KiB and read with io_uring (or pread when io_uring cannot be
set up), with the GIL released. Linux only; built on first use.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import torch


@lru_cache(maxsize=1)
def _load() -> Any:
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    return load_extension_with_recovery(
        name="sglang_direct_span_reader",
        sources=[os.path.join(os.path.dirname(__file__), "direct_span_reader.cpp")],
        extra_cflags=["-O3", "-DNDEBUG"],
        with_cuda=False,
    )


def init_span_reader(
    threads: int = 16, queue_depth: int = 16, use_io_uring: bool = True
) -> str:
    """Set up the process-wide reader once; returns its backend, "io_uring" or "pread".

    The first call's arguments win; later calls only report the backend.
    """
    return _load().init(int(threads), int(queue_depth), bool(use_io_uring))


def read_spans(fd: int, offsets: torch.Tensor, length: int, out: torch.Tensor) -> None:
    """Read span i (``length`` bytes at ``offsets[i]`` of ``fd``) into ``out[i]``.

    ``fd`` must be open with ``O_DIRECT``; ``offsets`` is a 1-D int64 CPU tensor and
    ``out`` a contiguous uint8 CPU tensor of at least ``len(offsets) * length`` bytes.
    Raises ``RuntimeError`` if any read fails or is short (e.g. a span past EOF).
    """
    _load().read_spans(int(fd), offsets, int(length), out)
