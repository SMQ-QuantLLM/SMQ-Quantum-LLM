"""Common utilities, device helpers, and gate-streaming callbacks for SMQLLM."""

from __future__ import annotations

import contextlib
import math
import sys
from typing import Sequence

import torch

CKPT_FORMAT = "smq_llm_ckpt_v3"


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def autocast_ctx(device: str):
    if device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def format_gate_step(name: str, qubits: Sequence[int], params: Sequence[float] = ()) -> str:
    """Human-readable one-line gate description used by ``gate_cb`` streaming."""
    angle = ", ".join(f"{float(p) / math.pi:.4f}pi" for p in params)
    args = f"({angle})" if angle else ""
    targets = " ".join(f"q{int(q)}" for q in qubits)
    return f"{name}{args} {targets}".rstrip()


def make_gate_streamer(every: int = 1, stream=None):
    """Build a ``gate_cb`` that prints each gate to *stream* (default stderr) as it evolves."""
    every = max(1, int(every))
    out = stream if stream is not None else sys.stderr

    def gate_cb(step: int, total: int, name: str, qubits, params) -> None:
        if step % every != 0 and step != total:
            return
        print(
            f"[{step:>10,}/{total:>10,}] {format_gate_step(name, qubits, params)}",
            file=out,
            flush=True,
        )

    return gate_cb
