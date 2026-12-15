"""Atomic checkpoint saving and loading for SMQLLM."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import torch

from SMQLLM.model import ModelConfig, QuantumLLM
from SMQLLM.tokenizer import CircuitTokenizer
from SMQLLM.utils import CKPT_FORMAT


def _prim(d: dict) -> dict:
    return {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in d.items()
        if isinstance(v, (int, float, str, bool, type(None), list, tuple, Path))
    }


def save_checkpoint(
    path: Path,
    model: QuantumLLM,
    tok: CircuitTokenizer,
    bit_order: str,
    optimizer=None,
    progress: dict | None = None,
    train_args: dict | None = None,
    history: list | None = None,
) -> None:
    obj = {
        "format": CKPT_FORMAT,
        "model_config": asdict(model.cfg),
        "tokenizer": tok.to_dict(),
        "bit_order": bit_order,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "progress": progress or {},
        "train_args": _prim(train_args or {}),
        "history": history or [],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _torch_load(path, device: str) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:
        return torch.load(path, map_location=device, weights_only=False)


def load_checkpoint(path, device: str = "cpu") -> tuple[QuantumLLM, CircuitTokenizer, dict]:
    ck = _torch_load(path, device)
    if ck.get("format") != CKPT_FORMAT:
        raise ValueError(f"{path} is not a {CKPT_FORMAT} checkpoint")
    tok = CircuitTokenizer.from_dict(ck["tokenizer"])
    model = QuantumLLM(ModelConfig(**ck["model_config"]), id_to_token=tok.id_to_token).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, tok, ck
