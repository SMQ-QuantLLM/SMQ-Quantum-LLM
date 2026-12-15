#!/usr/bin/env python3
"""Entrypoint and compatibility façade re-exporting all SMQLLM modules."""

from __future__ import annotations

if not __package__:
    from _smq_bootstrap import local_package

    __package__ = local_package(__file__)

from . import *  # noqa: F401,F403
from .cli import main

if __name__ == "__main__":
    main()
