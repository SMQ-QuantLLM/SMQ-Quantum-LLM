"""CLI entry point for ``python -m SMQLLM``."""

from __future__ import annotations

if __package__:
    from .cli import main
else:
    from importlib import import_module
    from _smq_bootstrap import local_package

    main = import_module(local_package(__file__)).main

if __name__ == "__main__":
    main()
