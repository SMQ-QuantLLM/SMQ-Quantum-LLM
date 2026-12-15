"""CLI entry point for ``python -m SMQLLM``."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path and os.path.isdir(_ROOT_DIR):
    sys.path.insert(0, str(_ROOT_DIR))

from SMQLLM.cli import main

if __name__ == "__main__":
    main()
