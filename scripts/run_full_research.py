"""Single-command reproduction script for ECHO-RAG v2 (theory + experiments + lock check)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echo_rag.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
