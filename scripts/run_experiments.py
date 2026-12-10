"""Run the full EchoBench + ECHO-RAG pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echo_rag.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
