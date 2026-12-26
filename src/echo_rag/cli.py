"""Command-line interface for ECHO-RAG v2."""

from __future__ import annotations

import argparse
from pathlib import Path

from echo_rag.config import load_config
from echo_rag.experiments.runner import run_all_experiments


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run ECHO-RAG experimental pipeline.")
    parser.add_argument(
        "--profile",
        choices=["smoke", "smoke_v2", "laptop", "laptop_v2", "t4", "a100", "full"],
        default=None,
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config override.")
    parser.add_argument("--mock", action="store_true", help="Use offline mock backend (code-path test only).")
    parser.add_argument("--out", type=str, default=None, help="Output directory override.")
    parser.add_argument("--gen-model", type=str, default=None, help="Generator HuggingFace model ID.")
    args = parser.parse_args(argv)

    cfg = load_config(
        profile=args.profile,
        config_path=args.config,
        mock=True if args.mock else None,
        out_dir=args.out,
    )
    if args.gen_model:
        cfg.gen_model = args.gen_model

    print(
        f"[echo-rag] profile={cfg.profile} mock={cfg.mock} out={cfg.out_dir} "
        f"offset={cfg.stream_offset} n_q={cfg.n_q} seeds={cfg.seeds} copies={cfg.copies}"
    )
    res = run_all_experiments(cfg)
    print(f"[echo-rag] Completed. Artifacts written to: {res['out_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
