"""Configuration management for ECHO-RAG v2 experiments."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EchoConfig:
    profile: str = "laptop_v2"
    mock: bool = False
    out_dir: str = "echo_rag_out/laptop_v2"
    dataset: str = "triviaqa"
    stream_offset: int = 3000  # Strictly disjoint from exploratory v1 [0:3000]
    n_stream: int = 3200
    n_q: int = 600
    n_hotpot: int = 240
    n_ramdocs: int = 200
    n_ccnews_stream: int = 6000
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    copies: list[int | None] = field(default_factory=lambda: [None, 0, 3, 8])
    train_copies: list[int] = field(default_factory=lambda: [2, 5])
    train_seeds: list[int] = field(default_factory=lambda: [100, 101])
    k: int = 8
    pool_m: int = 24
    max_windows: int = 40
    bg_copy_rate: float = 0.5
    llm_copies: int = 3
    gen_eval_n: int = 120
    boot: int = 5000
    retriever: str = "dense"  # dense | bm25 | hybrid
    emb_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    alt_emb_model: str | None = "BAAI/bge-small-en-v1.5"
    qa_model: str = "deepset/roberta-base-squad2"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    para_model: str | None = None
    gen_model: str | None = None
    gen_models_eval: list[str] = field(default_factory=list)
    load_in_4bit: bool = False
    cluster_thr: float = 0.5
    abstention_tau: float = 0.5
    gls_reg: float = 0.15
    mpf_samples: int = 32
    use_natural_bench: bool = True
    n_human_export: int = 200
    dep_feature_group: str = "content_transfer"
    dep_kind: str = "calibrated_gbdt"
    split_seed: int = 2026

    def resolve_out_dir(self) -> Path:
        p = Path(self.out_dir)
        for sub in ("cache", "results", "tables", "figures", "checkpoints", "human_annotation", "logs"):
            (p / sub).mkdir(parents=True, exist_ok=True)
        return p

    @property
    def use_llm_paraphrase(self) -> bool:
        return (not self.mock) and self.llm_copies > 0

    @property
    def run_generator(self) -> bool:
        return self.gen_eval_n > 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(
    profile: str | None = None,
    config_path: str | Path | None = None,
    mock: bool | None = None,
    out_dir: str | None = None,
) -> EchoConfig:
    """Load an EchoConfig from YAML file or named profile, applying env/arg overrides."""
    prof = profile or os.environ.get("ECHO_PROFILE", "laptop_v2")
    if config_path is None:
        repo_root = Path(__file__).resolve().parents[2]
        candidate = repo_root / "configs" / f"{prof}.yaml"
        if candidate.exists():
            config_path = candidate

    data: dict[str, Any] = {}
    if config_path is not None and Path(config_path).exists():
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        data.update(raw)

    data.setdefault("profile", prof)
    if mock is not None:
        data["mock"] = mock
    elif "ECHO_MOCK" in os.environ:
        data["mock"] = os.environ["ECHO_MOCK"] == "1"

    if out_dir is not None:
        data["out_dir"] = out_dir
    elif "ECHO_OUT" in os.environ:
        data["out_dir"] = os.environ["ECHO_OUT"]
    elif data.get("mock") and "out_dir" in data:
        data["out_dir"] = str(Path(data["out_dir"]).parent / f"{data['profile']}_mock")

    if "ECHO_GEN_MODEL" in os.environ:
        data["gen_model"] = os.environ["ECHO_GEN_MODEL"]

    valid_fields = {f.name for f in EchoConfig.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return EchoConfig(**filtered)
