"""Publication-ready LaTeX tables, matplotlib figures, and reproducibility manifest."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

from echo_rag.backends.hf import detect_device
from echo_rag.config import EchoConfig
from echo_rag.utils.stats import risk_cov

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def to_latex(df: pd.DataFrame, path: Path, caption: str, label: str) -> None:
    s = df.to_latex(
        escape=False,
        column_format="l" + "c" * df.shape[1],
        caption=caption,
        label=label,
    )
    path.write_text(s, encoding="utf-8")


def format_main_table(
    raw_df: pd.DataFrame,
    metric: str,
    methods: Sequence[str],
    conds: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = raw_df.groupby(["method", "cond"])[metric].agg(["mean", "std"]).reset_index()
    g["s"] = g.apply(
        lambda r: f"{r['mean']:.3f}$\\pm${(0.0 if np.isnan(r['std']) else r['std']):.3f}",
        axis=1,
    )
    t = g.pivot(index="method", columns="cond", values="s").reindex(methods)[list(conds)]
    num = g.pivot(index="method", columns="cond", values="mean").reindex(methods)[list(conds)]
    t.index.name = "Method"
    t.columns.name = None
    return t, num


def plot_accuracy_vs_echo(
    raw_df: pd.DataFrame,
    conds: Sequence[str],
    out_dir: Path,
) -> None:
    show = [
        "Majority",
        "Naive-Bayes",
        "MMR+NB",
        "Hard-dedup+NB",
        "ECHO",
        "ECHO-cap",
        "ECHO-GLS",
        "ECHO (oracle D)",
    ]
    g = raw_df.groupby(["method", "cond"])["acc"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for m in show:
        d = g[g.method == m].set_index("cond").reindex(conds)
        if d["mean"].isna().all():
            continue
        ax.errorbar(
            range(len(conds)),
            d["mean"],
            yerr=d["std"].fillna(0.0),
            marker="o",
            capsize=3,
            label=m,
            lw=1.8,
            ls="--" if "oracle" in m else "-",
        )
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds)
    ax.set_xlabel("Echo condition")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy across echo contamination levels")
    ax.legend(fontsize=7.5, ncol=2)
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "fig_accuracy_vs_echo.png")
    plt.savefig(out_dir / "figures" / "fig_accuracy_vs_echo.pdf")
    plt.close(fig)


def plot_risk_coverage_reliability(
    conf_q: dict[tuple[str, str], list[np.ndarray]],
    per_q: dict[tuple[str, str], list[np.ndarray]],
    cond: str,
    out_dir: Path,
) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.2))
    show = [
        "Majority",
        "Naive-Bayes",
        "Hard-dedup+NB",
        "ECHO",
        "ECHO-cap",
        "ECHO-GLS",
        "ECHO (oracle D)",
    ]
    for m in show:
        if (cond, m) not in conf_q:
            continue
        conf = np.concatenate(conf_q[(cond, m)])
        cor = np.concatenate(per_q[(cond, m)])
        cov, risk = risk_cov(conf, cor)
        axs[0].plot(cov, risk, label=m, lw=1.8, ls="--" if "oracle" in m else "-")

        edges = np.linspace(0.0, 1.0, 9)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mk = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
            if mk.sum() >= 5:
                xs.append(float(conf[mk].mean()))
                ys.append(float(cor[mk].mean()))
        if xs:
            axs[1].plot(xs, ys, marker="o", label=m, ls="--" if "oracle" in m else "-")

    axs[1].plot([0, 1], [0, 1], "k--", lw=1)
    axs[0].set(xlabel="Coverage", ylabel="Error on answered", title=f"Risk-coverage ({cond})")
    axs[1].set(xlabel="Confidence", ylabel="Accuracy", title=f"Reliability diagram ({cond})")
    axs[0].legend(fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "fig_risk_coverage_reliability.png")
    plt.savefig(out_dir / "figures" / "fig_risk_coverage_reliability.pdf")
    plt.close(fig)


def plot_ir_budget(e7_df: pd.DataFrame, out_dir: Path) -> None:
    labels = {
        "topB": "Top-B",
        "mmr_cos": "MMR (cos)",
        "mmr_dep": "MMR (learned D)",
        "ir": "ECHO-IR",
        "ir_dpp": "ECHO-DPP (log-det)",
    }
    fig, ax = plt.subplots(figsize=(5.8, 3.9))
    for how, label in labels.items():
        d = e7_df[e7_df.selector == how]
        if d.empty:
            continue
        ax.plot(d.budget, d.acc, marker="o", lw=1.9, label=label)
    ax.set(xlabel="Passage budget B", ylabel="Accuracy", title="Independence-seeking retrieval")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "fig_ir_budget.png")
    plt.savefig(out_dir / "figures" / "fig_ir_budget.pdf")
    plt.close(fig)


def plot_keff_scatter(kt: np.ndarray, kh: np.ndarray, cond_name: str, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.1))
    jitter = np.random.default_rng(0).normal(0.0, 0.05, len(kt))
    ax.scatter(kt + jitter, kh, s=10, alpha=0.35)
    lim = float(max(np.nanmax(kh), np.max(kt)) + 0.5)
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set(
        xlabel="True # independent origins",
        ylabel=r"Estimated $k_{\mathrm{eff}}$",
        title=f"Effective witness tracking ({cond_name})",
    )
    plt.tight_layout()
    plt.savefig(out_dir / "figures" / "fig_keff.png")
    plt.savefig(out_dir / "figures" / "fig_keff.pdf")
    plt.close(fig)


def write_manifest(
    cfg: EchoConfig,
    out_dir: Path,
    split_sizes: dict[str, int],
    conds: Sequence[str],
    gen_model_name: str | None,
) -> dict[str, Any]:
    _, vram_gb, gpu_name = detect_device() if not cfg.mock else ("cpu", 0.0, "cpu")
    versions: dict[str, str] = {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "scipy": scipy.__version__,
    }
    if not cfg.mock:
        import sentence_transformers
        import torch
        import transformers

        versions.update(
            torch=torch.__version__,
            transformers=transformers.__version__,
            sentence_transformers=sentence_transformers.__version__,
        )

    manifest = dict(
        profile=cfg.profile,
        mock=cfg.mock,
        cfg=cfg.to_dict(),
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        python=sys.version.split()[0],
        platform=platform.platform(),
        gpu=gpu_name,
        vram_gb=round(vram_gb, 2),
        models=dict(
            embedder=cfg.emb_model,
            reader=cfg.qa_model,
            generator=gen_model_name if cfg.run_generator else None,
        ),
        versions=versions,
        n_questions=split_sizes,
        conditions=list(conds),
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest
