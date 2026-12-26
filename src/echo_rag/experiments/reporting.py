"""Publication-quality LaTeX tables, matplotlib figures (PDF/SVG/PNG), and reproducibility manifest."""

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
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import precision_recall_curve, roc_curve, roc_auc_score, average_precision_score

from echo_rag.backends.hf import detect_device
from echo_rag.config import EchoConfig
from echo_rag.utils.stats import risk_cov

# Okabe-Ito colorblind-friendly palette
PALETTE = {
    "Majority": "#999999",
    "Naive-Bayes": "#E69F00",
    "MMR+NB": "#56B4E9",
    "Exact-dedup+NB": "#A6A6A6",
    "TFIDF-dedup+NB": "#CC79A7",
    "MinHash-dedup+NB": "#8C564B",
    "Embed-dedup+NB": "#BCBD22",
    "Skeleton-dedup+NB": "#17BECF",
    "EntityNov-dedup+NB": "#7F7F7F",
    "Hard-dedup+NB": "#000000",
    "Rahadi-MC+NB": "#D55E00",
    "ECHO": "#009E73",
    "ECHO-cap": "#0072B2",
    "ECHO-GLS": "#332288",
    "ECHO-MPF": "#AA4499",
    "ECHO (oracle D)": "#44AA99",
}

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#cbd5e1",
    }
)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_dir / "figures" / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)


def to_latex(df: pd.DataFrame, path: Path, caption: str, label: str, resize: bool = True) -> None:
    body = df.to_latex(
        escape=False,
        column_format="l" + "c" * df.shape[1],
        caption=None,
        label=None,
    )
    if resize:
        tex = (
            "\\begin{table}[t]\n\\centering\n\\small\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
            "\\resizebox{\\linewidth}{!}{%\n"
            + body.strip()
            + "\n}\n\\end{table}\n"
        )
    else:
        tex = (
            "\\begin{table}[t]\n\\centering\n\\small\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
            + body.strip()
            + "\n\\end{table}\n"
        )
    path.write_text(tex, encoding="utf-8")


def format_main_table(
    raw_df: pd.DataFrame,
    metric: str,
    methods: Sequence[str],
    conds: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    present = [m for m in methods if m in set(raw_df["method"])]
    g = raw_df.groupby(["method", "cond"])[metric].agg(["mean", "std"]).reset_index()
    g["s"] = g.apply(
        lambda r: f"{r['mean']:.3f}$\\pm${(0.0 if np.isnan(r['std']) else r['std']):.3f}",
        axis=1,
    )
    t = g.pivot(index="method", columns="cond", values="s").reindex(present)[list(conds)]
    num = g.pivot(index="method", columns="cond", values="mean").reindex(present)[list(conds)]
    t.index.name = "Method"
    t.columns.name = None
    return t, num


def plot_architecture_diagram(out_dir: Path) -> None:
    """Create crisp vector system architecture & benchmark workflow diagram."""
    fig, ax = plt.subplots(figsize=(10.2, 3.6))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    boxes = [
        (0.15, 1.85, 1.65, 1.25, "#e0f2fe", "#0369a1", "1. Retrieval Pool\nDense / BM25 / Hybrid\nTop-M passages\n(clean or echoed)"),
        (2.15, 1.85, 1.8, 1.25, "#fef3c7", "#b45309", "2. Claim & Features\nSQuAD2 Reader -> c_i\n17 pairwise signals:\nlex, skeleton, ent, IDF"),
        (4.30, 1.85, 1.75, 1.25, "#dcfce7", "#15803d", "3. Dependence Est.\nCalibrated GBDT / MLP\nD_ij = P(o(i)=o(j)|phi)\nTrained on synth. only"),
        (6.40, 1.85, 1.75, 1.25, "#f3e8ff", "#7e22ce", "4. Fusion & UQ\nECHO-MPF (BMA)\nECHO-GLS / cap / soft\nCIG & EIEC posterior"),
        (8.50, 1.85, 1.55, 1.25, "#ffe4e6", "#be123c", "5. Output / RAG\nSelective Answer\n(abstain if p < tau)\nCluster + Digest LLM"),
        (2.15, 0.25, 3.9, 1.05, "#f1f5f9", "#475569", "Val-Only Tuning & Provenance Eval\nThresholds, T, reg tuned strictly on val.\nNatProv-Bench (CC-News text-orthogonal)\n+ NatProv-Human200 blind kit"),
        (6.40, 0.25, 3.65, 1.05, "#ecfeff", "#0e7490", "ECHO-IR / ECHO-DPP / BasisDPP\nFixed-budget selection maximizing\nrelevance + marginal independence gain\nwhen stage-1 posterior < tau"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, color="#0f172a")

    arrow_kw = dict(arrowstyle="->", lw=1.4, color="#334155")
    for x0, x1 in [(1.82, 2.13), (3.97, 4.28), (6.07, 6.38), (8.17, 8.48)]:
        ax.annotate("", xy=(x1, 2.48), xytext=(x0, 2.48), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.18, 1.83), xytext=(5.18, 1.32), arrowprops=dict(arrowstyle="->", lw=1.2, ls="--", color="#475569"))
    ax.annotate("", xy=(7.28, 1.83), xytext=(7.28, 1.32), arrowprops=dict(arrowstyle="->", lw=1.2, ls="--", color="#0e7490"))
    ax.set_title("ECHO-RAG v2 Architecture: Source-Dependence Estimation, Uncertainty-Aware Fusion, and Retrieval", fontsize=10.5, pad=8)
    _save_fig(fig, out_dir, "fig_architecture")


def plot_provenance_graph_example(out_dir: Path) -> None:
    """Illustrate latent provenance DAG vs raw passage count."""
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.3))
    for ax in axs:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

    # Left: Apparent naive count (8 independent votes)
    axs[0].set_title("Naive RAG View: 8 Apparent Witnesses (Wrong 5 vs 3)", fontsize=9.5)
    for i in range(5):
        c = mpatches.Circle((1.3 + i * 1.85, 4.1), 0.55, facecolor="#fecaca", edgecolor="#b91c1c", lw=1.5)
        axs[0].add_patch(c)
        axs[0].text(1.3 + i * 1.85, 4.1, f"p{i+1}\n(W)", ha="center", va="center", fontsize=7.5)
    for i in range(3):
        c = mpatches.Circle((2.2 + i * 2.75, 1.6), 0.55, facecolor="#bbf7d0", edgecolor="#15803d", lw=1.5)
        axs[0].add_patch(c)
        axs[0].text(2.2 + i * 2.75, 1.6, f"p{i+6}\n(T)", ha="center", va="center", fontsize=7.5)
    axs[0].text(5.0, 0.4, "Naive Majority -> Wrong (5 > 3), High Confidence!", ha="center", fontsize=8.3, color="#991b1b")

    # Right: Latent Provenance DAG (4 independent origins: 1 wrong vs 3 right)
    axs[1].set_title("Latent Provenance View: 4 True Origins (True 3 vs 1)", fontsize=9.5)
    orig_w = mpatches.FancyBboxPatch((3.7, 4.85), 2.6, 0.75, boxstyle="round,pad=0.05", facecolor="#fee2e2", edgecolor="#991b1b", lw=1.4)
    axs[1].add_patch(orig_w)
    axs[1].text(5.0, 5.22, "Origin O1 (wrong, w=1)", ha="center", va="center", fontsize=7.5)
    for i in range(5):
        x = 1.3 + i * 1.85
        c = mpatches.Circle((x, 3.35), 0.45, facecolor="#fecaca", edgecolor="#b91c1c", lw=1.2)
        axs[1].add_patch(c)
        axs[1].text(x, 3.35, f"p{i+1}\n0.2", ha="center", va="center", fontsize=7)
        axs[1].annotate("", xy=(x, 3.82), xytext=(5.0, 4.83), arrowprops=dict(arrowstyle="->", lw=1.0, color="#991b1b"))
    for i in range(3):
        x = 2.2 + i * 2.75
        c = mpatches.Circle((x, 1.4), 0.48, facecolor="#bbf7d0", edgecolor="#15803d", lw=1.4)
        axs[1].add_patch(c)
        axs[1].text(x, 1.4, f"p{i+6}\nw=1.0", ha="center", va="center", fontsize=7.2)
        axs[1].text(x, 2.2, f"O{i+2}", ha="center", fontsize=7.2, color="#166534")
    axs[1].text(5.0, 0.4, "ECHO-MPF / GLS -> True (3.0 > 1.0), Calibrated EIEC=4", ha="center", fontsize=8.3, color="#166534")
    _save_fig(fig, out_dir, "fig_provenance_dag")


def plot_accuracy_vs_echo(raw_df: pd.DataFrame, conds: Sequence[str], out_dir: Path) -> None:
    show = [
        "Majority", "Naive-Bayes", "MinHash-dedup+NB", "Embed-dedup+NB",
        "Skeleton-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB",
        "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF", "ECHO (oracle D)",
    ]
    g = raw_df.groupby(["method", "cond"])["acc"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for m in show:
        d = g[g.method == m].set_index("cond").reindex(conds)
        if d["mean"].isna().all():
            continue
        ax.errorbar(
            range(len(conds)), d["mean"], yerr=d["std"].fillna(0.0),
            marker="o", markersize=4.5, capsize=3, label=m, lw=1.7,
            color=PALETTE.get(m, None),
            ls="--" if "oracle" in m else ("-." if m in ("MinHash-dedup+NB", "Embed-dedup+NB", "Skeleton-dedup+NB") else "-"),
        )
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds)
    ax.set_xlabel("Echo contamination condition (clean = 0 synthetic copies)")
    ax.set_ylabel("Answer accuracy")
    ax.set_title("Accuracy across echo multiplicity (mean ± std across seeds)")
    ax.legend(fontsize=7.2, ncol=2, loc="lower left")
    _save_fig(fig, out_dir, "fig_accuracy_vs_echo")


def plot_cig_vs_echo(raw_df: pd.DataFrame, conds: Sequence[str], out_dir: Path) -> None:
    if "CIG_on_wrong" not in raw_df.columns:
        return
    show = ["Majority", "Naive-Bayes", "MinHash-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO-GLS", "ECHO-MPF"]
    g = raw_df.groupby(["method", "cond"])["CIG_on_wrong"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    for m in show:
        d = g[g.method == m].set_index("cond").reindex(conds)
        if d["mean"].isna().all():
            continue
        ax.errorbar(
            range(len(conds)), d["mean"], yerr=d["std"].fillna(0.0),
            marker="s", markersize=4.5, capsize=3, label=m, lw=1.7,
            color=PALETTE.get(m, None),
        )
    ax.axhline(0.0, color="#334155", ls="--", lw=1.0)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds)
    ax.set_xlabel("Echo contamination condition")
    ax.set_ylabel("Confidence Inflation Gap on errors (CIG)")
    ax.set_title("Confidence inflation on wrong answers (ideal = 0)")
    ax.legend(fontsize=7.5, ncol=2)
    _save_fig(fig, out_dir, "fig_cig_vs_echo")


def plot_risk_coverage_reliability(
    conf_q: dict[tuple[str, str], list[np.ndarray]],
    per_q: dict[tuple[str, str], list[np.ndarray]],
    cond: str,
    out_dir: Path,
) -> None:
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.2))
    show = [
        "Naive-Bayes", "MinHash-dedup+NB", "Hard-dedup+NB",
        "Rahadi-MC+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF", "ECHO (oracle D)",
    ]
    for m in show:
        if (cond, m) not in conf_q:
            continue
        conf = np.concatenate(conf_q[(cond, m)])
        cor = np.concatenate(per_q[(cond, m)])
        cov, risk = risk_cov(conf, cor)
        ls = "--" if "oracle" in m else "-"
        col = PALETTE.get(m, None)
        axs[0].plot(cov, risk, label=m, lw=1.6, ls=ls, color=col)

        edges = np.linspace(0.0, 1.0, 9)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mk = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
            if mk.sum() >= 5:
                xs.append(float(conf[mk].mean()))
                ys.append(float(cor[mk].mean()))
        if xs:
            axs[1].plot(xs, ys, marker="o", markersize=4, label=m, ls=ls, color=col)

    axs[1].plot([0, 1], [0, 1], "k--", lw=1)
    axs[0].set(xlabel="Coverage", ylabel="Error on answered (Risk)", title=f"Risk–coverage ({cond})")
    axs[1].set(xlabel="Mean confidence", ylabel="Empirical accuracy", title=f"Reliability diagram ({cond})")
    axs[0].legend(fontsize=7.0, ncol=2)
    _save_fig(fig, out_dir, "fig_risk_coverage_reliability")


def plot_roc_pr_curves(
    yy: np.ndarray,
    score_map: dict[str, np.ndarray],
    title_suffix: str,
    stem: str,
    out_dir: Path,
) -> None:
    if len(yy) == 0 or len(np.unique(yy)) < 2:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.2))
    for name, sc in score_map.items():
        if len(sc) != len(yy) or np.all(np.isnan(sc)):
            continue
        fpr, tpr, _ = roc_curve(yy, sc)
        auc = roc_auc_score(yy, sc)
        prec, rec, _ = precision_recall_curve(yy, sc)
        ap = average_precision_score(yy, sc)
        axs[0].plot(fpr, tpr, lw=1.6, label=f"{name} (AUC={auc:.3f})")
        axs[1].plot(rec, prec, lw=1.6, label=f"{name} (AP={ap:.3f})")
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.9)
    axs[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC — {title_suffix}")
    axs[1].set(xlabel="Recall", ylabel="Precision", title=f"Precision–Recall — {title_suffix}")
    axs[0].legend(fontsize=7.0, loc="lower right")
    axs[1].legend(fontsize=7.0, loc="lower left")
    _save_fig(fig, out_dir, stem)


def plot_natprov_transfer(nat_df: pd.DataFrame, out_dir: Path) -> None:
    if nat_df.empty or "detector" not in nat_df.columns:
        return
    sub = nat_df[nat_df["stratum"] == "all_masked"].copy()
    if sub.empty:
        return
    sub = sub.sort_values("AUC", ascending=True)
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.2))
    y = np.arange(len(sub))
    axs[0].barh(y, sub["AUC"], color="#0072B2", alpha=0.88)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(sub["detector"], fontsize=8)
    axs[0].axvline(0.5, color="#dc2626", ls="--", lw=0.9)
    axs[0].set(xlabel="AUROC", xlim=(0.35, 1.02), title="NatProv-Bench (attribution-masked) AUROC")
    axs[1].barh(y, sub["AP"], color="#009E73", alpha=0.88)
    axs[1].set_yticks(y)
    axs[1].set_yticklabels([""] * len(sub))
    axs[1].set(xlabel="AUPRC", xlim=(0.0, 1.02), title="NatProv-Bench (attribution-masked) AUPRC")
    _save_fig(fig, out_dir, "fig_natprov_transfer")


def plot_ablations_bar(abl_df: pd.DataFrame, out_dir: Path) -> None:
    dep = abl_df[abl_df["group"] == "dependence"].copy()
    if dep.empty:
        return
    dep = dep.sort_values("acc", ascending=True).tail(14)
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.6))
    y = np.arange(len(dep))
    axs[0].barh(y, dep["acc"], color="#332288", alpha=0.88)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(dep["setting"], fontsize=7.6)
    axs[0].set(xlabel="ECHO-cap accuracy (c=8)", title="Feature & estimator ablation: QA accuracy")
    if "sameClaimAUC" in dep.columns:
        axs[1].barh(y, dep["sameClaimAUC"].fillna(0.0), color="#D55E00", alpha=0.88)
        axs[1].set_yticks(y)
        axs[1].set_yticklabels([""] * len(dep))
        axs[1].set(xlabel="same_claim AUROC", xlim=(0.5, 1.02), title="Hard-negative discrimination")
    _save_fig(fig, out_dir, "fig_ablations")


def plot_sensitivity_heatmap(sens_df: pd.DataFrame, out_dir: Path) -> None:
    if sens_df.empty:
        return
    piv = sens_df.pivot(index="gls_reg", columns="cluster_thr", values="AURC")
    fig, ax = plt.subplots(figsize=(5.6, 4.1))
    im = ax.imshow(piv.values, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{c:.2f}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels([f"{r:.2f}" for r in piv.index])
    ax.set(xlabel="Cluster threshold τ", ylabel="GLS ridge λ", title="Validation AURC sensitivity (ECHO-GLS / cap)")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", color="white", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    _save_fig(fig, out_dir, "fig_sensitivity_heatmap")


def plot_ir_budget(e7_df: pd.DataFrame, out_dir: Path) -> None:
    labels = {
        "topB": "Top-B",
        "mmr_cos": "MMR (cos)",
        "mmr_dep": "MMR (learned D)",
        "ir": "ECHO-IR",
        "ir_dpp": "ECHO-DPP (log-det)",
        "basis_dpp": "BasisDPP-RAG (approx.)",
    }
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for how, label in labels.items():
        d = e7_df[e7_df.selector == how]
        if d.empty:
            continue
        ax.plot(d.budget, d.acc, marker="o", lw=1.8, label=label)
    ax.set(xlabel="Passage budget B", ylabel="Answer accuracy", title="Fixed-budget passage selection")
    ax.legend(fontsize=7.6)
    _save_fig(fig, out_dir, "fig_ir_budget")


def plot_keff_scatter(kt: np.ndarray, kh: np.ndarray, cond_name: str, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.1))
    jitter = np.random.default_rng(0).normal(0.0, 0.05, len(kt))
    ax.scatter(kt + jitter, kh, s=10, alpha=0.35, color="#0072B2")
    valid_kh = kh[np.isfinite(kh)]
    lim = float(max(np.max(valid_kh) if len(valid_kh) else 1.0, np.max(kt) if len(kt) else 1.0) + 0.5)
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set(
        xlabel="True # independent origins",
        ylabel=r"Estimated $\hat{k}_{\mathrm{eff}}$",
        title=f"Effective witness tracking ({cond_name})",
    )
    _save_fig(fig, out_dir, "fig_keff")


def plot_significance_forest(sig_df: pd.DataFrame, out_dir: Path) -> None:
    if sig_df.empty:
        return
    sub = sig_df[sig_df["family"] == "primary"].copy()
    if sub.empty:
        sub = sig_df.copy()
    sub = sub.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.0, max(3.2, 0.45 * len(sub) + 1.2)))
    y = np.arange(len(sub))
    labels = [f"{r['comparison']}" for _, r in sub.iterrows()]
    diffs = sub["diff"].values.astype(float)
    lo = sub["lo"].values.astype(float)
    hi = sub["hi"].values.astype(float)
    colors = ["#009E73" if (r.get("p_holm", 1.0) < 0.05) else "#64748b" for _, r in sub.iterrows()]
    for i in range(len(sub)):
        ax.plot([lo[i], hi[i]], [y[i], y[i]], color=colors[i], lw=2.2)
        ax.scatter([diffs[i]], [y[i]], color=colors[i], s=42, zorder=3)
    ax.axvline(0.0, color="#dc2626", ls="--", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.set(xlabel="Paired difference (95% cluster-bootstrap CI; green = Holm p < 0.05)", title="Pre-registered primary comparisons")
    _save_fig(fig, out_dir, "fig_forest_significance")


def plot_scaling_overhead(scale_df: pd.DataFrame, out_dir: Path) -> None:
    if scale_df.empty:
        return
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    ax.plot(scale_df["pool_m"], scale_df["ms_per_question"], marker="o", lw=1.9, color="#0072B2", label="Total (features + dep + fusion)")
    ax.set(xlabel="Candidate pool size M", ylabel="CPU latency (ms / question)", title="Overhead scaling vs. pool size M")
    ax.legend(fontsize=8)
    _save_fig(fig, out_dir, "fig_runtime_scaling")


def plot_jensen_gap_theory(t4_df: pd.DataFrame, out_dir: Path) -> None:
    if t4_df.empty:
        return
    fig, ax = plt.subplots(figsize=(6.0, 3.9))
    ax.plot(t4_df["edge_p"], t4_df["true_bayes_prob"], "k--", lw=1.6, label="Exact Bayes posterior")
    ax.plot(t4_df["edge_p"], t4_df["conf_plugin_mc"], marker="s", lw=1.7, color="#D55E00", label="Plug-in E[w] (Rahadi-MC style)")
    ax.plot(t4_df["edge_p"], t4_df["conf_mpf_bma"], marker="o", lw=1.7, color="#009E73", label="ECHO-MPF (BMA over graphs)")
    ax.set(xlabel="Uncertain pairwise edge probability p", ylabel="Posterior confidence", title="Theorem 4: Jensen overconfidence under uncertain provenance")
    ax.legend(fontsize=7.8)
    _save_fig(fig, out_dir, "fig_jensen_gap")


def write_manifest(
    cfg: EchoConfig,
    out_dir: Path,
    split_sizes: dict[str, int],
    conds: Sequence[str],
    gen_models_used: list[str],
    extra: dict[str, Any] | None = None,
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
            alt_embedder=cfg.alt_emb_model,
            reader=cfg.qa_model,
            paraphraser=cfg.para_model,
            generators=gen_models_used,
        ),
        versions=versions,
        n_questions=split_sizes,
        conditions=list(conds),
    )
    if extra:
        manifest.update(extra)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest
