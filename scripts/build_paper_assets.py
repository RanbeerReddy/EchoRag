"""Generate publication-grade LaTeX tables and summary figures strictly from saved CSVs.

Does NOT run any models or modify any raw experimental results. Reads:
  - echo_rag_out/laptop_v2/results/   (confirmatory 3-seed E0 + E1-E4)
  - echo_rag_out/lightweight_v2/results/ (single-seed s0 E5, E7, E8, E9, E10-lex)
Writes:
  - paper/tables/*.tex
  - echo_rag_out/lightweight_v2/figures/fig_shift_summary.{pdf,svg,png}
  - echo_rag_out/lightweight_v2/figures/fig_generation_n30.{pdf,svg,png}
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FULL_RES = ROOT / "echo_rag_out" / "laptop_v2" / "results"
LIGHT_RES = ROOT / "echo_rag_out" / "lightweight_v2" / "results"
LIGHT_FIG = ROOT / "echo_rag_out" / "lightweight_v2" / "figures"
TEX_DIR = ROOT / "paper" / "tables"

TEX_DIR.mkdir(parents=True, exist_ok=True)
LIGHT_FIG.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#666666",
}


def tex_esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")


def fmt3(x: float) -> str:
    if pd.isna(x):
        return "--"
    return f"{float(x):.3f}"


def fmt_mean_std_val(cell: str) -> tuple[float, str]:
    """Parse '0.567$\\pm$0.014' -> (0.567, '0.567$\\pm$0.014')."""
    s = str(cell)
    if "$\\pm$" in s:
        m = float(s.split("$\\pm$")[0])
        return m, s
    return float(s), s


def save_fig(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_echosim_table() -> None:
    df = pd.read_csv(FULL_RES / "e0_echosim_main.csv")
    order = [
        "Top-1", "Majority", "Naive-Bayes", "MMR+NB", "Hard-dedup+NB",
        "Rahadi-MC+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF", "ECHO (oracle D)",
    ]
    df["_ord"] = df["method"].map({m: i for i, m in enumerate(order)}).fillna(99)
    df = df.sort_values("_ord")
    non_oracle = df[~df["method"].str.contains("oracle")]
    best_acc = non_oracle["acc"].max()
    best_a80 = non_oracle["acc_at_80cov"].max()
    best_ece = non_oracle["ECE"].min()
    best_nll = non_oracle["NLL"].min()
    best_aurc = non_oracle["AURC"].min()

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Controlled simulation (\textbf{EchoSim}, $N_{\mathrm{test}}{=}5{,}000$, dependence AUROC $=0.981$). Bold marks best non-oracle result per metric.}",
        r"\label{tab:echosim}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & Acc $\uparrow$ & Acc@80\% $\uparrow$ & ECE $\downarrow$ & NLL $\downarrow$ & AURC $\downarrow$ & $T$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        m = str(r["method"])
        is_orc = "oracle" in m
        if is_orc:
            lines.append(r"\midrule")
        name = rf"\textit{{{tex_esc(m)}}}" if is_orc else rf"\texttt{{{tex_esc(m)}}}"
        def b(val: float, best: float) -> str:
            s = f"{val:.3f}"
            return rf"\textbf{{{s}}}" if (not is_orc and abs(val - best) < 1e-9) else s
        lines.append(
            f"{name} & {b(r['acc'], best_acc)} & {b(r['acc_at_80cov'], best_a80)} & "
            f"{b(r['ECE'], best_ece)} & {b(r['NLL'], best_nll)} & {b(r['AURC'], best_aurc)} & {r['T']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX_DIR / "echosim_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_main_combined_table() -> None:
    acc = pd.read_csv(FULL_RES / "main_acc.csv").set_index("Method")
    aurc = pd.read_csv(FULL_RES / "main_AURC.csv").set_index("Method")
    brier = pd.read_csv(FULL_RES / "main_Brier.csv").set_index("Method")
    ece = pd.read_csv(FULL_RES / "main_ECE.csv").set_index("Method")
    cig = pd.read_csv(FULL_RES / "main_CIG_on_wrong.csv").set_index("Method")
    keff = pd.read_csv(FULL_RES / "main_keff_MAE.csv").set_index("Method")

    methods = [
        "Top-1", "Majority", "Naive-Bayes", "MMR+NB", "Exact-dedup+NB",
        "TFIDF-dedup+NB", "MinHash-dedup+NB", "Embed-dedup+NB",
        "Skeleton-dedup+NB", "EntityNov-dedup+NB", "Hard-dedup+NB",
        "Rahadi-MC+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-GLS-unc",
        "ECHO-MPF", "Hard-dedup (oracle D)", "ECHO (oracle D)",
    ]
    non_orc = [m for m in methods if "oracle" not in m]

    def col_vals(df: pd.DataFrame, col: str) -> dict[str, float]:
        return {m: fmt_mean_std_val(df.loc[m, col])[0] for m in non_orc}

    bests = {
        "clean_acc": max(col_vals(acc, "clean").values()),
        "c0_acc": max(col_vals(acc, "c=0").values()),
        "c3_acc": max(col_vals(acc, "c=3").values()),
        "c8_acc": max(col_vals(acc, "c=8").values()),
        "c8_aurc": min(col_vals(aurc, "c=8").values()),
        "c8_brier": min(col_vals(brier, "c=8").values()),
        "c8_ece": min(col_vals(ece, "c=8").values()),
        "c8_cig": min(abs(v) for v in col_vals(cig, "c=8").values()),
        "c8_keff": min(col_vals(keff, "c=8").values()),
    }

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Confirmatory 3-seed \textbf{EchoBench v2} main results (\texttt{TriviaQA rc.web}, \texttt{offset=3000}, $N_{\mathrm{test}}{=}240$ clean / $236$ paired at $c{=}8$; mean$\pm$std across seeds 0--2). Bold marks best non-oracle mean per column. \texttt{clean} injects zero synthetic copies (std $=0.000$ across all seeds).}",
        r"\label{tab:main_combined}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r"Method & \texttt{clean} Acc $\uparrow$ & $c{=}0$ Acc $\uparrow$ & $c{=}3$ Acc $\uparrow$ & $c{=}8$ Acc $\uparrow$ & $c{=}8$ AURC $\downarrow$ & $c{=}8$ Brier $\downarrow$ & $c{=}8$ ECE $\downarrow$ & $c{=}8$ $\mathrm{CIG}_{\mathrm{wrong}}$ ($\to 0$) & $c{=}8$ $k_{\mathrm{eff}}$ MAE $\downarrow$ \\",
        r"\midrule",
    ]
    for m in methods:
        is_orc = "oracle" in m
        if m == "Hard-dedup+NB":
            lines.append(r"\midrule")
        if m == "Hard-dedup (oracle D)":
            lines.append(r"\midrule")
        name = rf"\textit{{{tex_esc(m)}}}" if is_orc else rf"\texttt{{{tex_esc(m)}}}"

        def fmt_cell(df: pd.DataFrame, col: str, key: str, by_abs: bool = False) -> str:
            val, raw = fmt_mean_std_val(df.loc[m, col])
            if col == "clean":
                txt = f"{val:.3f}"
            else:
                txt = raw
            cmp_val = abs(val) if by_abs else val
            if not is_orc and abs(cmp_val - bests[key]) < 1e-9:
                return rf"\textbf{{{txt}}}"
            return txt

        row = [
            name,
            fmt_cell(acc, "clean", "clean_acc"),
            fmt_cell(acc, "c=0", "c0_acc"),
            fmt_cell(acc, "c=3", "c3_acc"),
            fmt_cell(acc, "c=8", "c8_acc"),
            fmt_cell(aurc, "c=8", "c8_aurc"),
            fmt_cell(brier, "c=8", "c8_brier"),
            fmt_cell(ece, "c=8", "c8_ece"),
            fmt_cell(cig, "c=8", "c8_cig", by_abs=True),
            fmt_cell(keff, "c=8", "c8_keff"),
        ]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    (TEX_DIR / "main_combined.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_significance_table() -> None:
    df = pd.read_csv(FULL_RES / "e1_significance.csv")
    df = df[df["family"] == "primary"].copy()
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Pre-registered primary comparisons ($m{=}6$, question-level cluster bootstrap, $B{=}5{,}000$, seeds 0--2 averaged per question prior to resampling, Holm--Bonferroni adjusted). Bold $p_{\mathrm{Holm}}$ indicates significance at $\alpha{=}0.05$. Note: for paired binary accuracy and Brier differences, \texttt{p\_wilcox} is the paired Wilcoxon signed-rank test on question-averaged outcomes; $d_z$ is undefined for dataset-level AURC.}",
        r"\label{tab:sig}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Comparison & Metric & $N$ & $\Delta$ & 95\% CI & $d_z$ & $p_{\mathrm{boot}}$ & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        comp = tex_esc(r["comparison"])
        metric = tex_esc(r["metric"])
        n = int(r["n_clusters"])
        diff = f"{r['diff']:+.4f}"
        ci = f"[{r['lo']:+.4f}, {r['hi']:+.4f}]"
        dz = "--" if pd.isna(r["dz"]) else f"{r['dz']:+.3f}"
        p = f"{r['p']:.4f}"
        ph = f"{r['p_holm']:.4f}"
        if r["p_holm"] < 0.05:
            ph = rf"\textbf{{{ph}}}"
        lines.append(f"{comp} & {metric} & {n} & {diff} & {ci} & {dz} & {p} & {ph} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    (TEX_DIR / "significance.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_retrieval_blindness_table() -> None:
    df = pd.read_csv(FULL_RES / "e1_retrieval_blindness.csv")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Retrieval blindness under increasing echo contamination (\texttt{EchoBench v2}, $k{=}8$, mean across 3 seeds). Standard relevance metrics remain high while distinct-origin coverage drops sharply.}",
        r"\label{tab:ret_blind}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Cond. & Rec@$k$ & Prec@$k$ & MRR@$k$ & nDCG@$k$ & OrigCov@$k$ & \#Origins@$k$ \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"\\texttt{{{tex_esc(r['cond'])}}} & {r['recall_k']:.3f} & {r['precision_k']:.3f} & "
            f"{r['mrr_k']:.3f} & {r['ndcg_k']:.3f} & {r['origin_cov_k']:.3f} & {r['distinct_origins_k']:.2f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX_DIR / "retrieval_blindness.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_heldout_and_dep_tables() -> None:
    df = pd.read_csv(LIGHT_RES / "e5_heldout_s0.csv")
    regimes = ["in-dist", "exact", "template", "partial", "multigen-3hop", "summary", "held-out", "adversarial", "llm_para_n30"]
    reg_short = {
        "in-dist": "in-dist",
        "exact": "exact",
        "template": "template",
        "partial": "partial",
        "multigen-3hop": "3-hop",
        "summary": "summary",
        "held-out": "held-out",
        "adversarial": "advers.",
        "llm_para_n30": "LLM-para*",
    }
    methods = [
        "Naive-Bayes", "TFIDF-dedup+NB", "MinHash-dedup+NB", "Skeleton-dedup+NB",
        "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO-cap", "ECHO-GLS", "ECHO-MPF", "ECHO (oracle D)",
    ]
    non_orc = [m for m in methods if "oracle" not in m]

    piv_acc = df.pivot(index="method", columns="setting", values="acc")
    piv_aurc = df.pivot(index="method", columns="setting", values="AURC")

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Single-seed (\texttt{seed 0}) distribution shift across 9 derivation operators at $c{=}8$ (\texttt{Acc / AURC}; higher Acc and lower AURC are better). Bold marks best non-oracle \textbf{Acc} (left) or \textbf{AURC} (right) per regime. $^*$\texttt{LLM-para} uses \texttt{Qwen2.5-0.5B-Instruct} (1 copy, $N_{\mathrm{test}}{=}28$ active questions).}",
        r"\label{tab:heldout}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(regimes) + "}",
        r"\toprule",
        "Method & " + " & ".join(reg_short[r] for r in regimes) + r" \\",
        r"\midrule",
    ]
    best_acc = {r: piv_acc.loc[non_orc, r].max() for r in regimes}
    best_aurc = {r: piv_aurc.loc[non_orc, r].min() for r in regimes}
    for m in methods:
        is_orc = "oracle" in m
        if is_orc:
            lines.append(r"\midrule")
        name = rf"\textit{{{tex_esc(m)}}}" if is_orc else rf"\texttt{{{tex_esc(m)}}}"
        cells = []
        for r in regimes:
            a, u = piv_acc.loc[m, r], piv_aurc.loc[m, r]
            as_ = rf"\textbf{{{a:.3f}}}" if (not is_orc and abs(a - best_acc[r]) < 1e-9) else f"{a:.3f}"
            us_ = rf"\textbf{{{u:.3f}}}" if (not is_orc and abs(u - best_aurc[r]) < 1e-9) else f"{u:.3f}"
            cells.append(f"{as_}/{us_}")
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    (TEX_DIR / "heldout_s0.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Pairwise detector AUROC table
    dq = pd.read_csv(LIGHT_RES / "e5_dependence_quality_s0.csv")
    det_order = ["Learned (ECHO)", "exact", "tfidf", "minhash", "embed", "skeleton", "entity_novelty"]
    det_label = {
        "Learned (ECHO)": "Learned (ECHO)",
        "exact": "Exact",
        "tfidf": "TF-IDF",
        "minhash": "MinHash-3",
        "embed": "Embed-cos",
        "skeleton": "Skeleton",
        "entity_novelty": "Entity-Nov.",
    }
    piv_auc = dq.pivot(index="detector", columns="regime", values="AUC")
    piv_sc = dq.pivot(index="detector", columns="regime", values="AUC_same_claim")
    lines2 = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Single-seed (\texttt{seed 0}) pairwise dependence detection across 9 regimes (\texttt{AUROC / same\_claim AUROC}). Bold marks highest per column. Note \texttt{Embed-cos} exceeds \texttt{Learned (ECHO)} on real \texttt{LLM-para*} ($0.946$ vs.\ $0.937$), and \texttt{MinHash-3}/\texttt{Entity-Nov.} edge out \texttt{Learned (ECHO)} on \texttt{template}/\texttt{partial}.}",
        r"\label{tab:dep_quality}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + "c" * len(regimes) + "}",
        r"\toprule",
        "Detector & " + " & ".join(reg_short[r] for r in regimes) + r" \\",
        r"\midrule",
    ]
    b_auc = {r: piv_auc.loc[det_order, r].max() for r in regimes}
    b_sc = {r: piv_sc.loc[det_order, r].max() for r in regimes}
    for d in det_order:
        cells = []
        for r in regimes:
            a, s = piv_auc.loc[d, r], piv_sc.loc[d, r]
            as_ = rf"\textbf{{{a:.3f}}}" if abs(a - b_auc[r]) < 1e-9 else f"{a:.3f}"
            ss_ = rf"\textbf{{{s:.3f}}}" if abs(s - b_sc[r]) < 1e-9 else f"{s:.3f}"
            cells.append(f"{as_}/{ss_}")
        lines2.append(det_label[d] + " & " + " & ".join(cells) + r" \\")
    lines2 += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    (TEX_DIR / "dep_quality_s0.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")


def build_ir_table() -> None:
    df = pd.read_csv(LIGHT_RES / "e7_ir_s0.csv")
    sel_order = ["topB", "mmr_cos", "mmr_dep", "ir", "ir_dpp", "basis_dpp"]
    sel_label = {
        "topB": "top-$B$",
        "mmr_cos": r"\texttt{mmr\_cos}",
        "mmr_dep": r"\texttt{mmr\_dep}",
        "ir": r"\texttt{ECHO-IR}",
        "ir_dpp": r"\texttt{ECHO-DPP}",
        "basis_dpp": r"\texttt{BasisDPP$^\dagger$}",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Fixed-budget passage selection at $c{=}8$ (\texttt{seed 0}). $^\dagger$Approximate \texttt{BasisDPP-RAG} kernel (OpenReview \texttt{abw1AA4w6X} returned HTTP 403).}",
        r"\label{tab:ir}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{$B{=}4$} & \multicolumn{2}{c}{$B{=}6$} & \multicolumn{2}{c}{$B{=}8$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Selector & Acc $\uparrow$ & AURC $\downarrow$ & Acc $\uparrow$ & AURC $\downarrow$ & Acc $\uparrow$ & AURC $\downarrow$ \\",
        r"\midrule",
    ]
    b_acc = {b: df[df["budget"] == b]["acc"].max() for b in [4, 6, 8]}
    b_aurc = {b: df[df["budget"] == b]["AURC"].min() for b in [4, 6, 8]}
    for s in sel_order:
        cells = [sel_label[s]]
        for b in [4, 6, 8]:
            row = df[(df["budget"] == b) & (df["selector"] == s)].iloc[0]
            a, u = row["acc"], row["AURC"]
            cells.append(rf"\textbf{{{a:.3f}}}" if abs(a - b_acc[b]) < 1e-9 else f"{a:.3f}")
            cells.append(rf"\textbf{{{u:.3f}}}" if abs(u - b_aurc[b]) < 1e-9 else f"{u:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TEX_DIR / "ir_s0.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_generation_table() -> None:
    df = pd.read_csv(LIGHT_RES / "e8_generation_s0_n30.csv")
    b_cor = df["correct"].max()
    b_em = df["exact_match"].max()
    b_f1 = df["token_f1"].max()
    b_fol = df["echo_follow"].min()
    b_ans = df["acc_on_answered"].max()
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{End-to-end generation (\texttt{Qwen/Qwen2.5-0.5B-Instruct}, $N{=}30$, $c{=}8$, \texttt{seed 0}). With $N{=}30$, one question equals $3.3$\,pp, so these comparisons are directional rather than powered for significance testing.}",
        r"\label{tab:gen}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"System & Correct $\uparrow$ & EM $\uparrow$ & Token F1 $\uparrow$ & Echo-Follow $\downarrow$ & Abstain & Acc (Ans.) $\uparrow$ & Prompt Tok. & Time (s) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        def bmax(v: float, best: float) -> str:
            return rf"\textbf{{{v:.3f}}}" if abs(v - best) < 1e-9 else f"{v:.3f}"
        def bmin(v: float, best: float) -> str:
            return rf"\textbf{{{v:.3f}}}" if abs(v - best) < 1e-9 else f"{v:.3f}"
        lines.append(
            f"\\texttt{{{tex_esc(r['system'])}}} & {bmax(r['correct'], b_cor)} & "
            f"{bmax(r['exact_match'], b_em)} & {bmax(r['token_f1'], b_f1)} & "
            f"{bmin(r['echo_follow'], b_fol)} & {r['abstain']:.3f} & "
            f"{bmax(r['acc_on_answered'], b_ans)} & {int(r['prompt_tokens']):,} & {r['sec']:.1f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    (TEX_DIR / "generation_n30.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_triviaqa_lex_table() -> None:
    df = pd.read_csv(LIGHT_RES / "e10_triviaqa_lex_eval_s0.csv")
    strata = [
        ("all_clean", "All clean ($N{=}240$)"),
        ("lex_dup (cross-dom jac>=0.25)", r"Cross-dom.\ lex.\ dup ($N{=}49$)"),
        ("no_lex_dup (cross-dom jac<0.25)", r"No lex.\ dup ($N{=}191$)"),
    ]
    methods = [
        "Naive-Bayes", "MinHash-dedup+NB", "Embed-dedup+NB",
        "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF",
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Non-circular cross-domain lexical audit on truly \texttt{clean} TriviaQA (\texttt{seed 0}; stratified by raw cross-domain 3-shingle Jaccard $\ge 0.25$, independent of model predictions). \texttt{Embed-dedup+NB} degrades clean accuracy sharply.}",
        r"\label{tab:clean_audit}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r" & \multicolumn{3}{c}{All clean ($N{=}240$)} & \multicolumn{3}{c}{Cross-dom.\ lex.\ dup ($N{=}49$)} & \multicolumn{3}{c}{No lex.\ dup ($N{=}191$)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"Method & Acc $\uparrow$ & Brier $\downarrow$ & AURC $\downarrow$ & Acc $\uparrow$ & Brier $\downarrow$ & AURC $\downarrow$ & Acc $\uparrow$ & Brier $\downarrow$ & AURC $\downarrow$ \\",
        r"\midrule",
    ]
    for m in methods:
        cells = [rf"\texttt{{{tex_esc(m)}}}"]
        for sk, _ in strata:
            sub = df[df["stratum"] == sk]
            row = sub[sub["method"] == m].iloc[0]
            ba, bb, bu = sub["acc"].max(), sub["Brier"].min(), sub["AURC"].min()
            cells.append(rf"\textbf{{{row['acc']:.3f}}}" if abs(row["acc"] - ba) < 1e-9 else f"{row['acc']:.3f}")
            cells.append(rf"\textbf{{{row['Brier']:.3f}}}" if abs(row["Brier"] - bb) < 1e-9 else f"{row['Brier']:.3f}")
            cells.append(rf"\textbf{{{row['AURC']:.3f}}}" if abs(row["AURC"] - bu) < 1e-9 else f"{row['AURC']:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table*}"]
    (TEX_DIR / "triviaqa_lex_s0.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_shift_figure() -> None:
    dq = pd.read_csv(LIGHT_RES / "e5_dependence_quality_s0.csv")
    he = pd.read_csv(LIGHT_RES / "e5_heldout_s0.csv")
    regimes = ["in-dist", "exact", "template", "partial", "multigen-3hop", "summary", "held-out", "adversarial", "llm_para_n30"]
    labels = ["In-dist", "Exact", "Template", "Partial", "3-hop", "Summary", "Held-out", "Advers.", "LLM-para\n(N=28)"]
    x = np.arange(len(regimes))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
    det_styles = [
        ("Learned (ECHO)", "Learned (ECHO)", OI["blue"], "o", "-"),
        ("embed", "Embed-cos", OI["orange"], "s", "--"),
        ("tfidf", "TF-IDF", OI["green"], "^", "-."),
        ("minhash", "MinHash-3", OI["vermilion"], "D", ":"),
        ("skeleton", "Masked Skeleton", OI["purple"], "v", ":"),
        ("entity_novelty", "Entity Novelty", OI["sky"], "P", "--"),
    ]
    for key, lbl, col, mk, ls in det_styles:
        vals = [float(dq[(dq["regime"] == r) & (dq["detector"] == key)]["AUC"].iloc[0]) for r in regimes]
        ax1.plot(x, vals, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax1.set_ylim(0.78, 1.01)
    ax1.set_ylabel("Pairwise Dependence AUROC", fontsize=9.5)
    ax1.set_title("(a) Detector AUROC Across Shift Regimes (seed 0)", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=7.5, frameon=True, loc="lower left")

    m_styles = [
        ("ECHO-MPF", "ECHO-MPF", OI["blue"], "o", "-"),
        ("ECHO-GLS", "ECHO-GLS", OI["sky"], "s", "-"),
        ("ECHO-cap", "ECHO-cap", OI["purple"], "^", "-."),
        ("Hard-dedup+NB", "Hard-dedup+NB", OI["black"], "x", "--"),
        ("MinHash-dedup+NB", "MinHash-dedup+NB", OI["vermilion"], "D", ":"),
        ("TFIDF-dedup+NB", "TFIDF-dedup+NB", OI["green"], "v", ":"),
        ("Naive-Bayes", "Naive-Bayes", OI["grey"], ".", "--"),
    ]
    for key, lbl, col, mk, ls in m_styles:
        vals = [float(he[(he["setting"] == r) & (he["method"] == key)]["acc"].iloc[0]) for r in regimes]
        ax2.plot(x, vals, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.7, markersize=5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax2.set_ylim(0.41, 0.63)
    ax2.set_ylabel("Downstream QA Accuracy (c=8)", fontsize=9.5)
    ax2.set_title("(b) QA Accuracy Under Shift (seed 0)", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=7.2, frameon=True, loc="lower left", ncol=2)

    fig.tight_layout()
    save_fig(fig, LIGHT_FIG / "fig_shift_summary")


def build_generation_figure() -> None:
    df = pd.read_csv(LIGHT_RES / "e8_generation_s0_n30.csv")
    labels = [s.replace("_", "\n") for s in df["system"]]
    x = np.arange(len(df))
    w = 0.27

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85))
    ax1.bar(x - w, df["correct"], width=w, label="Correct", color=OI["blue"])
    ax1.bar(x, df["exact_match"], width=w, label="Exact Match", color=OI["sky"])
    ax1.bar(x + w, df["token_f1"], width=w, label="Token F1", color=OI["green"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylim(0.0, 0.68)
    ax1.set_ylabel("Score (N=30, c=8, seed 0)", fontsize=9.5)
    ax1.set_title("(a) Answer Quality: Qwen2.5-0.5B-Instruct", fontsize=10, fontweight="bold")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8, frameon=True, loc="upper left")

    colors = [OI["vermilion"] if s == "vanilla" else (OI["orange"] if s == "echo" else OI["blue"]) for s in df["system"]]
    sc = ax2.scatter(df["prompt_tokens"] / 1000.0, df["echo_follow"], s=95, c=colors, edgecolors="black", linewidth=0.7, zorder=4)
    offsets = {
        "vanilla": (-44, 5),
        "vanilla_warn": (-60, -12),
        "exact_dedup": (-56, 5),
        "minhash_dedup": (-22, -15),
        "embed_dedup": (-22, 13),
        "dedup": (5, 11),
        "echo": (7, 2),
        "echo_mpf": (7, -3),
    }
    for _, r in df.iterrows():
        dx, dy = offsets.get(r["system"], (6, 4))
        ax2.annotate(
            r["system"],
            (r["prompt_tokens"] / 1000.0, r["echo_follow"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
        )
    ax2.set_xlabel("Total Prompt Tokens (thousands, 30 queries)", fontsize=9.5)
    ax2.set_ylabel("Echo-Follow Rate (lower is better)", fontsize=9.5)
    ax2.set_ylim(0.07, 0.23)
    ax2.set_xlim(11.5, 34.0)
    ax2.set_title("(b) Prompt Budget vs. Echo-Following", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, LIGHT_FIG / "fig_generation_n30")


def main() -> None:
    build_echosim_table()
    build_main_combined_table()
    build_significance_table()
    build_retrieval_blindness_table()
    build_heldout_and_dep_tables()
    build_ir_table()
    build_generation_table()
    build_triviaqa_lex_table()
    build_shift_figure()
    build_generation_figure()
    print("Generated tables:", sorted(p.name for p in TEX_DIR.glob("*.tex")))
    print("Generated figures:", sorted(p.name for p in LIGHT_FIG.glob("fig_*.*")))


if __name__ == "__main__":
    main()
