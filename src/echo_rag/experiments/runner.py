"""Complete ECHO-RAG v2 experiment runner (E0-E11): fair tuning, valid cluster stats, NatProv-Bench, cross-dataset."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from echo_rag.backends.base import Backend, Store
from echo_rag.backends.hf import HFBackend, peak_memory_mb
from echo_rag.backends.mock import MockBackend, MockLLM
from echo_rag.config import EchoConfig
from echo_rag.data.datasets import load_hotpotqa_questions, load_ramdocs_questions
from echo_rag.data.echobench import load_or_build_base_questions, make_pools
from echo_rag.data.echosim import run_echosim_suite
from echo_rag.data.natural_provenance import build_natprov_bench, export_human_annotation_kit
from echo_rag.experiments.natural_audit import audit_natural_echoes
from echo_rag.experiments.reporting import (
    format_main_table,
    plot_ablations_bar,
    plot_accuracy_vs_echo,
    plot_architecture_diagram,
    plot_cig_vs_echo,
    plot_ir_budget,
    plot_jensen_gap_theory,
    plot_keff_scatter,
    plot_natprov_transfer,
    plot_provenance_graph_example,
    plot_risk_coverage_reliability,
    plot_roc_pr_curves,
    plot_scaling_overhead,
    plot_sensitivity_heatmap,
    plot_significance_forest,
    to_latex,
    write_manifest,
)
from echo_rag.fusion.aggregators import (
    BASELINES,
    METHODS,
    NON_LEARNED_DEDUP_BASELINES,
    collect,
    eval_method,
    fuse,
)
from echo_rag.fusion.digest import build_prompts
from echo_rag.fusion.retrieval import eval_selection, select_passages
from echo_rag.models.dependence import (
    DepModel,
    attach_D,
    attach_heuristic_D,
    collect_pair_arrays,
    evaluate_dependence_pairs,
    tune_threshold_on_val,
)
from echo_rag.models.features import FEAT_GROUPS, FEAT_NAMES, pair_features
from echo_rag.models.reliability import RelModel, attach_r
from echo_rag.theory.verification import (
    verify_proposition_1_mc,
    verify_proposition_2_flip,
    verify_proposition_3_corroboration_preservation,
    verify_proposition_5_cluster_cap_distortion,
    verify_theorem_4_jensen_overconfidence,
)
from echo_rag.utils.stats import (
    binary_mde,
    brier_score,
    cluster_metric_bootstrap,
    cluster_paired_bootstrap,
    ece_score,
    fit_T,
    holm_bonferroni,
    mcnemar_exact,
    retrieval_metrics,
)
from echo_rag.utils.text import contains_ans, exact_match, norm, token_f1

HEURISTIC_KEYS = [
    ("exact", "D_exact"),
    ("tfidf", "D_tfidf"),
    ("minhash", "D_minhash"),
    ("minhash5", "D_minhash5"),
    ("embed", "D_embed"),
    ("skeleton", "D_skeleton"),
    ("entity_novelty", "D_entity_novelty"),
]

ECHO_METHODS = ["ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-GLS-unc", "ECHO-MPF"]


def _cname(c: int | None) -> str:
    return "clean" if c is None else f"c={c}"


def _attach_all_heuristics(pools: list[dict[str, Any]]) -> None:
    for kind, key in HEURISTIC_KEYS:
        attach_heuristic_D(pools, kind, key)


def _method_thr(name: str, frozen: dict[str, Any]) -> float:
    thrs = frozen.get("thresholds", {})
    mapping = {
        "Exact-dedup+NB": "exact",
        "TFIDF-dedup+NB": "tfidf",
        "MinHash-dedup+NB": "minhash",
        "MinHash5-dedup+NB": "minhash5",
        "Embed-dedup+NB": "embed",
        "Skeleton-dedup+NB": "skeleton",
        "EntityNov-dedup+NB": "entity_novelty",
        "Hard-dedup+NB": "learned",
        "ECHO-cap": "learned",
        "ECHO": "learned",
        "ECHO-GLS": "learned",
        "ECHO-GLS-unc": "learned",
        "ECHO-MPF": "learned",
    }
    key = mapping.get(name, "learned")
    return float(thrs.get(key, 0.5))


def _tune_all_on_val(
    pv_tune: list[dict[str, Any]],
    default_thr: float = 0.5,
    default_reg: float = 0.15,
) -> dict[str, Any]:
    """Tune EVERY detector threshold, MMR lambda, and GLS ridge strictly on validation pools."""
    grid = np.linspace(0.10, 0.90, 17)
    thresholds: dict[str, float] = {}
    for kind, key in HEURISTIC_KEYS:
        thresholds[kind] = 0.5 if kind == "exact" else tune_threshold_on_val(pv_tune, key=key, grid=grid, metric="f1")
    thresholds["learned"] = tune_threshold_on_val(pv_tune, key="D", grid=grid, metric="f1")

    # Tune GLS ridge on val AURC
    best_reg, best_aurc = default_reg, 1e9
    for reg in (0.05, 0.15, 0.30, 0.60):
        m, _, _ = eval_method(pv_tune, pv_tune, "ECHO-GLS", k=8, thr=thresholds["learned"], reg=reg)
        if m["AURC"] < best_aurc:
            best_aurc, best_reg = m["AURC"], float(reg)

    # Tune MMR lambda on val AURC
    best_mmr_lam, best_mmr_aurc = 0.5, 1e9
    for lam in (0.3, 0.5, 0.7):
        m, _, _ = eval_method(pv_tune, pv_tune, "MMR+NB", k=8, mmr_lam=lam)
        if m["AURC"] < best_mmr_aurc:
            best_mmr_aurc, best_mmr_lam = m["AURC"], float(lam)

    # Pick strongest non-learned dedup baseline strictly on val accuracy at c=8
    best_nl_name, best_nl_acc = "MinHash-dedup+NB", -1.0
    for name in NON_LEARNED_DEDUP_BASELINES:
        thr_b = thresholds.get(
            {"Exact-dedup+NB": "exact", "TFIDF-dedup+NB": "tfidf", "MinHash-dedup+NB": "minhash",
             "Embed-dedup+NB": "embed", "Skeleton-dedup+NB": "skeleton", "EntityNov-dedup+NB": "entity_novelty"}[name],
            0.5,
        )
        m, _, _ = eval_method(pv_tune, pv_tune, name, k=8, thr=thr_b)
        if m["acc"] > best_nl_acc:
            best_nl_acc, best_nl_name = m["acc"], name

    return dict(
        thresholds=thresholds,
        gls_reg=best_reg,
        mmr_lam=best_mmr_lam,
        best_non_learned_dedup_val=best_nl_name,
        best_non_learned_dedup_val_acc=best_nl_acc,
    )


def _eval_natprov(
    natprov: dict[str, Any],
    dep_models: dict[str, DepModel],
    out: Path,
    n_boot: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate zero-shot synthetic-to-natural transfer on CC-News NatProv-Bench (event-clustered bootstrap)."""
    pairs = natprov.get("pairs", [])
    if not pairs:
        return pd.DataFrame(), pd.DataFrame()

    val_p = [p for p in pairs if p["split"] == "val"]
    test_p = [p for p in pairs if p["split"] == "test"]
    if len(test_p) < 20 or len({p["label"] for p in test_p}) < 2:
        return pd.DataFrame(), pd.DataFrame()

    fidx = {n: i for i, n in enumerate(FEAT_NAMES)}
    heuristic_specs = [
        ("Exact", lambda F: np.zeros(len(F))),  # placeholder filled below
        ("TF-IDF", lambda F: np.clip(F[:, fidx["tfidf_cos"]], 0.0, 1.0)),
        ("MinHash-3", lambda F: np.clip(F[:, fidx["minhash"]], 0.0, 1.0)),
        ("Embed-cos", lambda F: np.clip(F[:, fidx["cos"]], 0.0, 1.0)),
        ("Masked-Skeleton", lambda F: np.clip(F[:, fidx["skeleton_jac"]], 0.0, 1.0)),
        ("Entity-Novelty", lambda F: np.clip(1.0 - F[:, fidx["ent_novelty"]], 0.0, 1.0)),
    ]

    def get_scores(ps: list[dict[str, Any]], use_raw: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        fkey = "feat_raw" if use_raw else "feat_masked"
        F = np.stack([p[fkey] for p in ps], axis=0)
        y = np.array([p["label"] for p in ps], dtype=float)
        ev = np.array([p["event_key"] for p in ps])
        scores: dict[str, np.ndarray] = {}
        for name, fn in heuristic_specs:
            if name == "Exact":
                scores[name] = np.array([1.0 if norm(p["text_a"]) == norm(p["text_b"]) else 0.0 for p in ps], dtype=float)
            else:
                scores[name] = fn(F).astype(float)
        for dm_name, dm in dep_models.items():
            scores[dm_name] = dm.predict_pairs(F).astype(float)
        return y, scores, ev

    yv, sv_m, _ = get_scores(val_p, use_raw=False)
    yt, st_m, ev_t = get_scores(test_p, use_raw=False)
    yt_r, st_r, _ = get_scores(test_p, use_raw=True)

    # Tune binarization threshold strictly on val event split
    val_thrs: dict[str, float] = {}
    for name, sc in sv_m.items():
        if len(np.unique(yv)) < 2 or name == "Exact":
            val_thrs[name] = 0.5
            continue
        best_t, best_f1 = 0.5, -1.0
        for thr in np.linspace(0.05, 0.95, 19):
            f1 = float(f1_score(yv, sc > thr, zero_division=0))
            if f1 > best_f1:
                best_f1, best_t = f1, float(thr)
        val_thrs[name] = best_t

    strata_masks = {
        "all_masked": np.ones(len(test_p), dtype=bool),
        "near_verbatim_vs_indep": np.array([p["stratum"] in ("wire_near_verbatim", "independent_same_event") for p in test_p]),
        "rewritten_low_lex_vs_indep": np.array([p["stratum"] in ("wire_rewritten_low_lex", "independent_same_event") for p in test_p]),
    }

    rows = []
    for sname, mk in strata_masks.items():
        if mk.sum() < 10 or len(np.unique(yt[mk])) < 2:
            continue
        for name, sc in st_m.items():
            thr = val_thrs[name]
            pred = sc[mk] > thr
            neg = yt[mk] < 0.5
            pos = ~neg
            rows.append(
                dict(
                    stratum=sname,
                    detector=name,
                    n_pairs=int(mk.sum()),
                    n_pos=int(pos.sum()),
                    n_neg=int(neg.sum()),
                    thr_val=thr,
                    AUC=float(roc_auc_score(yt[mk], sc[mk])),
                    AP=float(average_precision_score(yt[mk], sc[mk])),
                    F1=float(f1_score(yt[mk], pred, zero_division=0)),
                    Precision=float(precision_score(yt[mk], pred, zero_division=0)),
                    Recall=float(recall_score(yt[mk], pred, zero_division=0)),
                    FMR=float(pred[neg].mean()) if neg.any() else float("nan"),
                    FSR=float((~pred[pos]).mean()) if pos.any() else float("nan"),
                    ECE_det=ece_score(np.clip(sc[mk], 0.0, 1.0), yt[mk]),
                    Brier_det=brier_score(np.clip(sc[mk], 0.0, 1.0), yt[mk]),
                )
            )
    # Also log raw (unmasked) sensitivity row for all detectors
    for name, sc in st_r.items():
        thr = val_thrs[name]
        pred = sc > thr
        neg = yt_r < 0.5
        rows.append(
            dict(
                stratum="all_unmasked_sensitivity",
                detector=name,
                n_pairs=len(yt_r),
                n_pos=int((yt_r >= 0.5).sum()),
                n_neg=int(neg.sum()),
                thr_val=thr,
                AUC=float(roc_auc_score(yt_r, sc)),
                AP=float(average_precision_score(yt_r, sc)),
                F1=float(f1_score(yt_r, pred, zero_division=0)),
                Precision=float(precision_score(yt_r, pred, zero_division=0)),
                Recall=float(recall_score(yt_r, pred, zero_division=0)),
                FMR=float(pred[neg].mean()) if neg.any() else float("nan"),
                FSR=float((~pred[~neg]).mean()) if (~neg).any() else float("nan"),
                ECE_det=ece_score(np.clip(sc, 0.0, 1.0), yt_r),
                Brier_det=brier_score(np.clip(sc, 0.0, 1.0), yt_r),
            )
        )

    nat_df = pd.DataFrame(rows)
    plot_natprov_transfer(nat_df, out)
    plot_roc_pr_curves(
        yt,
        {k: v for k, v in st_m.items() if k in ("TF-IDF", "MinHash-3", "Embed-cos", "Masked-Skeleton", "Entity-Novelty", "gbdt_content_transfer", "gbdt_all", "logreg_content_transfer")},
        "NatProv-Bench (attribution-masked)",
        "fig_natprov_roc_pr",
        out,
    )

    # Event-clustered bootstrap comparing best learned model vs best heuristic on val
    heur_names = [n for n, _ in heuristic_specs]
    best_h_val = max(heur_names, key=lambda n: roc_auc_score(yv, sv_m[n]) if len(np.unique(yv)) > 1 else 0.0)
    sig_rows = []
    for dm_name in dep_models:
        if dm_name not in st_m:
            continue
        res = cluster_metric_bootstrap(
            st_m[dm_name], yt, ev_t,
            lambda s, y: roc_auc_score(y, s) if len(np.unique(y)) > 1 else 0.5,
            n_boot=min(n_boot, 1000),
            seed=2026,
            conf_b=st_m[best_h_val],
            cor_b=yt,
        )
        sig_rows.append(
            dict(
                comparison=f"NatProv AUC: {dm_name} - {best_h_val}",
                best_heuristic_val=best_h_val,
                **res,
            )
        )
    nat_sig_df = pd.DataFrame(sig_rows)
    if not nat_sig_df.empty:
        nat_sig_df["p_holm"] = holm_bonferroni(nat_sig_df["p"].tolist())
    return nat_df, nat_sig_df


def run_all_experiments(cfg: EchoConfig) -> dict[str, Any]:
    out = cfg.resolve_out_dir()
    t_start = time.perf_counter()
    backend: Backend = (
        MockBackend()
        if cfg.mock
        else HFBackend(
            emb_model=cfg.emb_model,
            qa_model=cfg.qa_model,
            gen_model=cfg.gen_model,
            para_model=cfg.para_model,
            load_in_4bit=cfg.load_in_4bit,
        )
    )
    store = Store(backend, cache_dir=out / "cache")

    # Architecture & conceptual diagrams (always generated cleanly)
    plot_architecture_diagram(out)
    plot_provenance_graph_example(out)

    # ---- E0: Theory verification & EchoSim controlled simulation ----
    n_mc = 50_000 if cfg.profile.startswith("smoke") else 200_000
    prop1_df = verify_proposition_1_mc(trials=n_mc)
    prop1_df.to_csv(out / "results" / "e0_prop1_mc.csv", index=False)
    prop2_df = verify_proposition_2_flip()
    prop2_df.to_csv(out / "results" / "e0_prop2_flip.csv", index=False)
    prop3_df = verify_proposition_3_corroboration_preservation()
    prop3_df.to_csv(out / "results" / "e0_prop3_preservation.csv", index=False)
    thm4_df = verify_theorem_4_jensen_overconfidence()
    thm4_df.to_csv(out / "results" / "e0_thm4_jensen_gap.csv", index=False)
    plot_jensen_gap_theory(thm4_df, out)
    prop5_df = verify_proposition_5_cluster_cap_distortion()
    prop5_df.to_csv(out / "results" / "e0_prop5_cap_distortion.csv", index=False)

    sim_res = run_echosim_suite(
        n_train=1000 if cfg.profile.startswith("smoke") else 3000,
        n_val=600 if cfg.profile.startswith("smoke") else 2000,
        n_test=1500 if cfg.profile.startswith("smoke") else 5000,
    )
    sim_res["main_table"].round(3).to_csv(out / "results" / "e0_echosim_main.csv")
    to_latex(
        sim_res["main_table"].round(3),
        out / "tables" / "echosim_main.tex",
        f"Controlled EchoSim results (dependence AUC = {sim_res['dep_auc']:.3f}).",
        "tab:echosim",
    )

    # ---- Base questions & strictly disjoint splits (zero wrong_bank leakage!) ----
    base = load_or_build_base_questions(cfg, backend, out)
    assert len(base) >= 12, f"Too few usable questions ({len(base)}); raise n_stream."
    base = base[: cfg.n_q]
    perm = np.random.default_rng(cfg.split_seed).permutation(len(base))
    n_tr, n_va = int(0.4 * len(base)), int(0.2 * len(base))
    q_train = [base[i] for i in perm[:n_tr]]
    q_val = [base[i] for i in perm[n_tr : n_tr + n_va]]
    q_test = [base[i] for i in perm[n_tr + n_va :]]

    # Split-scoped wrong-answer banks (prevents answer vocabulary leakage across splits!)
    wb_train = [q["gold"] for q in q_train]
    wb_val = [q["gold"] for q in q_val]
    wb_test = [q["gold"] for q in q_test]

    # Log split manifest to verify zero qid overlap
    split_audit = dict(
        stream_offset=cfg.stream_offset,
        n_train=len(q_train),
        n_val=len(q_val),
        n_test=len(q_test),
        overlap_tr_va=len({q["qid"] for q in q_train} & {q["qid"] for q in q_val}),
        overlap_tr_te=len({q["qid"] for q in q_train} & {q["qid"] for q in q_test}),
        overlap_va_te=len({q["qid"] for q in q_val} & {q["qid"] for q in q_test}),
    )
    (out / "checkpoints" / "split_audit.json").write_text(json.dumps(split_audit, indent=2), encoding="utf-8")

    # ---- Build synthetic training pools & fit dependence + reliability models ----
    train_pools: list[dict[str, Any]] = []
    for c in cfg.train_copies:
        for s in cfg.train_seeds:
            train_pools.extend(
                make_pools(q_train, c, s, "indist", wb_train, store, cfg, desc=f"train c={c} s={s}")
            )
    # Include truly clean natural train pools + small template/partial mix for richer synthetic training?
    # Keep training strictly synthetic rule operators (zero natural news, zero LLM eval paraphraser leakage!)
    clean_train = make_pools(q_train, None, 100, "indist", wb_train, store, cfg, desc="train clean")
    tr_all = train_pools + clean_train

    val_cal_pools = make_pools(q_val, max(c for c in cfg.copies if c is not None), 900, "indist", wb_val, store, cfg, desc="val cal")
    val_clean_pools = make_pools(q_val, None, 900, "indist", wb_val, store, cfg, desc="val clean cal")

    dep_cols = FEAT_GROUPS[cfg.dep_feature_group]
    dep_main = DepModel(dep_cols, kind=cfg.dep_kind, seed=0).fit(tr_all, val_pools=val_cal_pools + val_clean_pools)
    dep_all = DepModel(FEAT_GROUPS["all"], kind="calibrated_gbdt", seed=0).fit(tr_all, val_pools=val_cal_pools + val_clean_pools)
    dep_v1 = DepModel(FEAT_GROUPS["v1_9feat"], kind="gbdt", seed=0).fit(tr_all)
    dep_logreg_ct = DepModel(FEAT_GROUPS["content_transfer"], kind="logreg", seed=0).fit(tr_all)
    dep_mlp_ct = DepModel(FEAT_GROUPS["content_transfer"], kind="mlp", seed=0).fit(tr_all)

    rel_model = RelModel(use_domain=True).fit(tr_all)
    rel_nodom = RelModel(use_domain=False).fit(tr_all)

    with (out / "checkpoints" / "models.pkl").open("wb") as f:
        pickle.dump(
            dict(
                dep_main=dep_main,
                dep_all=dep_all,
                dep_v1=dep_v1,
                rel_model=rel_model,
                rel_nodom=rel_nodom,
                dep_temp=dep_main.temp,
            ),
            f,
        )

    def prepare(
        qs: list[dict[str, Any]],
        c: int | None,
        seed: int,
        mode: str,
        wb: list[str],
        desc: str,
        echo_target: str = "wrong",
        retriever: str | None = None,
    ) -> list[dict[str, Any]]:
        pools = make_pools(qs, c, seed, mode, wb, store, cfg, desc=desc, echo_target=echo_target, retriever=retriever)
        attach_D(pools, dep_main)
        attach_r(pools, rel_model)
        _attach_all_heuristics(pools)
        return pools

    # ---- Validation-ONLY hyperparameter tuning (FREEZE before touching test!) ----
    attach_D(val_cal_pools, dep_main)
    attach_r(val_cal_pools, rel_model)
    _attach_all_heuristics(val_cal_pools)
    frozen = _tune_all_on_val(val_cal_pools, default_thr=cfg.cluster_thr, default_reg=cfg.gls_reg)
    (out / "checkpoints" / "config_frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    # ---- E1-E4: Main echo-intensity comparison (truly clean vs c=0 vs c=3 vs c=8) ----
    raw_rows: list[dict[str, Any]] = []
    keep: dict[tuple[Any, int], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    per_q: dict[tuple[str, str], list[np.ndarray]] = {}
    conf_q: dict[tuple[str, str], list[np.ndarray]] = {}
    qid_q: dict[tuple[str, str], list[str]] = {}
    ret_rows: list[dict[str, Any]] = []
    conds = [_cname(c) for c in cfg.copies]

    for c in cfg.copies:
        for s in cfg.seeds:
            pv = prepare(q_val, c, s, "indist", wb_val, f"val {_cname(c)} s{s}")
            pt = prepare(q_test, c, s, "indist", wb_test, f"test {_cname(c)} s{s}")
            keep[(c, s)] = (pv, pt)

            # Log standard retrieval metrics alongside distinct-origin coverage (E1 retrieval blindness diagnostic)
            for p in pt:
                rm = retrieval_metrics(p["origin"], p["has_ans"], cfg.k, p.get("n_total_ans_origins"))
                ret_rows.append(dict(cond=_cname(c), seed=s, qid=p["qid"], **rm))

            for name in METHODS:
                thr_m = _method_thr(name, frozen)
                m, conf, cor = eval_method(
                    pv, pt, name, cfg.k,
                    thr=thr_m,
                    reg=frozen["gls_reg"],
                    mmr_lam=frozen["mmr_lam"],
                    mpf_samples=cfg.mpf_samples,
                )
                raw_rows.append(dict(cond=_cname(c), seed=s, method=name, **m))
                per_q.setdefault((_cname(c), name), []).append(cor)
                conf_q.setdefault((_cname(c), name), []).append(conf)
                qid_q.setdefault((_cname(c), name), []).extend([p["qid"] for p in pt])

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out / "results" / "e1_raw.csv", index=False)
    ret_df = pd.DataFrame(ret_rows).groupby("cond")[["recall_k", "precision_k", "mrr_k", "ndcg_k", "origin_cov_k", "distinct_origins_k"]].mean().reindex(conds)
    ret_df.to_csv(out / "results" / "e1_retrieval_blindness.csv")

    for metric, cap in [
        ("acc", "Answer accuracy (mean$\\pm$std over seeds) on untouched confirmatory split."),
        ("ECE", "Expected calibration error (lower is better)."),
        ("Brier", "Brier score (lower is better)."),
        ("AURC", "Area under the risk--coverage curve (lower is better)."),
        ("acc80", "Accuracy at 80\\% coverage."),
        ("CIG_on_wrong", "Confidence Inflation Gap on wrong answers (ideal = 0)."),
        ("keff_MAE", "Mean absolute error of estimated independent origins."),
    ]:
        t, _ = format_main_table(raw_df, metric, METHODS, conds)
        to_latex(t, out / "tables" / f"main_{metric}.tex", cap, f"tab:main_{metric}")
        t.to_csv(out / "results" / f"main_{metric}.csv")

    # ---- Pre-registered cluster-bootstrap significance tests + Holm-Bonferroni ----
    c_hard = cfg.copies[-1]
    cond_hard = _cname(c_hard)
    best_nl = frozen["best_non_learned_dedup_val"]

    primary_specs = [
        ("ECHO-GLS vs Hard-dedup+NB (c=8 acc)", cond_hard, "ECHO-GLS", "Hard-dedup+NB", "acc"),
        ("ECHO-MPF vs Hard-dedup+NB (c=8 AURC)", cond_hard, "ECHO-MPF", "Hard-dedup+NB", "AURC"),
        ("ECHO-MPF vs Rahadi-MC+NB (c=8 AURC)", cond_hard, "ECHO-MPF", "Rahadi-MC+NB", "AURC"),
        (f"ECHO-GLS vs {best_nl} (c=8 acc)", cond_hard, "ECHO-GLS", best_nl, "acc"),
        ("ECHO-GLS vs Naive-Bayes (clean acc)", "clean", "ECHO-GLS", "Naive-Bayes", "acc"),
        ("ECHO-MPF vs Hard-dedup+NB (c=8 Brier)", cond_hard, "ECHO-MPF", "Hard-dedup+NB", "Brier"),
    ]
    sig_rows = []
    for label, cond, ours, base_m, metric in primary_specs:
        a_cor = np.concatenate(per_q[(cond, ours)])
        b_cor = np.concatenate(per_q[(cond, base_m)])
        a_conf = np.concatenate(conf_q[(cond, ours)])
        b_conf = np.concatenate(conf_q[(cond, base_m)])
        cids = qid_q[(cond, ours)]
        if metric == "acc":
            res = cluster_paired_bootstrap(a_cor, b_cor, cids, n_boot=cfg.boot, seed=2026)
            # Also exact McNemar on seed 0 (truly independent binary pairs)
            mc = mcnemar_exact(per_q[(cond, ours)][0], per_q[(cond, base_m)][0])
            p_disc = mc["n_disc"] / max(1, len(per_q[(cond, ours)][0]))
            mde = binary_mde(len(per_q[(cond, ours)][0]), p_disc)
            sig_rows.append(
                dict(family="primary", comparison=label, cond=cond, ours=ours, baseline=base_m, metric=metric,
                     p_mcnemar_s0=mc["p"], mde_80pct_s0=mde, **res)
            )
        elif metric == "Brier":
            a_b = (a_conf - a_cor) ** 2
            b_b = (b_conf - b_cor) ** 2
            res = cluster_paired_bootstrap(a_b, b_b, cids, n_boot=cfg.boot, seed=2026)
            sig_rows.append(dict(family="primary", comparison=label, cond=cond, ours=ours, baseline=base_m, metric=metric, **res))
        else:  # AURC via cluster resampling
            from echo_rag.utils.stats import aurc_score
            res = cluster_metric_bootstrap(
                a_conf, a_cor, cids, aurc_score, n_boot=min(cfg.boot, 1000), seed=2026, conf_b=b_conf, cor_b=b_cor
            )
            sig_rows.append(dict(family="primary", comparison=label, cond=cond, ours=ours, baseline=base_m, metric=metric, **res))

    sig_df = pd.DataFrame(sig_rows)
    sig_df["p_holm"] = holm_bonferroni(sig_df["p"].tolist())

    # Secondary exploratory comparisons (clearly flagged as secondary!)
    sec_rows = []
    for cond in conds:
        for ours in ("ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF"):
            res = cluster_paired_bootstrap(
                np.concatenate(per_q[(cond, ours)]),
                np.concatenate(per_q[(cond, "Hard-dedup+NB")]),
                qid_q[(cond, ours)],
                n_boot=min(cfg.boot, 2000),
                seed=2026,
            )
            sec_rows.append(dict(family="secondary", comparison=f"{ours} vs Hard-dedup+NB ({cond} acc)", cond=cond, ours=ours, baseline="Hard-dedup+NB", metric="acc", **res))
    sec_df = pd.DataFrame(sec_rows)
    sec_df["p_holm"] = holm_bonferroni(sec_df["p"].tolist())
    all_sig_df = pd.concat([sig_df, sec_df], ignore_index=True)
    all_sig_df.round(4).to_csv(out / "results" / "e1_significance.csv", index=False)
    to_latex(
        sig_df[["comparison", "metric", "diff", "lo", "hi", "dz", "p", "p_holm"]].round(4).set_index("comparison"),
        out / "tables" / "significance.tex",
        "Pre-registered primary comparisons (question-level cluster bootstrap, Holm--Bonferroni adjusted).",
        "tab:sig",
    )

    plot_accuracy_vs_echo(raw_df, conds, out)
    plot_cig_vs_echo(raw_df, conds, out)
    plot_risk_coverage_reliability(conf_q, per_q, cond_hard, out)
    plot_significance_forest(sig_df, out)

    # ---- E5: Multi-operator distribution shift (exact, template, partial, multigen, summary, heldout, adversarial) ----
    # Note: run LLM paraphrase operators on seed 0 (or bounded subset for speed) when enabled!
    modes_rule = [
        ("in-dist", "indist"),
        ("exact", "exact"),
        ("template", "template"),
        ("partial", "partial"),
        ("multigen-3hop", "multigen"),
        ("summary", "summary"),
        ("held-out", "heldout"),
        ("adversarial", "adversarial"),
    ]
    e5_rows, d_qual_rows = [], []
    eval_methods_e5 = [
        "Naive-Bayes", "Exact-dedup+NB", "TFIDF-dedup+NB", "MinHash-dedup+NB",
        "Embed-dedup+NB", "Skeleton-dedup+NB", "EntityNov-dedup+NB",
        "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF", "ECHO (oracle D)",
    ]
    for s in cfg.seeds:
        for mode_label, mode_arg in modes_rule:
            if mode_arg == "indist":
                pv_m, pt_m = keep[(c_hard, s)]
            else:
                pv_m = prepare(q_val, c_hard, s, mode_arg, wb_val, f"val {mode_label} s{s}")
                pt_m = prepare(q_test, c_hard, s, mode_arg, wb_test, f"test {mode_label} s{s}")
                keep[(mode_arg, s)] = (pv_m, pt_m)
            for name in eval_methods_e5:
                m, _, _ = eval_method(pv_m, pt_m, name, cfg.k, thr=_method_thr(name, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
                e5_rows.append(dict(setting=mode_label, seed=s, method=name, **m))
            # Dependence quality for learned model + all heuristic detectors
            dq_l = evaluate_dependence_pairs(pt_m, key="D", thr=frozen["thresholds"]["learned"])
            d_qual_rows.append(dict(seed=s, regime=mode_label, detector="Learned (ECHO)", **dq_l))
            for hkind, hkey in HEURISTIC_KEYS:
                dq_h = evaluate_dependence_pairs(pt_m, key=hkey, thr=frozen["thresholds"][hkind])
                d_qual_rows.append(dict(seed=s, regime=mode_label, detector=hkind, **dq_h))

    # Dedicated REAL LLM-paraphrase & round-trip evaluation (subset capped on 4GB VRAM for tractability)
    if cfg.use_llm_paraphrase or cfg.mock:
        n_llm_va = min(len(q_val), 36 if not cfg.mock else len(q_val))
        n_llm_te = min(len(q_test), 60 if not cfg.mock else len(q_test))
        for llm_label, llm_mode in [("llm_para", "llm_para"), ("llm_roundtrip", "llm_roundtrip")]:
            pv_llm = prepare(q_val[:n_llm_va], c_hard, cfg.seeds[0], llm_mode, wb_val, f"val {llm_label}")
            pt_llm = prepare(q_test[:n_llm_te], c_hard, cfg.seeds[0], llm_mode, wb_test, f"test {llm_label}")
            for name in eval_methods_e5:
                m, _, _ = eval_method(pv_llm, pt_llm, name, cfg.k, thr=_method_thr(name, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
                e5_rows.append(dict(setting=llm_label, seed=cfg.seeds[0], method=name, **m))
            dq_l = evaluate_dependence_pairs(pt_llm, key="D", thr=frozen["thresholds"]["learned"])
            d_qual_rows.append(dict(seed=cfg.seeds[0], regime=llm_label, detector="Learned (ECHO)", **dq_l))
            for hkind, hkey in HEURISTIC_KEYS:
                dq_h = evaluate_dependence_pairs(pt_llm, key=hkey, thr=frozen["thresholds"][hkind])
                d_qual_rows.append(dict(seed=cfg.seeds[0], regime=llm_label, detector=hkind, **dq_h))
        if not cfg.mock and hasattr(backend, "release_llms"):
            backend.release_llms()

    e5_df = pd.DataFrame(e5_rows)
    e5_df.to_csv(out / "results" / "e5_heldout.csv", index=False)
    e5_dq_df = pd.DataFrame(d_qual_rows)
    e5_dq_df.to_csv(out / "results" / "e5_dependence_quality_raw.csv", index=False)
    e5_dq_sum = e5_dq_df.groupby(["regime", "detector"])[["AUC", "AP", "F1", "FMR", "FSR", "AUC_same_claim", "FPR_same_claim", "ECE_det", "Brier_det"]].mean()
    e5_dq_sum.to_csv(out / "results" / "e5_dependence_quality.csv")
    e5_tab = e5_df[e5_df["method"].isin(["Naive-Bayes", "MinHash-dedup+NB", "Skeleton-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO-cap", "ECHO-GLS", "ECHO-MPF"])].groupby(["setting", "method"])[["acc", "AURC", "CIG_on_wrong"]].mean().round(3)
    to_latex(e5_tab, out / "tables" / "heldout.tex", "Generalization across derivation operators at heavy echo contamination.", "tab:heldout")

    # ROC/PR curves on held-out in-dist (seed 0)
    pt_s0 = keep[(c_hard, cfg.seeds[0])][1]
    yy_s0, sc_learned, _ = collect_pair_arrays(pt_s0, key="D")
    roc_map = {"Learned (ECHO)": sc_learned}
    for label_h, hkey in [("TF-IDF", "D_tfidf"), ("MinHash-3", "D_minhash"), ("Embed-cos", "D_embed"), ("Skeleton", "D_skeleton"), ("Entity-Novelty", "D_entity_novelty")]:
        roc_map[label_h] = collect_pair_arrays(pt_s0, key=hkey)[1]
    plot_roc_pr_curves(yy_s0, roc_map, f"EchoBench ({cond_hard}, seed 0)", "fig_echobench_roc_pr", out)

    # ---- E6: Systematic ablations, sensitivity heatmap, benign/mixed echo, noise, BM25 vs dense ----
    ab_rows = []
    pv_all = sum([keep[(c_hard, s)][0] for s in cfg.seeds], [])
    pt_all = sum([keep[(c_hard, s)][1] for s in cfg.seeds], [])

    for kind in ["logreg", "gbdt", "calibrated_gbdt", "mlp"]:
        for gname, cols in FEAT_GROUPS.items():
            if kind == "calibrated_gbdt" and gname not in ("all", "content_transfer", "no_claim", "no_domain"):
                continue
            if kind == "mlp" and gname not in ("all", "content_transfer", "no_claim"):
                continue
            if kind == "logreg" and gname not in ("all", "content_transfer", "embedding", "lexical", "structural", "entity_detail", "meta"):
                continue
            dm = DepModel(cols, kind=kind).fit(tr_all, val_pools=val_cal_pools if kind == "calibrated_gbdt" else None)
            attach_D(pv_all, dm, "Dab")
            attach_D(pt_all, dm, "Dab")
            dq = evaluate_dependence_pairs(pt_all, key="Dab")
            m, _, _ = eval_method(pv_all, pt_all, "ECHO-cap", cfg.k, Dkey="Dab", thr=frozen["thresholds"]["learned"])
            ab_rows.append(
                dict(group="dependence", setting=f"{kind}/{gname}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"],
                     pairAUC=dq["AUC"], sameClaimAUC=dq["AUC_same_claim"], ECE_det=dq["ECE_det"])
            )

    for nm, rm in [("learned (domain+conf)", rel_model), ("conf only", rel_nodom)]:
        for pools in (pv_all, pt_all):
            attach_r(pools, rm, "r2")
        for meth in ["Naive-Bayes", "ECHO", "ECHO-cap", "ECHO-MPF"]:
            m, _, _ = eval_method(pv_all, pt_all, meth, cfg.k, r_override=lambda p: p["r2"], mpf_samples=cfg.mpf_samples)
            ab_rows.append(dict(group="reliability", setting=f"{nm} / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))
    for meth in ["Naive-Bayes", "ECHO", "ECHO-cap", "ECHO-MPF"]:
        m, _, _ = eval_method(pv_all, pt_all, meth, cfg.k, r_override=lambda p: np.full(len(p["texts"]), 0.7), mpf_samples=cfg.mpf_samples)
        ab_rows.append(dict(group="reliability", setting=f"constant r=0.7 / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    # Over-retrieval scaling
    for k_val in sorted({4, 6, cfg.k, min(12, cfg.pool_m)}):
        for meth in ["Naive-Bayes", "MinHash-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO", "ECHO-GLS", "ECHO-MPF"]:
            m, _, _ = eval_method(pv_all, pt_all, meth, k_val, thr=_method_thr(meth, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
            ab_rows.append(dict(group="k (passages)", setting=f"k={k_val} / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    # Dependence-estimation noise sensitivity (oracle Y perturbed with symmetric Gaussian noise sigma)
    rng_ns = np.random.default_rng(77)
    for sigma in (0.0, 0.1, 0.2, 0.35, 0.5):
        for pools in (pv_all, pt_all):
            for p in pools:
                M = len(p["texts"])
                noise = rng_ns.normal(0.0, sigma, size=(M, M))
                noise = 0.5 * (noise + noise.T)
                Dn = np.clip(p["Y"] + noise, 0.0, 1.0)
                np.fill_diagonal(Dn, 0.0)
                p["Dnoise"] = Dn
        for meth in ["Hard-dedup+NB", "Rahadi-MC+NB", "ECHO-cap", "ECHO-GLS", "ECHO-MPF"]:
            m, _, _ = eval_method(pv_all, pt_all, meth, cfg.k, Dkey="Dnoise", thr=0.5, reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
            ab_rows.append(dict(group="noise sensitivity", setting=f"sigma={sigma} / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    # Benign-echo & mixed-echo stress tests (preserves independent & viral correct consensus!)
    if c_hard is not None and c_hard > 0:
        for tgt in ("correct", "mixed"):
            pv_t = prepare(q_val, c_hard, cfg.seeds[0], "indist", wb_val, f"val {tgt}-echo", echo_target=tgt)
            pt_t = prepare(q_test, c_hard, cfg.seeds[0], "indist", wb_test, f"test {tgt}-echo", echo_target=tgt)
            for meth in ["Naive-Bayes", "MinHash-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF"]:
                m, _, _ = eval_method(pv_t, pt_t, meth, cfg.k, thr=_method_thr(meth, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
                ab_rows.append(dict(group=f"{tgt} echo", setting=f"{_cname(c_hard)} / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    # Sparse (BM25) vs Dense vs Hybrid retrieval comparison
    for rtype in ("dense", "bm25", "hybrid"):
        pv_r = prepare(q_val, c_hard, cfg.seeds[0], "indist", wb_val, f"val ret={rtype}", retriever=rtype)
        pt_r = prepare(q_test, c_hard, cfg.seeds[0], "indist", wb_test, f"test ret={rtype}", retriever=rtype)
        ocov = float(np.mean([retrieval_metrics(p["origin"], p["has_ans"], cfg.k, p.get("n_total_ans_origins"))["origin_cov_k"] for p in pt_r]))
        for meth in ["Naive-Bayes", "Hard-dedup+NB", "ECHO-GLS", "ECHO-MPF"]:
            m, _, _ = eval_method(pv_r, pt_r, meth, cfg.k, thr=_method_thr(meth, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
            ab_rows.append(dict(group="retriever", setting=f"{rtype} (ocov={ocov:.2f}) / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    abl_df = pd.DataFrame(ab_rows)
    abl_df.to_csv(out / "results" / "e6_ablations.csv", index=False)
    plot_ablations_bar(abl_df, out)
    to_latex(
        abl_df[abl_df["group"].isin(["dependence", "reliability", "correct echo", "mixed echo", "retriever"])].round(3).set_index(["group", "setting"]),
        out / "tables" / "ablations.tex",
        f"Systematic ablations at {cond_hard}.",
        "tab:ablations",
    )

    # Sensitivity heatmap (strictly on validation pools!)
    sens_rows = []
    for reg in (0.05, 0.15, 0.30, 0.60):
        for thr in (0.30, 0.50, 0.70, 0.85):
            m, _, _ = eval_method(val_cal_pools, val_cal_pools, "ECHO-GLS", cfg.k, thr=thr, reg=reg)
            sens_rows.append(dict(gls_reg=reg, cluster_thr=thr, acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out / "results" / "e6_sensitivity_val.csv", index=False)
    plot_sensitivity_heatmap(sens_df, out)

    # ---- E7: Independence-seeking passage selection (incl. BasisDPP-RAG approx.) ----
    e7_rows = []
    for B in sorted({4, 6, cfg.k}):
        if B > cfg.pool_m:
            continue
        for how in ["topB", "mmr_cos", "mmr_dep", "ir", "ir_dpp", "basis_dpp"]:
            accs = []
            for s in cfg.seeds:
                pv_s, pt_s = keep[(c_hard, s)]
                m, _ = eval_selection(pv_s, pt_s, B, how, method="echo_cap")
                accs.append(m)
            e7_rows.append(
                dict(
                    budget=B,
                    selector=how,
                    acc=float(np.mean([a["acc"] for a in accs])),
                    AURC=float(np.mean([a["AURC"] for a in accs])),
                    ECE=float(np.mean([a["ECE"] for a in accs])),
                )
            )
    e7_df = pd.DataFrame(e7_rows)
    e7_df.to_csv(out / "results" / "e7_ir.csv", index=False)
    to_latex(
        e7_df.round(3).set_index(["budget", "selector"]),
        out / "tables" / "ir.tex",
        f"Fixed-budget passage selection at {cond_hard} (BasisDPP-RAG is an approximate reproduction using learned D).",
        "tab:ir",
    )
    plot_ir_budget(e7_df, out)

    # ---- E9: k_eff tracking, CPU overhead, scaling, and memory ----
    k = cfg.k
    kt = np.array([len(set(p["origin"][:k][p["cid"][:k] >= 0])) for p in pt_all], dtype=float)
    kh = np.array(
        [
            fuse(p, np.arange(min(k, len(p["texts"]))), "echo_mpf", D=p["D"], mpf_samples=cfg.mpf_samples)["k_hat"]
            if (p["cid"][:k] >= 0).any() else np.nan
            for p in pt_all
        ],
        dtype=float,
    )
    kr = np.array([(p["cid"][:k] >= 0).sum() for p in pt_all], dtype=float)
    plot_keff_scatter(kt, kh, cond_hard, out)

    sample = pt_all[: min(60, len(pt_all))]
    scale_rows = []
    for m_sub in sorted({8, 12, min(16, cfg.pool_m), cfg.pool_m}):
        t0 = time.perf_counter()
        for p in sample:
            tx = p["texts"][:m_sub]
            E = store.embed(tx)
            F = pair_features(tx, E, p["domain"][:m_sub], p["cid"][:m_sub])
            D = dep_main.matrix(F)
            fuse(p, np.arange(min(k, m_sub)), "echo_mpf", D=D, r=p["r"][:m_sub], mpf_samples=cfg.mpf_samples)
        dt_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(sample))
        scale_rows.append(dict(pool_m=m_sub, ms_per_question=dt_ms, q_per_sec=1000.0 / max(1e-6, dt_ms)))
    scale_df = pd.DataFrame(scale_rows)
    scale_df.to_csv(out / "results" / "e9_scaling.csv", index=False)
    plot_scaling_overhead(scale_df, out)

    mem_info = peak_memory_mb()
    keff_corr = float(pd.Series(kh).corr(pd.Series(kt)))
    pd.DataFrame(
        [
            dict(
                pool_m=cfg.pool_m,
                k=k,
                ms_per_question=float(scale_df.iloc[-1]["ms_per_question"]),
                mae_raw_k=float(np.nanmean(np.abs(kr - kt))),
                mae_echo_mpf_keff=float(np.nanmean(np.abs(kh - kt))),
                corr_keff_true=keff_corr,
                **mem_info,
            )
        ]
    ).to_csv(out / "results" / "e9_overhead.csv", index=False)

    # ---- E10: Natural Provenance Benchmark (NatProv-Bench CC-News) + Non-Circular Clean Audit ----
    nat_audit_df, nat_eval_df = pd.DataFrame(), pd.DataFrame()
    if (None, cfg.seeds[0]) in keep:
        pv_clean, pt_clean = keep[(None, cfg.seeds[0])]
        nat_audit_df, nat_eval_df = audit_natural_echoes(pv_clean, pt_clean, cfg.k)
        nat_audit_df.to_csv(out / "results" / "e10_triviaqa_lex_audit.csv", index=False)
        nat_eval_df.to_csv(out / "results" / "e10_triviaqa_lex_eval.csv", index=False)

    natprov_df, natprov_sig_df = pd.DataFrame(), pd.DataFrame()
    natprov_stats: dict[str, Any] = {}
    if cfg.use_natural_bench and not cfg.mock:
        try:
            natprov = build_natprov_bench(store, out, n_stream=cfg.n_ccnews_stream, max_pairs=1600, mock=cfg.mock, seed=cfg.split_seed)
            natprov_stats = natprov.get("stats", {})
            export_human_annotation_kit(natprov, out, n_target=cfg.n_human_export, seed=cfg.split_seed)
            dep_dict = {
                "gbdt_content_transfer": dep_main,
                "gbdt_all": dep_all,
                "gbdt_v1_9feat": dep_v1,
                "logreg_content_transfer": dep_logreg_ct,
                "mlp_content_transfer": dep_mlp_ct,
            }
            natprov_df, natprov_sig_df = _eval_natprov(natprov, dep_dict, out, cfg.boot)
            if not natprov_df.empty:
                natprov_df.to_csv(out / "results" / "e10_natprov_transfer.csv", index=False)
                natprov_sig_df.to_csv(out / "results" / "e10_natprov_significance.csv", index=False)
                sub_t = natprov_df[natprov_df["stratum"] == "all_masked"][["detector", "AUC", "AP", "F1", "FMR", "FSR", "Brier_det"]].round(3).set_index("detector")
                to_latex(sub_t, out / "tables" / "natprov_transfer.tex", "Zero-shot synthetic-to-natural transfer on attribution-masked CC-News (NatProv-Bench).", "tab:natprov")
        except Exception as exc:
            (out / "logs" / "natprov_error.txt").write_text(str(exc), encoding="utf-8")

    # ---- E11: Zero-shot cross-dataset evaluation (HotpotQA & RAMDocs) ----
    e11_rows = []
    if not cfg.mock:
        for ds_name, loader, n_target in [
            ("hotpotqa", load_hotpotqa_questions, cfg.n_hotpot),
            ("ramdocs", load_ramdocs_questions, cfg.n_ramdocs),
        ]:
            if n_target <= 0:
                continue
            try:
                qs_ext = loader(n_target, out, mock=cfg.mock)
                if len(qs_ext) < 20:
                    continue
                wb_ext = [q["gold"] for q in qs_ext]
                half = max(10, len(qs_ext) // 3)
                q_ev_val, q_ev_test = qs_ext[:half], qs_ext[half:]
                for c_ext in (None, c_hard):
                    pv_e = prepare(q_ev_val, c_ext, 0, "indist", wb_ext[:half], f"{ds_name} val {_cname(c_ext)}")
                    pt_e = prepare(q_ev_test, c_ext, 0, "indist", wb_ext[half:], f"{ds_name} test {_cname(c_ext)}")
                    for meth in ["Majority", "Naive-Bayes", "MinHash-dedup+NB", "Embed-dedup+NB", "Skeleton-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO-cap", "ECHO-GLS", "ECHO-MPF"]:
                        m, _, _ = eval_method(pv_e, pt_e, meth, cfg.k, thr=_method_thr(meth, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
                        e11_rows.append(dict(dataset=ds_name, cond=_cname(c_ext), n_test=len(pt_e), method=meth, **m))
            except Exception as exc:
                (out / "logs" / f"cross_ds_{ds_name}_error.txt").write_text(str(exc), encoding="utf-8")
    e11_df = pd.DataFrame(e11_rows)
    if not e11_df.empty:
        e11_df.to_csv(out / "results" / "e11_cross_dataset.csv", index=False)
        to_latex(
            e11_df[e11_df["cond"] == cond_hard][["dataset", "method", "acc", "AURC", "ECE", "CIG_on_wrong"]].round(3).set_index(["dataset", "method"]),
            out / "tables" / "cross_dataset.tex",
            f"Zero-shot cross-dataset generalization at {cond_hard} (TriviaQA-trained estimator, zero retuning).",
            "tab:cross_ds",
        )

    # ---- E8: Multi-generator end-to-end RAG study (always last for 4GB VRAM safety!) ----
    gen_models_used: list[str] = []
    e8_all_rows = []
    if cfg.run_generator:
        pv_g, pt_g = keep[(c_hard, cfg.seeds[0])]
        T_echo = fit_T(collect(pv_g, "ECHO-MPF", cfg.k, mpf_samples=cfg.mpf_samples))
        sub = pt_g[: cfg.gen_eval_n]

        prompt_names = ["vanilla", "vanilla_warn", "exact_dedup", "minhash_dedup", "embed_dedup", "dedup", "echo", "echo_mpf"]
        prompts: dict[str, list[str]] = {n: [] for n in prompt_names}
        for p in sub:
            b = build_prompts(
                p, cfg.k, T_echo, tau=cfg.abstention_tau, thr=frozen["thresholds"]["learned"],
                minhash_thr=frozen["thresholds"]["minhash"], embed_thr=frozen["thresholds"]["embed"],
            )
            for n in prompt_names:
                prompts[n].append(b[n])

        models_to_run = (
            ["mock-llm"]
            if cfg.mock
            else (cfg.gen_models_eval if cfg.gen_models_eval else [getattr(backend, "gen_model_name", "Qwen/Qwen2.5-0.5B-Instruct")])
        )
        for gm in models_to_run:
            try:
                llm = MockLLM() if cfg.mock else backend.llm(model_name=gm)
                gen_models_used.append(gm)
                outs_map: dict[str, list[str]] = {}
                for n in prompt_names:
                    t_g0 = time.perf_counter()
                    if hasattr(llm, "total_prompt_tokens"):
                        p0, g0 = llm.total_prompt_tokens, llm.total_gen_tokens
                    else:
                        p0 = g0 = 0
                    outs = llm.chat(prompts[n], max_new_tokens=20, bs=2)
                    dt_g = time.perf_counter() - t_g0
                    ptok = (llm.total_prompt_tokens - p0) if hasattr(llm, "total_prompt_tokens") else 0
                    gtok = (llm.total_gen_tokens - g0) if hasattr(llm, "total_gen_tokens") else 0
                    outs_map[n] = outs
                    cor = np.array([contains_ans(o, p["aliases"]) for o, p in zip(outs, sub)], dtype=bool)
                    em = np.array([exact_match(o, p["aliases"]) for o, p in zip(outs, sub)], dtype=float)
                    f1 = np.array([token_f1(o, p["aliases"]) for o, p in zip(outs, sub)], dtype=float)
                    fol = np.array(
                        [bool(p["wrong"]) and norm(p["wrong"]) in norm(o) and not c for o, p, c in zip(outs, sub, cor)],
                        dtype=bool,
                    )
                    abst = np.array([norm(o).startswith("unsure") for o in outs], dtype=bool)
                    ans = ~abst
                    e8_all_rows.append(
                        dict(
                            generator=gm,
                            system=n,
                            N=len(sub),
                            correct=float(cor.mean()),
                            exact_match=float(em.mean()),
                            token_f1=float(f1.mean()),
                            echo_follow=float(fol.mean()),
                            abstain=float(abst.mean()),
                            acc_on_answered=float(cor[ans].mean()) if ans.any() else float("nan"),
                            prompt_tokens=int(ptok),
                            gen_tokens=int(gtok),
                            sec=float(dt_g),
                        )
                    )
                safe_gm = gm.replace("/", "_").replace("-", "_")
                pd.DataFrame(outs_map).assign(
                    question=[p["question"] for p in sub],
                    gold=[p["aliases"][-1] for p in sub],
                    wrong=[p["wrong"] for p in sub],
                ).to_csv(out / "results" / f"e8_outputs_{safe_gm}.csv", index=False)
                if not cfg.mock and hasattr(backend, "release_llms"):
                    backend.release_llms()
            except Exception as exc:
                (out / "logs" / f"gen_{gm.replace('/', '_')}_error.txt").write_text(str(exc), encoding="utf-8")

        if e8_all_rows:
            e8_df = pd.DataFrame(e8_all_rows)
            e8_df.to_csv(out / "results" / "e8_generation.csv", index=False)
            to_latex(
                e8_df[["generator", "system", "correct", "exact_match", "token_f1", "echo_follow", "abstain", "acc_on_answered"]].round(3).set_index(["generator", "system"]),
                out / "tables" / "generation.tex",
                f"End-to-end multi-generator RAG evaluation at {cond_hard} (N={len(sub)}).",
                "tab:gen",
            )

    store.save()
    total_sec = float(time.perf_counter() - t_start)
    manifest = write_manifest(
        cfg,
        out,
        split_sizes=dict(train=len(q_train), val=len(q_val), test=len(q_test)),
        conds=conds,
        gen_models_used=gen_models_used,
        extra=dict(
            total_runtime_sec=round(total_sec, 2),
            peak_memory=peak_memory_mb(),
            split_audit=split_audit,
            natprov_stats=natprov_stats,
            frozen_hyperparams=frozen,
        ),
    )
    return dict(
        out_dir=str(out.resolve()),
        manifest=manifest,
        raw=raw_df,
        significance=all_sig_df,
        e5=e5_df,
        ablations=abl_df,
        e7=e7_df,
        natprov=natprov_df,
        cross_dataset=e11_df,
    )
