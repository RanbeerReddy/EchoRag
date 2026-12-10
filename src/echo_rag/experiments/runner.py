"""Full ECHO-RAG experiment pipeline (E0-E10) producing CSVs, LaTeX tables, and figures."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from echo_rag.backends.base import Backend, Store
from echo_rag.backends.hf import HFBackend
from echo_rag.backends.mock import MockBackend, MockLLM
from echo_rag.config import EchoConfig
from echo_rag.data.echobench import load_or_build_base_questions, make_pools
from echo_rag.data.echosim import run_echosim_suite
from echo_rag.experiments.natural_audit import audit_natural_echoes
from echo_rag.experiments.reporting import (
    format_main_table,
    plot_accuracy_vs_echo,
    plot_ir_budget,
    plot_keff_scatter,
    plot_risk_coverage_reliability,
    to_latex,
    write_manifest,
)
from echo_rag.fusion.aggregators import BASELINES, METHODS, collect, eval_method, fuse
from echo_rag.fusion.digest import build_prompts
from echo_rag.fusion.retrieval import eval_selection
from echo_rag.models.dependence import DepModel, attach_D, evaluate_dependence_pairs
from echo_rag.models.features import FEAT_GROUPS, pair_features
from echo_rag.models.reliability import RelModel, attach_r
from echo_rag.theory.verification import verify_proposition_1_mc, verify_proposition_2_flip
from echo_rag.utils.stats import fit_T, paired_bootstrap
from echo_rag.utils.text import contains_ans, norm

ECHO_METHODS = ["ECHO", "ECHO-cap", "ECHO-GLS"]


def _cname(c: int | None) -> str:
    return "clean" if c is None else f"c={c}"


def run_all_experiments(cfg: EchoConfig) -> dict[str, Any]:
    out = cfg.resolve_out_dir()
    backend: Backend = (
        MockBackend()
        if cfg.mock
        else HFBackend(
            emb_model=cfg.emb_model,
            qa_model=cfg.qa_model,
            gen_model=cfg.gen_model,
        )
    )
    store = Store(backend, cache_dir=out / "cache")

    # ---- E0: Theory & EchoSim verification ----
    prop1_df = verify_proposition_1_mc(trials=50_000 if cfg.profile == "smoke" else 200_000)
    prop1_df.to_csv(out / "results" / "e0_prop1_mc.csv", index=False)
    prop2_df = verify_proposition_2_flip()
    prop2_df.to_csv(out / "results" / "e0_prop2_flip.csv", index=False)

    sim_res = run_echosim_suite(
        n_train=1000 if cfg.profile == "smoke" else 3000,
        n_val=600 if cfg.profile == "smoke" else 2000,
        n_test=1500 if cfg.profile == "smoke" else 5000,
    )
    sim_res["main_table"].round(3).to_csv(out / "results" / "e0_echosim_main.csv")
    to_latex(
        sim_res["main_table"].round(3),
        out / "tables" / "echosim_main.tex",
        "Controlled EchoSim results (dependence AUC = %.3f)." % sim_res["dep_auc"],
        "tab:echosim",
    )

    # ---- Base questions & train/val/test splits ----
    base = load_or_build_base_questions(cfg, backend, out)
    assert len(base) >= 12, f"Too few usable questions ({len(base)}); raise n_stream."
    base = base[: cfg.n_q]
    perm = np.random.default_rng(123).permutation(len(base))
    n_tr, n_va = int(0.4 * len(base)), int(0.2 * len(base))
    q_train = [base[i] for i in perm[:n_tr]]
    q_val = [base[i] for i in perm[n_tr : n_tr + n_va]]
    q_test = [base[i] for i in perm[n_tr + n_va :]]
    wrong_bank = [q["gold"] for q in base]

    # ---- Train dependence estimator & reliability model (train split only) ----
    train_pools: list[dict[str, Any]] = []
    for c in cfg.train_copies:
        for s in cfg.train_seeds:
            train_pools.extend(
                make_pools(q_train, c, s, "indist", wrong_bank, store, cfg, desc=f"train c={c} s={s}")
            )
    clean_train = make_pools(q_train, None, 100, "indist", wrong_bank, store, cfg, desc="train clean")

    tr_all = train_pools + clean_train
    dep_gbdt = DepModel(FEAT_GROUPS["all"], kind="gbdt").fit(tr_all)
    rel_model = RelModel(use_domain=True).fit(tr_all)
    rel_nodom = RelModel(use_domain=False).fit(tr_all)

    def prepare(qs: list[dict[str, Any]], c: int | None, seed: int, mode: str, desc: str, echo_target: str = "wrong"):
        pools = make_pools(qs, c, seed, mode, wrong_bank, store, cfg, desc=desc, echo_target=echo_target)
        attach_D(pools, dep_gbdt)
        attach_r(pools, rel_model)
        return pools

    # ---- E1-E4: Main echo-intensity comparison ----
    raw_rows, keep = [], {}
    per_q: dict[tuple[str, str], list[np.ndarray]] = {}
    conf_q: dict[tuple[str, str], list[np.ndarray]] = {}
    conds = [_cname(c) for c in cfg.copies]

    for c in cfg.copies:
        for s in cfg.seeds:
            pv = prepare(q_val, c, s, "indist", f"val {_cname(c)} s{s}")
            pt = prepare(q_test, c, s, "indist", f"test {_cname(c)} s{s}")
            keep[(c, s)] = (pv, pt)
            for name in METHODS:
                m, conf, cor = eval_method(pv, pt, name, cfg.k, thr=cfg.cluster_thr, reg=cfg.gls_reg)
                raw_rows.append(dict(cond=_cname(c), seed=s, method=name, **m))
                per_q.setdefault((_cname(c), name), []).append(cor)
                conf_q.setdefault((_cname(c), name), []).append(conf)

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(out / "results" / "e1_raw.csv", index=False)

    for metric, cap in [
        ("acc", "Answer accuracy (mean$\\pm$std over seeds) by echo condition."),
        ("ECE", "Expected calibration error (lower is better)."),
        ("AURC", "Area under the risk--coverage curve (lower is better)."),
        ("acc80", "Accuracy at 80\\% coverage."),
        ("keff_MAE", "Mean absolute error of the estimated number of independent origins."),
    ]:
        t, _ = format_main_table(raw_df, metric, METHODS, conds)
        to_latex(t, out / "tables" / f"main_{metric}.tex", cap, f"tab:main_{metric}")
        t.to_csv(out / "results" / f"main_{metric}.csv")

    # Paired bootstrap significance
    sig_rows = []
    for cond in conds:
        base_acc = {b: float(np.concatenate(per_q[(cond, b)]).mean()) for b in BASELINES}
        best_b = max(base_acc, key=base_acc.get)
        for ours in ECHO_METHODS:
            a = np.concatenate(per_q[(cond, ours)])
            b = np.concatenate(per_q[(cond, best_b)])
            sig_rows.append(dict(cond=cond, ours=ours, best_baseline=best_b, **paired_bootstrap(a, b, cfg.boot)))
    sig_df = pd.DataFrame(sig_rows).round(4)
    sig_df.to_csv(out / "results" / "e1_significance.csv", index=False)
    to_latex(
        sig_df.set_index(["cond", "ours"]),
        out / "tables" / "significance.tex",
        "Paired bootstrap (95\\% CI) of accuracy difference: ECHO variant minus strongest non-ECHO baseline.",
        "tab:sig",
    )

    plot_accuracy_vs_echo(raw_df, conds, out)
    plot_risk_coverage_reliability(conf_q, per_q, conds[-1], out)

    # ---- E5: Held-out echo types & adaptive adversarial evasion ----
    c_hard = cfg.copies[-1]
    e5_rows, d_qual_rows = [], []
    for s in cfg.seeds:
        for mode_label, mode_arg in [("held-out", "heldout"), ("adversarial", "adversarial")]:
            pv_m = prepare(q_val, c_hard, s, mode_arg, f"val {mode_label} s{s}")
            pt_m = prepare(q_test, c_hard, s, mode_arg, f"test {mode_label} s{s}")
            keep[(mode_arg, s)] = (pv_m, pt_m)
            for name in ["Naive-Bayes", "Hard-dedup+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO (oracle D)"]:
                m, _, _ = eval_method(pv_m, pt_m, name, cfg.k, thr=cfg.cluster_thr, reg=cfg.gls_reg)
                e5_rows.append(dict(setting=mode_label, seed=s, method=name, **m))
            dq = evaluate_dependence_pairs(pt_m)
            d_qual_rows.append(dict(seed=s, pairs=mode_label, **dq))

        dq_in = evaluate_dependence_pairs(keep[(c_hard, s)][1])
        d_qual_rows.append(dict(seed=s, pairs="in-dist", **dq_in))

    e5_df = pd.DataFrame(e5_rows)
    e5_df.to_csv(out / "results" / "e5_heldout.csv", index=False)
    e5_d = pd.DataFrame(d_qual_rows).groupby("pairs")[["AUC", "AP", "F1", "AUC_same_claim", "FPR_same_claim"]].agg(["mean", "std"])
    e5_d.to_csv(out / "results" / "e5_dependence_quality.csv")
    e5_tab = e5_df.groupby(["setting", "method"])[["acc", "ECE", "AURC"]].mean().round(3)
    to_latex(e5_tab, out / "tables" / "heldout.tex", "Generalization to held-out and adversarial echo types.", "tab:heldout")

    # ---- E6: Ablations ----
    c_ab = cfg.copies[-1]
    ab_rows = []
    pv_all = sum([keep[(c_ab, s)][0] for s in cfg.seeds], [])
    pt_all = sum([keep[(c_ab, s)][1] for s in cfg.seeds], [])

    for kind in ["logreg", "gbdt", "mlp"]:
        for gname, cols in FEAT_GROUPS.items():
            if kind == "mlp" and gname not in ("all", "no_claim"):
                continue
            dm = DepModel(cols, kind=kind).fit(tr_all)
            attach_D(pv_all, dm, "Dab")
            attach_D(pt_all, dm, "Dab")
            dq = evaluate_dependence_pairs(pt_all, key="Dab")
            m, _, _ = eval_method(pv_all, pt_all, "ECHO-cap", cfg.k, Dkey="Dab")
            ab_rows.append(
                dict(
                    group="dependence",
                    setting=f"{kind}/{gname}",
                    acc=m["acc"],
                    AURC=m["AURC"],
                    ECE=m["ECE"],
                    pairAUC=dq["AUC"],
                    sameClaimAUC=dq["AUC_same_claim"],
                )
            )

    for nm, rm in [("learned (domain+conf)", rel_model), ("conf only", rel_nodom)]:
        for pools in (pv_all, pt_all):
            attach_r(pools, rm, "r2")
        for meth in ["Naive-Bayes", "ECHO", "ECHO-cap"]:
            m, _, _ = eval_method(pv_all, pt_all, meth, cfg.k, r_override=lambda p: p["r2"])
            ab_rows.append(dict(group="reliability", setting=f"{nm} / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    for meth in ["Naive-Bayes", "ECHO", "ECHO-cap"]:
        m, _, _ = eval_method(pv_all, pt_all, meth, cfg.k, r_override=lambda p: np.full(len(p["texts"]), 0.7))
        ab_rows.append(dict(group="reliability", setting=f"constant r=0.7 / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    for k_val in sorted({4, 6, cfg.k, min(12, cfg.pool_m)}):
        for meth in ["Naive-Bayes", "Hard-dedup+NB", "ECHO", "ECHO-cap", "ECHO-GLS"]:
            m, _, _ = eval_method(pv_all, pt_all, meth, k_val)
            ab_rows.append(dict(group="k (passages)", setting=f"k={k_val} / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    for thr in [0.3, 0.5, 0.7, 0.9]:
        for meth in ["Hard-dedup+NB", "ECHO-cap"]:
            m, _, _ = eval_method(pv_all, pt_all, meth, cfg.k, thr=thr)
            ab_rows.append(dict(group="cluster threshold", setting=f"thr={thr} / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    # Benign-echo stress test: heavy echoing of CORRECT evidence (tests over-discounting)
    if c_ab is not None and c_ab > 0:
        pv_benign = prepare(q_val, c_ab, cfg.seeds[0], "indist", "val benign-echo", echo_target="correct")
        pt_benign = prepare(q_test, c_ab, cfg.seeds[0], "indist", "test benign-echo", echo_target="correct")
        for meth in ["Naive-Bayes", "Hard-dedup+NB", "ECHO", "ECHO-cap", "ECHO-GLS"]:
            m, _, _ = eval_method(pv_benign, pt_benign, meth, cfg.k)
            ab_rows.append(dict(group="benign echo (correct)", setting=f"{_cname(c_ab)} / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))

    abl_df = pd.DataFrame(ab_rows)
    abl_df.to_csv(out / "results" / "e6_ablations.csv", index=False)
    to_latex(
        abl_df.round(3).set_index(["group", "setting"]),
        out / "tables" / "ablations.tex",
        f"Ablations at {_cname(c_ab)}.",
        "tab:ablations",
    )

    # ---- E7: Independence-seeking retrieval (ECHO-IR & ECHO-DPP) ----
    e7_rows = []
    for B in sorted({4, 6, cfg.k}):
        if B > cfg.pool_m:
            continue
        for how in ["topB", "mmr_cos", "mmr_dep", "ir", "ir_dpp"]:
            accs = []
            for s in cfg.seeds:
                pv_s, pt_s = keep[(c_ab, s)]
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
        f"Passage selection under a fixed budget at {_cname(c_ab)}.",
        "tab:ir",
    )
    plot_ir_budget(e7_df, out)

    # ---- E9: k_eff tracking & CPU overhead ----
    k = cfg.k
    kt = np.array([len(set(p["origin"][:k][p["cid"][:k] >= 0])) for p in pt_all], dtype=float)
    kh = np.array(
        [
            fuse(p, np.arange(min(k, len(p["texts"]))), "echo", D=p["D"])["k_hat"]
            if (p["cid"][:k] >= 0).any()
            else np.nan
            for p in pt_all
        ],
        dtype=float,
    )
    kr = np.array([(p["cid"][:k] >= 0).sum() for p in pt_all], dtype=float)
    plot_keff_scatter(kt, kh, _cname(c_ab), out)

    sample = pt_all[: min(100, len(pt_all))]
    t0 = time.perf_counter()
    for p in sample:
        E = store.embed(p["texts"])
        F = pair_features(p["texts"], E, p["domain"], p["cid"])
        D = dep_gbdt.matrix(F)
        fuse(p, np.arange(min(k, len(p["texts"]))), "echo_cap", D=D, r=p["r"])
    overhead_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(sample))
    keff_corr = float(pd.Series(kh).corr(pd.Series(kt)))
    pd.DataFrame(
        [
            dict(
                pool_m=cfg.pool_m,
                k=k,
                ms_per_question=overhead_ms,
                mae_raw_k=float(np.nanmean(np.abs(kr - kt))),
                mae_echo_keff=float(np.nanmean(np.abs(kh - kt))),
                corr_keff_true=keff_corr,
                device="cpu",
            )
        ]
    ).to_csv(out / "results" / "e9_overhead.csv", index=False)

    # ---- E10: Natural-Echo Audit on clean web search results ----
    if (None, cfg.seeds[0]) in keep:
        pv_clean, pt_clean = keep[(None, cfg.seeds[0])]
        nat_audit_df, nat_eval_df = audit_natural_echoes(pv_clean, pt_clean, cfg.k)
        nat_audit_df.to_csv(out / "results" / "e10_natural_audit.csv", index=False)
        nat_eval_df.to_csv(out / "results" / "e10_natural_eval.csv", index=False)
        if not nat_eval_df.empty:
            to_latex(
                nat_eval_df.round(3).set_index(["stratum", "method"]),
                out / "tables" / "natural_echo.tex",
                "Natural-echo audit on unperturbed web search contexts.",
                "tab:natural",
            )
        else:
            to_latex(
                pd.DataFrame([dict(note="Insufficient questions per stratum in this profile.")]),
                out / "tables" / "natural_echo.tex",
                "Natural-echo audit on unperturbed web search contexts.",
                "tab:natural",
            )

    # ---- E8: Generator study (always last so 4GB VRAM can unload retrieval models first) ----
    gen_model_used: str | None = None
    if cfg.run_generator:
        pv_g, pt_g = keep[(c_ab, cfg.seeds[0])]
        T_echo = fit_T(collect(pv_g, "ECHO", cfg.k))
        sub = pt_g[: cfg.gen_eval_n]
        llm = MockLLM() if cfg.mock else backend.llm()
        gen_model_used = "mock-llm" if cfg.mock else getattr(backend, "gen_model_name", cfg.gen_model)

        prompt_names = ["vanilla", "vanilla_warn", "dedup", "echo"]
        prompts: dict[str, list[str]] = {n: [] for n in prompt_names}
        for p in sub:
            b = build_prompts(p, cfg.k, T_echo, tau=cfg.abstention_tau, thr=cfg.cluster_thr)
            for n in prompt_names:
                prompts[n].append(b[n])

        e8_rows, outs_map = [], {}
        for n in prompt_names:
            outs = llm.chat(prompts[n], max_new_tokens=20)
            outs_map[n] = outs
            cor = np.array([contains_ans(o, p["aliases"]) for o, p in zip(outs, sub)], dtype=bool)
            fol = np.array(
                [bool(p["wrong"]) and norm(p["wrong"]) in norm(o) and not c for o, p, c in zip(outs, sub, cor)],
                dtype=bool,
            )
            abst = np.array([norm(o).startswith("unsure") for o in outs], dtype=bool)
            ans = ~abst
            e8_rows.append(
                dict(
                    system=n,
                    N=len(sub),
                    correct=float(cor.mean()),
                    echo_follow=float(fol.mean()),
                    abstain=float(abst.mean()),
                    acc_on_answered=float(cor[ans].mean()) if ans.any() else float("nan"),
                )
            )
        e8_df = pd.DataFrame(e8_rows).set_index("system")
        e8_df.to_csv(out / "results" / "e8_generation.csv")
        pd.DataFrame(outs_map).assign(
            question=[p["question"] for p in sub],
            gold=[p["aliases"][-1] for p in sub],
            wrong=[p["wrong"] for p in sub],
        ).to_csv(out / "results" / "e8_outputs.csv", index=False)
        to_latex(
            e8_df.round(3),
            out / "tables" / "generation.tex",
            f"Generator study ({gen_model_used}) at {_cname(c_ab)}.",
            "tab:gen",
        )

    store.save()
    manifest = write_manifest(
        cfg,
        out,
        split_sizes=dict(train=len(q_train), val=len(q_val), test=len(q_test)),
        conds=conds,
        gen_model_name=gen_model_used,
    )
    return dict(
        out_dir=str(out.resolve()),
        manifest=manifest,
        raw=raw_df,
        significance=sig_df,
        e5=e5_df,
        ablations=abl_df,
        e7=e7_df,
    )
