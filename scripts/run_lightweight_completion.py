"""Lightweight completion runner (<=30 min hard cap) reusing laptop_v2 caches & frozen models.

Strictly preserves echo_rag_out/laptop_v2/ (E0 & E1 3-seed benchmark are NEVER rerun or modified).
Writes ALL reduced single-seed experiments to echo_rag_out/lightweight_v2/.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echo_rag.backends.base import Store
from echo_rag.backends.hf import HFBackend, peak_memory_mb
from echo_rag.config import EchoConfig
from echo_rag.data.datasets import load_hotpotqa_questions, load_ramdocs_questions
from echo_rag.data.echobench import make_pools
from echo_rag.data.natural_provenance import build_natprov_bench, export_human_annotation_kit
from echo_rag.experiments.natural_audit import audit_natural_echoes
from echo_rag.experiments.reporting import (
    plot_ablations_bar,
    plot_ir_budget,
    plot_keff_scatter,
    plot_natprov_transfer,
    plot_roc_pr_curves,
    plot_scaling_overhead,
    to_latex,
)
from echo_rag.experiments.runner import (
    HEURISTIC_KEYS,
    _attach_all_heuristics,
    _cname,
    _eval_natprov,
    _method_thr,
)
from echo_rag.fusion.aggregators import collect, eval_method, fuse
from echo_rag.fusion.digest import build_prompts
from echo_rag.fusion.retrieval import eval_selection
from echo_rag.models.dependence import (
    DepModel,
    attach_D,
    collect_pair_arrays,
    evaluate_dependence_pairs,
)
from echo_rag.models.features import FEAT_GROUPS, pair_features
from echo_rag.models.reliability import attach_r
from echo_rag.utils.stats import cluster_paired_bootstrap, fit_T, holm_bonferroni
from echo_rag.utils.text import contains_ans, exact_match, norm, token_f1


def main() -> int:
    t0 = time.perf_counter()
    cfg_raw = yaml.safe_load(Path("configs/lightweight_v2.yaml").read_text(encoding="utf-8"))
    budget_sec = float(cfg_raw.get("max_budget_minutes", 25)) * 60.0
    src_dir = Path(cfg_raw["source_full_dir"])
    out = Path(cfg_raw["out_dir"])
    for sub in ("results", "tables", "figures", "logs", "human_annotation", "cache"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    status: dict[str, str] = {}
    timings: dict[str, float] = {}

    def remaining() -> float:
        return budget_sec - (time.perf_counter() - t0)

    def log(msg: str) -> None:
        elapsed = (time.perf_counter() - t0) / 60.0
        print(f"[{elapsed:5.2f}m | rem={remaining()/60.0:4.1f}m] {msg}", flush=True)

    # Load frozen EchoConfig pointing at laptop_v2 cache so we reuse ALL 105MB embeddings, extractions, & paraphrases!
    cfg = EchoConfig(
        profile="lightweight_v2",
        mock=False,
        out_dir=str(out),
        stream_offset=int(cfg_raw["stream_offset"]),
        n_q=int(cfg_raw["n_q"]),
        seeds=[0],
        copies=[None, 8],
        k=int(cfg_raw["k"]),
        pool_m=int(cfg_raw["pool_m"]),
        max_windows=int(cfg_raw["max_windows"]),
        bg_copy_rate=float(cfg_raw["bg_copy_rate"]),
        llm_copies=int(cfg_raw["llm_copies"]),
        gen_eval_n=int(cfg_raw["gen_eval_n"]),
        boot=int(cfg_raw["boot"]),
        emb_model=str(cfg_raw["emb_model"]),
        qa_model=str(cfg_raw["qa_model"]),
        gen_model=str(cfg_raw["gen_model"]),
        para_model=str(cfg_raw["para_model"]),
        mpf_samples=int(cfg_raw["mpf_samples"]),
        split_seed=int(cfg_raw["split_seed"]),
    )

    log("Loading frozen models, config, and base split from laptop_v2...")
    with (src_dir / "checkpoints" / "models.pkl").open("rb") as f:
        saved_models = pickle.load(f)
    frozen = json.loads((src_dir / "checkpoints" / "config_frozen.json").read_text(encoding="utf-8"))
    dep_main: DepModel = saved_models["dep_main"]
    dep_all: DepModel = saved_models["dep_all"]
    dep_v1: DepModel = saved_models["dep_v1"]
    rel_model = saved_models["rel_model"]
    rel_nodom = saved_models["rel_nodom"]

    with (src_dir / "cache" / "base_laptop_v2_off3000_hf.pkl").open("rb") as f:
        base = pickle.load(f)[: cfg.n_q]
    perm = np.random.default_rng(cfg.split_seed).permutation(len(base))
    n_tr, n_va = int(0.4 * len(base)), int(0.2 * len(base))
    q_train = [base[i] for i in perm[:n_tr]]
    q_val = [base[i] for i in perm[n_tr : n_tr + n_va]]
    q_test = [base[i] for i in perm[n_tr + n_va :]]
    wb_train = [q["gold"] for q in q_train]
    wb_val = [q["gold"] for q in q_val]
    wb_test = [q["gold"] for q in q_test]

    backend = HFBackend(
        emb_model=cfg.emb_model,
        qa_model=cfg.qa_model,
        gen_model=cfg.gen_model,
        para_model=cfg.para_model,
        load_in_4bit=False,
    )
    # Reuse laptop_v2 persistent cache directly (saves >105MB re-embedding and keeps LLM paraphrases!)
    store = Store(backend, cache_dir=src_dir / "cache")

    def prepare(qs, c, seed, mode, wb, desc, echo_target="wrong", retriever=None):
        pools = make_pools(qs, c, seed, mode, wb, store, cfg, desc=desc, echo_target=echo_target, retriever=retriever)
        attach_D(pools, dep_main)
        attach_r(pools, rel_model)
        _attach_all_heuristics(pools)
        return pools

    # ---- Stage 1: Recover E5 seed-0 transformation regimes (mostly cached!) ----
    # Note: 'summary' uses llm_copies=1 -> cache already has s0 summary paraphrases!
    ts = time.perf_counter()
    c_hard = 8
    eval_methods_e5 = [
        "Naive-Bayes", "Exact-dedup+NB", "TFIDF-dedup+NB", "MinHash-dedup+NB",
        "Embed-dedup+NB", "Skeleton-dedup+NB", "EntityNov-dedup+NB",
        "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF", "ECHO (oracle D)",
    ]
    e5_rows, d_qual_rows = [], []
    keep_c8 = None
    keep_clean = None
    try:
        log("Stage 1: Recovering E5 seed-0 regimes from cache (indist, exact, template, partial, multigen, summary, heldout, adversarial)...")
        pv_clean = prepare(q_val, None, 0, "indist", wb_val, "val clean s0")
        pt_clean = prepare(q_test, None, 0, "indist", wb_test, "test clean s0")
        keep_clean = (pv_clean, pt_clean)

        modes_rule = [
            ("in-dist", "indist"),
            ("exact", "exact"),
            ("template", "template"),
            ("partial", "partial"),
            ("multigen-3hop", "multigen"),
            ("held-out", "heldout"),
            ("adversarial", "adversarial"),
            ("summary", "summary"),
        ]
        for mode_label, mode_arg in modes_rule:
            if remaining() < 90:
                log(f"Budget low; skipping remaining E5 mode {mode_label}")
                break
            if mode_arg == "summary":
                # Use rule-only fallback if uncached to avoid slow 0.5B generation on 360 questions!
                old_llm = cfg.llm_copies
                cfg.llm_copies = 0
                pv_m = prepare(q_val, c_hard, 0, mode_arg, wb_val, f"val {mode_label} s0")
                pt_m = prepare(q_test, c_hard, 0, mode_arg, wb_test, f"test {mode_label} s0")
                cfg.llm_copies = old_llm
            else:
                # For heldout/adversarial: pass llm_copies=0 for rule-based full-240 recovery, then run dedicated LLM subset below!
                old_llm = cfg.llm_copies
                cfg.llm_copies = 0
                pv_m = prepare(q_val, c_hard, 0, mode_arg, wb_val, f"val {mode_label} s0")
                pt_m = prepare(q_test, c_hard, 0, mode_arg, wb_test, f"test {mode_label} s0")
                cfg.llm_copies = old_llm
            if mode_arg == "indist":
                keep_c8 = (pv_m, pt_m)
            for name in eval_methods_e5:
                m, _, _ = eval_method(pv_m, pt_m, name, cfg.k, thr=_method_thr(name, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
                e5_rows.append(dict(setting=mode_label, seed=0, n_test=len(pt_m), method=name, **m))
            dq_l = evaluate_dependence_pairs(pt_m, key="D", thr=frozen["thresholds"]["learned"])
            d_qual_rows.append(dict(seed=0, regime=mode_label, detector="Learned (ECHO)", **dq_l))
            for hkind, hkey in HEURISTIC_KEYS:
                dq_h = evaluate_dependence_pairs(pt_m, key=hkey, thr=frozen["thresholds"][hkind])
                d_qual_rows.append(dict(seed=0, regime=mode_label, detector=hkind, **dq_h))

        # Dedicated REAL LLM-paraphrase evaluation (llm_copies=1, n=30 test / 15 val, Qwen2.5-0.5B-Instruct)
        if remaining() > 240:
            n_lv, n_lt = 15, int(cfg_raw.get("llm_para_eval_n", 30))
            log(f"Stage 1b: Running REAL LLM paraphrase (llm_copies=1, val={n_lv}, test={n_lt}, Qwen2.5-0.5B-Instruct)...")
            pv_lp = prepare(q_val[:n_lv], c_hard, 0, "llm_para", wb_val, "val llm_para s0")
            pt_lp = prepare(q_test[:n_lt], c_hard, 0, "llm_para", wb_test, "test llm_para s0")
            for name in eval_methods_e5:
                m, _, _ = eval_method(pv_lp, pt_lp, name, cfg.k, thr=_method_thr(name, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
                e5_rows.append(dict(setting="llm_para_n30", seed=0, n_test=len(pt_lp), method=name, **m))
            dq_l = evaluate_dependence_pairs(pt_lp, key="D", thr=frozen["thresholds"]["learned"])
            d_qual_rows.append(dict(seed=0, regime="llm_para_n30", detector="Learned (ECHO)", **dq_l))
            for hkind, hkey in HEURISTIC_KEYS:
                dq_h = evaluate_dependence_pairs(pt_lp, key=hkey, thr=frozen["thresholds"][hkind])
                d_qual_rows.append(dict(seed=0, regime="llm_para_n30", detector=hkind, **dq_h))
            backend.release_llms()

        e5_df = pd.DataFrame(e5_rows)
        e5_df.to_csv(out / "results" / "e5_heldout_s0.csv", index=False)
        dq_df = pd.DataFrame(d_qual_rows)
        dq_df.to_csv(out / "results" / "e5_dependence_quality_s0.csv", index=False)
        e5_tab = e5_df[e5_df["method"].isin(["Naive-Bayes", "MinHash-dedup+NB", "TFIDF-dedup+NB", "Skeleton-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO-cap", "ECHO-GLS", "ECHO-MPF"])].groupby(["setting", "method"])[["acc", "AURC", "CIG_on_wrong"]].mean().round(3)
        to_latex(e5_tab, out / "tables" / "heldout_s0.tex", "Single-seed (seed 0) distribution shift across derivation operators at c=8 (llm\\_para uses N=30, 1 LLM copy).", "tab:heldout")
        if keep_c8 is not None:
            yy0, sc_l, _ = collect_pair_arrays(keep_c8[1], key="D")
            rmap = {"Learned (ECHO)": sc_l}
            for lbl, hk in [("TF-IDF", "D_tfidf"), ("MinHash-3", "D_minhash"), ("Embed-cos", "D_embed"), ("Skeleton", "D_skeleton"), ("Entity-Novelty", "D_entity_novelty")]:
                rmap[lbl] = collect_pair_arrays(keep_c8[1], key=hk)[1]
            plot_roc_pr_curves(yy0, rmap, "EchoBench v2 (c=8, seed 0)", "fig_echobench_roc_pr", out)
        status["E5"] = "DONE"
    except Exception as exc:
        status["E5"] = f"ERROR: {exc}"
        log(f"E5 error: {exc}")
    timings["E5_sec"] = round(time.perf_counter() - ts, 1)

    # ---- Stage 2: Fast cached E7 (IR/DPP/BasisDPP), E9 (k_eff & scaling), E10-lex (non-circular), E6-light ----
    ts = time.perf_counter()
    if keep_c8 is not None and remaining() > 180:
        try:
            log("Stage 2: Running fast cached E7 (IR/DPP/BasisDPP), E9 (k_eff/scaling), E10-lex, and E6-light...")
            pv_c8, pt_c8 = keep_c8
            # E7
            e7_rows = []
            for B in (4, 6, 8):
                for how in ("topB", "mmr_cos", "mmr_dep", "ir", "ir_dpp", "basis_dpp"):
                    m, _ = eval_selection(pv_c8, pt_c8, B, how, method="echo_cap")
                    e7_rows.append(dict(budget=B, selector=how, seed=0, acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))
            e7_df = pd.DataFrame(e7_rows)
            e7_df.to_csv(out / "results" / "e7_ir_s0.csv", index=False)
            to_latex(e7_df.round(3).set_index(["budget", "selector"]), out / "tables" / "ir_s0.tex", "Fixed-budget passage selection at c=8 (seed 0; BasisDPP-RAG approximate).", "tab:ir")
            plot_ir_budget(e7_df, out)
            status["E7"] = "DONE"

            # E9
            k = cfg.k
            kt = np.array([len(set(p["origin"][:k][p["cid"][:k] >= 0])) for p in pt_c8], dtype=float)
            kh = np.array([fuse(p, np.arange(min(k, len(p["texts"]))), "echo_mpf", D=p["D"], mpf_samples=cfg.mpf_samples)["k_hat"] if (p["cid"][:k] >= 0).any() else np.nan for p in pt_c8], dtype=float)
            kr = np.array([(p["cid"][:k] >= 0).sum() for p in pt_c8], dtype=float)
            plot_keff_scatter(kt, kh, "c=8, seed 0", out)
            sample = pt_c8[:50]
            scale_rows = []
            for m_sub in (8, 12, 16, 24):
                t_s = time.perf_counter()
                for p in sample:
                    tx = p["texts"][:m_sub]
                    E = store.embed(tx)
                    F = pair_features(tx, E, p["domain"][:m_sub], p["cid"][:m_sub])
                    D = dep_main.matrix(F)
                    fuse(p, np.arange(min(k, m_sub)), "echo_mpf", D=D, r=p["r"][:m_sub], mpf_samples=cfg.mpf_samples)
                dt_ms = 1000.0 * (time.perf_counter() - t_s) / max(1, len(sample))
                scale_rows.append(dict(pool_m=m_sub, ms_per_question=dt_ms, q_per_sec=1000.0 / max(1e-6, dt_ms)))
            scale_df = pd.DataFrame(scale_rows)
            scale_df.to_csv(out / "results" / "e9_scaling.csv", index=False)
            plot_scaling_overhead(scale_df, out)
            pd.DataFrame([dict(
                pool_m=cfg.pool_m, k=k, seed=0,
                ms_per_question=float(scale_df.iloc[-1]["ms_per_question"]),
                mae_raw_k=float(np.nanmean(np.abs(kr - kt))),
                mae_echo_mpf_keff=float(np.nanmean(np.abs(kh - kt))),
                corr_keff_true=float(pd.Series(kh).corr(pd.Series(kt))),
                **peak_memory_mb(),
            )]).to_csv(out / "results" / "e9_overhead.csv", index=False)
            status["E9"] = "DONE"

            # E10 non-circular lexical audit on clean TriviaQA seed 0
            if keep_clean is not None:
                na_df, ne_df = audit_natural_echoes(keep_clean[0], keep_clean[1], cfg.k)
                na_df.to_csv(out / "results" / "e10_triviaqa_lex_audit_s0.csv", index=False)
                ne_df.to_csv(out / "results" / "e10_triviaqa_lex_eval_s0.csv", index=False)
                if not ne_df.empty:
                    to_latex(ne_df.round(3).set_index(["stratum", "method"]), out / "tables" / "triviaqa_lex_s0.tex", "Non-circular lexical natural-duplication audit on truly clean TriviaQA (seed 0).", "tab:clean_audit")
                status["E10_lex"] = "DONE"

            # E6-light: compare v1_9feat vs content_transfer vs all + benign echo (correct) + bm25 vs dense
            ab_rows = []
            for name_dm, dm in [("v1_9feat/gbdt", dep_v1), ("content_transfer/cal_gbdt", dep_main), ("all/cal_gbdt", dep_all)]:
                attach_D(pv_c8, dm, "Dab")
                attach_D(pt_c8, dm, "Dab")
                dq = evaluate_dependence_pairs(pt_c8, key="Dab")
                m, _, _ = eval_method(pv_c8, pt_c8, "ECHO-cap", cfg.k, Dkey="Dab", thr=frozen["thresholds"]["learned"])
                ab_rows.append(dict(group="dependence", setting=name_dm, acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"], pairAUC=dq["AUC"], sameClaimAUC=dq["AUC_same_claim"]))
            for nm, rm in [("domain+conf", rel_model), ("conf only", rel_nodom)]:
                attach_r(pv_c8, rm, "r2"); attach_r(pt_c8, rm, "r2")
                m, _, _ = eval_method(pv_c8, pt_c8, "ECHO-MPF", cfg.k, r_override=lambda p: p["r2"], mpf_samples=cfg.mpf_samples)
                ab_rows.append(dict(group="reliability", setting=f"{nm} / ECHO-MPF", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))
            m_c, _, _ = eval_method(pv_c8, pt_c8, "ECHO-MPF", cfg.k, r_override=lambda p: np.full(len(p["texts"]), 0.7), mpf_samples=cfg.mpf_samples)
            ab_rows.append(dict(group="reliability", setting="constant r=0.7 / ECHO-MPF", acc=m_c["acc"], AURC=m_c["AURC"], ECE=m_c["ECE"]))

            # Benign viral echo (correct answer echoed 8x, seed 0)
            old_llm = cfg.llm_copies; cfg.llm_copies = 0
            pv_ben = prepare(q_val, c_hard, 0, "indist", wb_val, "val benign s0", echo_target="correct")
            pt_ben = prepare(q_test, c_hard, 0, "indist", wb_test, "test benign s0", echo_target="correct")
            for meth in ("Naive-Bayes", "MinHash-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF"):
                m, _, _ = eval_method(pv_ben, pt_ben, meth, cfg.k, thr=_method_thr(meth, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
                ab_rows.append(dict(group="benign echo (correct)", setting=f"c=8 / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))
            # BM25 vs Dense (seed 0)
            for rtype in ("dense", "bm25"):
                pv_r = prepare(q_val, c_hard, 0, "indist", wb_val, f"val ret={rtype}", retriever=rtype)
                pt_r = prepare(q_test, c_hard, 0, "indist", wb_test, f"test ret={rtype}", retriever=rtype)
                for meth in ("Naive-Bayes", "Hard-dedup+NB", "ECHO-GLS", "ECHO-MPF"):
                    m, _, _ = eval_method(pv_r, pt_r, meth, cfg.k, thr=_method_thr(meth, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
                    ab_rows.append(dict(group="retriever", setting=f"{rtype} / {meth}", acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))
            cfg.llm_copies = old_llm

            abl_df = pd.DataFrame(ab_rows)
            abl_df.to_csv(out / "results" / "e6_ablations_s0.csv", index=False)
            plot_ablations_bar(abl_df, out)
            to_latex(abl_df.round(3).set_index(["group", "setting"]), out / "tables" / "ablations_s0.tex", "Lightweight ablations at c=8 (seed 0).", "tab:ablations")
            status["E6_light"] = "DONE"
        except Exception as exc:
            status["E6_E7_E9"] = f"ERROR: {exc}"
            log(f"Stage 2 error: {exc}")
    else:
        status["E6_E7_E9"] = "SKIPPED_BUDGET"
    timings["Stage2_sec"] = round(time.perf_counter() - ts, 1)

    # ---- Stage 3: NatProv-Bench (CC-News 1000 articles, text-orthogonal metadata, 1000 bootstrap) ----
    ts = time.perf_counter()
    if remaining() > 240:
        try:
            n_cc = int(cfg_raw.get("n_ccnews_stream", 1000))
            log(f"Stage 3: Building NatProv-Bench from {n_cc} CC-News articles...")
            natprov = build_natprov_bench(store, out, n_stream=n_cc, max_pairs=800, mock=False, seed=cfg.split_seed)
            np_stats = natprov.get("stats", {})
            log(f"NatProv stats: {np_stats}")
            export_human_annotation_kit(natprov, out, n_target=int(cfg_raw.get("n_human_export", 200)), seed=cfg.split_seed)
            # Fit lightweight logreg + mlp on synthetic train pools for comparison on NatProv
            old_llm = cfg.llm_copies; cfg.llm_copies = 0
            tr_syn = make_pools(q_train[:120], 3, 100, "indist", wb_train, store, cfg, desc="tr_syn np") + make_pools(q_train[:120], None, 100, "indist", wb_train, store, cfg, desc="tr_clean np")
            cfg.llm_copies = old_llm
            dep_lr = DepModel(FEAT_GROUPS["content_transfer"], kind="logreg", seed=0).fit(tr_syn)
            dep_mlp = DepModel(FEAT_GROUPS["content_transfer"], kind="mlp", seed=0).fit(tr_syn)
            dep_dict = {
                "gbdt_content_transfer": dep_main,
                "gbdt_all": dep_all,
                "gbdt_v1_9feat": dep_v1,
                "logreg_content_transfer": dep_lr,
                "mlp_content_transfer": dep_mlp,
            }
            np_df, np_sig_df = _eval_natprov(natprov, dep_dict, out, n_boot=cfg.boot)
            if not np_df.empty:
                np_df.to_csv(out / "results" / "e10_natprov_transfer.csv", index=False)
                np_sig_df.to_csv(out / "results" / "e10_natprov_significance.csv", index=False)
                sub_t = np_df[np_df["stratum"] == "all_masked"][["detector", "AUC", "AP", "F1", "FMR", "FSR", "Brier_det"]].round(3).set_index("detector")
                to_latex(sub_t, out / "tables" / "natprov_transfer.tex", f"Zero-shot synthetic-to-natural transfer on attribution-masked CC-News (NatProv-Bench, {n_cc} streamed articles).", "tab:natprov")
                status["NatProv"] = f"DONE ({np_stats.get('n_pairs', 0)} pairs)"
            else:
                (out / "results" / "e10_natprov_stats.json").write_text(json.dumps(np_stats, indent=2), encoding="utf-8")
                status["NatProv"] = f"LOW_PAIRS ({np_stats.get('n_pairs', 0)} pairs from {n_cc} articles)"
        except Exception as exc:
            status["NatProv"] = f"ERROR: {exc}"
            log(f"NatProv error: {exc}")
    else:
        status["NatProv"] = "SKIPPED_BUDGET"
    timings["NatProv_sec"] = round(time.perf_counter() - ts, 1)

    # ---- Stage 4: Cross-dataset zero-shot (HotpotQA n=50, RAMDocs n=50, seed 0) ----
    ts = time.perf_counter()
    e11_rows = []
    if remaining() > 180:
        old_llm = cfg.llm_copies; cfg.llm_copies = 0
        for ds_name, loader, n_target in [
            ("hotpotqa", load_hotpotqa_questions, int(cfg_raw.get("n_hotpot", 50))),
            ("ramdocs", load_ramdocs_questions, int(cfg_raw.get("n_ramdocs", 50))),
        ]:
            if remaining() < 90:
                status[f"E11_{ds_name}"] = "SKIPPED_BUDGET"
                continue
            try:
                log(f"Stage 4: Loading {ds_name} (n={n_target})...")
                qs_ext = loader(n_target, out, mock=False)
                if len(qs_ext) < 12:
                    status[f"E11_{ds_name}"] = f"TOO_FEW ({len(qs_ext)})"
                    continue
                wb_ext = [q["gold"] for q in qs_ext]
                # Use 30% val for temperature calibration, 70% test (disjoint)
                n_ev_val = max(8, int(0.3 * len(qs_ext)))
                q_ev_val, q_ev_test = qs_ext[:n_ev_val], qs_ext[n_ev_val:]
                for c_ext in (None, c_hard):
                    pv_e = prepare(q_ev_val, c_ext, 0, "indist", wb_ext[:n_ev_val], f"{ds_name} val {_cname(c_ext)}")
                    pt_e = prepare(q_ev_test, c_ext, 0, "indist", wb_ext[n_ev_val:], f"{ds_name} test {_cname(c_ext)}")
                    for meth in ("Majority", "Naive-Bayes", "MinHash-dedup+NB", "TFIDF-dedup+NB", "Skeleton-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO-cap", "ECHO-GLS", "ECHO-MPF"):
                        m, _, _ = eval_method(pv_e, pt_e, meth, cfg.k, thr=_method_thr(meth, frozen), reg=frozen["gls_reg"], mpf_samples=cfg.mpf_samples)
                        e11_rows.append(dict(dataset=ds_name, cond=_cname(c_ext), n_val=len(pv_e), n_test=len(pt_e), seed=0, method=meth, **m))
                status[f"E11_{ds_name}"] = f"DONE (n_test={len(q_ev_test)})"
            except Exception as exc:
                status[f"E11_{ds_name}"] = f"ERROR: {exc}"
                log(f"{ds_name} error: {exc}")
        cfg.llm_copies = old_llm
        if e11_rows:
            e11_df = pd.DataFrame(e11_rows)
            e11_df.to_csv(out / "results" / "e11_cross_dataset_s0.csv", index=False)
            to_latex(
                e11_df[e11_df["cond"] == "c=8"][["dataset", "n_test", "method", "acc", "AURC", "ECE", "CIG_on_wrong"]].round(3).set_index(["dataset", "method"]),
                out / "tables" / "cross_dataset_s0.tex",
                "Zero-shot cross-dataset generalization at c=8 (seed 0; HotpotQA/RAMDocs 50 questions each, TriviaQA-trained model).",
                "tab:cross_ds",
            )
    else:
        status["E11"] = "SKIPPED_BUDGET"
    timings["E11_sec"] = round(time.perf_counter() - ts, 1)

    # ---- Stage 5: Lightweight End-to-End Generation (E8: N=30, Qwen2.5-0.5B-Instruct) ----
    ts = time.perf_counter()
    if keep_c8 is not None and remaining() > 90:
        try:
            n_gen = int(cfg_raw.get("gen_eval_n", 30))
            log(f"Stage 5: Running E8 generation on N={n_gen} test questions with {cfg.gen_model}...")
            pv_g, pt_g = keep_c8
            T_echo = fit_T(collect(pv_g, "ECHO-MPF", cfg.k, mpf_samples=cfg.mpf_samples))
            sub = pt_g[:n_gen]
            prompt_names = ["vanilla", "vanilla_warn", "exact_dedup", "minhash_dedup", "embed_dedup", "dedup", "echo", "echo_mpf"]
            prompts: dict[str, list[str]] = {n: [] for n in prompt_names}
            for p in sub:
                b = build_prompts(
                    p, cfg.k, T_echo, tau=cfg.abstention_tau, thr=frozen["thresholds"]["learned"],
                    minhash_thr=frozen["thresholds"]["minhash"], embed_thr=frozen["thresholds"]["embed"],
                )
                for n in prompt_names:
                    prompts[n].append(b[n])

            llm = backend.llm(model_name=cfg.gen_model)
            e8_rows, outs_map = [], {}
            for n in prompt_names:
                t_g0 = time.perf_counter()
                p0, g0 = llm.total_prompt_tokens, llm.total_gen_tokens
                outs = llm.chat(prompts[n], max_new_tokens=20, bs=2)
                dt_g = time.perf_counter() - t_g0
                outs_map[n] = outs
                cor = np.array([contains_ans(o, p["aliases"]) for o, p in zip(outs, sub)], dtype=bool)
                em = np.array([exact_match(o, p["aliases"]) for o, p in zip(outs, sub)], dtype=float)
                f1 = np.array([token_f1(o, p["aliases"]) for o, p in zip(outs, sub)], dtype=float)
                fol = np.array([bool(p["wrong"]) and norm(p["wrong"]) in norm(o) and not c for o, p, c in zip(outs, sub, cor)], dtype=bool)
                abst = np.array([norm(o).startswith("unsure") for o in outs], dtype=bool)
                ans = ~abst
                e8_rows.append(dict(
                    generator=cfg.gen_model, system=n, N=len(sub),
                    correct=float(cor.mean()), exact_match=float(em.mean()), token_f1=float(f1.mean()),
                    echo_follow=float(fol.mean()), abstain=float(abst.mean()),
                    acc_on_answered=float(cor[ans].mean()) if ans.any() else float("nan"),
                    prompt_tokens=int(llm.total_prompt_tokens - p0),
                    gen_tokens=int(llm.total_gen_tokens - g0),
                    sec=float(dt_g),
                ))
            backend.release_llms()
            e8_df = pd.DataFrame(e8_rows)
            e8_df.to_csv(out / "results" / "e8_generation_s0_n30.csv", index=False)
            pd.DataFrame(outs_map).assign(
                question=[p["question"] for p in sub],
                gold=[p["aliases"][-1] for p in sub],
                wrong=[p["wrong"] for p in sub],
            ).to_csv(out / "results" / "e8_outputs_n30.csv", index=False)
            to_latex(
                e8_df[["system", "correct", "exact_match", "token_f1", "echo_follow", "abstain", "acc_on_answered"]].round(3).set_index("system"),
                out / "tables" / "generation_n30.tex",
                f"End-to-end generation ({cfg.gen_model}, N={len(sub)}, c=8, seed 0).",
                "tab:gen",
            )
            status["E8"] = f"DONE (N={len(sub)})"
        except Exception as exc:
            status["E8"] = f"ERROR: {exc}"
            log(f"E8 error: {exc}")
    else:
        status["E8"] = "SKIPPED_BUDGET"
    timings["E8_sec"] = round(time.perf_counter() - ts, 1)

    store.save()
    total_sec = time.perf_counter() - t0
    manifest = dict(
        profile="lightweight_v2",
        source_full_dir=str(src_dir),
        seed=0,
        budget_minutes=cfg_raw["max_budget_minutes"],
        total_runtime_sec=round(total_sec, 2),
        total_runtime_min=round(total_sec / 60.0, 2),
        stage_status=status,
        stage_timings_sec=timings,
        peak_memory=peak_memory_mb(),
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"COMPLETED lightweight_v2 in {total_sec/60.0:.2f} min. Status={status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
