"""Final <=4.5-min lightweight supplement (keeps total additional compute < 29 min < 30 min cap).

Runs ONLY fast non-LLM stages skipped by budget guard:
  - E7 (IR/DPP/BasisDPP, seed 0, cached)
  - E9 (k_eff tracking + CPU scaling, seed 0, cached)
  - E10-lex (non-circular TriviaQA clean audit, seed 0, cached)
  - E10 NatProv-Bench (CC-News 1,000 articles, text-orthogonal metadata, 1,000 bootstrap)
  - E11 HotpotQA (50 q) & RAMDocs (50 q) zero-shot transfer
Strictly checks remaining wall-clock budget (hard cap = 270s = 4.5 min).
"""

from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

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
    plot_ir_budget,
    plot_keff_scatter,
    plot_scaling_overhead,
    to_latex,
)
from echo_rag.experiments.runner import (
    _attach_all_heuristics,
    _cname,
    _eval_natprov,
    _method_thr,
)
from echo_rag.fusion.aggregators import eval_method, fuse
from echo_rag.fusion.retrieval import eval_selection
from echo_rag.models.dependence import DepModel, attach_D
from echo_rag.models.features import FEAT_GROUPS, pair_features
from echo_rag.models.reliability import attach_r


def main() -> int:
    t0 = time.perf_counter()
    BUDGET = 270.0  # 4.5 min (total: 24.24 + <=4.5 <= 28.74 min < 30 min!)
    src_dir = Path("echo_rag_out/laptop_v2")
    out = Path("echo_rag_out/lightweight_v2")
    status = {}

    def rem() -> float:
        return BUDGET - (time.perf_counter() - t0)

    def log(msg: str) -> None:
        print(f"[extra {(time.perf_counter()-t0)/60:.2f}m | rem={rem()/60:.2f}m] {msg}", flush=True)

    with (src_dir / "checkpoints" / "models.pkl").open("rb") as f:
        saved = pickle.load(f)
    frozen = json.loads((src_dir / "checkpoints" / "config_frozen.json").read_text(encoding="utf-8"))
    dep_main: DepModel = saved["dep_main"]
    dep_all: DepModel = saved["dep_all"]
    dep_v1: DepModel = saved["dep_v1"]
    rel_model = saved["rel_model"]

    with (src_dir / "cache" / "base_laptop_v2_off3000_hf.pkl").open("rb") as f:
        base = pickle.load(f)[:600]
    perm = np.random.default_rng(2026).permutation(len(base))
    n_tr, n_va = int(0.4 * len(base)), int(0.2 * len(base))
    q_train = [base[i] for i in perm[:n_tr]]
    q_val = [base[i] for i in perm[n_tr : n_tr + n_va]]
    q_test = [base[i] for i in perm[n_tr + n_va :]]
    wb_train = [q["gold"] for q in q_train]
    wb_val = [q["gold"] for q in q_val]
    wb_test = [q["gold"] for q in q_test]

    cfg = EchoConfig(
        profile="lightweight_v2", mock=False, out_dir=str(out),
        stream_offset=3000, n_q=600, seeds=[0], copies=[None, 8],
        k=8, pool_m=24, max_windows=40, bg_copy_rate=0.5,
        llm_copies=0, gen_eval_n=0, boot=1000, mpf_samples=32,
        emb_model="sentence-transformers/all-MiniLM-L6-v2",
        qa_model="deepset/roberta-base-squad2", split_seed=2026,
    )
    backend = HFBackend(emb_model=cfg.emb_model, qa_model=cfg.qa_model, gen_model="Qwen/Qwen2.5-0.5B-Instruct")
    store = Store(backend, cache_dir=src_dir / "cache")

    def prepare(qs, c, seed, mode, wb, desc):
        pools = make_pools(qs, c, seed, mode, wb, store, cfg, desc=desc)
        attach_D(pools, dep_main)
        attach_r(pools, rel_model)
        _attach_all_heuristics(pools)
        return pools

    # 1. Fast cached NatProv-Bench (1000 CC-News articles) first so real natural evidence is guaranteed!
    if rem() > 60:
        try:
            log("Running NatProv-Bench (1,000 CC-News articles)...")
            natprov = build_natprov_bench(store, out, n_stream=1000, max_pairs=800, mock=False, seed=2026)
            st = natprov.get("stats", {})
            log(f"NatProv stats: {st}")
            (out / "results" / "e10_natprov_stats.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
            export_human_annotation_kit(natprov, out, n_target=200, seed=2026)
            tr_syn = make_pools(q_train[:120], 3, 100, "indist", wb_train, store, cfg, desc="tr_syn") + make_pools(q_train[:120], None, 100, "indist", wb_train, store, cfg, desc="tr_cl")
            dep_lr = DepModel(FEAT_GROUPS["content_transfer"], kind="logreg", seed=0).fit(tr_syn)
            dep_mlp = DepModel(FEAT_GROUPS["content_transfer"], kind="mlp", seed=0).fit(tr_syn)
            np_df, np_sig = _eval_natprov(natprov, {"gbdt_content_transfer": dep_main, "gbdt_all": dep_all, "gbdt_v1_9feat": dep_v1, "logreg_content_transfer": dep_lr, "mlp_content_transfer": dep_mlp}, out, n_boot=1000)
            if not np_df.empty:
                np_df.to_csv(out / "results" / "e10_natprov_transfer.csv", index=False)
                np_sig.to_csv(out / "results" / "e10_natprov_significance.csv", index=False)
                sub_t = np_df[np_df["stratum"] == "all_masked"][["detector", "AUC", "AP", "F1", "FMR", "FSR", "Brier_det"]].round(3).set_index("detector")
                to_latex(sub_t, out / "tables" / "natprov_transfer.tex", "Zero-shot synthetic-to-natural transfer on attribution-masked CC-News (1,000 streamed articles).", "tab:natprov")
                status["NatProv"] = f"DONE ({st.get('n_pairs', 0)} pairs)"
            else:
                status["NatProv"] = f"INSUFFICIENT_LABELED_PAIRS ({st.get('n_pairs', 0)} pairs from 1000 articles)"
        except Exception as exc:
            status["NatProv"] = f"ERROR: {exc}"
            log(f"NatProv error: {exc}")

    # 2. Fast cached E7 (IR/DPP/BasisDPP) + E9 (k_eff & scaling) + E10-lex
    if rem() > 40:
        try:
            log("Running E7, E9, and non-circular E10-lex (cached seed 0)...")
            pv_c8 = prepare(q_val, 8, 0, "indist", wb_val, "val c8")
            pt_c8 = prepare(q_test, 8, 0, "indist", wb_test, "test c8")
            e7_rows = []
            for B in (4, 6, 8):
                for how in ("topB", "mmr_cos", "mmr_dep", "ir", "ir_dpp", "basis_dpp"):
                    m, _ = eval_selection(pv_c8, pt_c8, B, how, method="echo_cap")
                    e7_rows.append(dict(budget=B, selector=how, seed=0, acc=m["acc"], AURC=m["AURC"], ECE=m["ECE"]))
            e7_df = pd.DataFrame(e7_rows)
            e7_df.to_csv(out / "results" / "e7_ir_s0.csv", index=False)
            to_latex(e7_df.round(3).set_index(["budget", "selector"]), out / "tables" / "ir_s0.tex", "Fixed-budget passage selection at c=8 (seed 0; BasisDPP-RAG approximate).", "tab:ir")
            plot_ir_budget(e7_df, out)

            k = 8
            kt = np.array([len(set(p["origin"][:k][p["cid"][:k] >= 0])) for p in pt_c8], dtype=float)
            kh = np.array([fuse(p, np.arange(min(k, len(p["texts"]))), "echo_mpf", D=p["D"], mpf_samples=32)["k_hat"] if (p["cid"][:k] >= 0).any() else np.nan for p in pt_c8], dtype=float)
            kr = np.array([(p["cid"][:k] >= 0).sum() for p in pt_c8], dtype=float)
            plot_keff_scatter(kt, kh, "c=8, seed 0", out)
            sample = pt_c8[:40]
            scale_rows = []
            for m_sub in (8, 12, 16, 24):
                ts = time.perf_counter()
                for p in sample:
                    tx = p["texts"][:m_sub]
                    E = store.embed(tx)
                    F = pair_features(tx, E, p["domain"][:m_sub], p["cid"][:m_sub])
                    D = dep_main.matrix(F)
                    fuse(p, np.arange(min(k, m_sub)), "echo_mpf", D=D, r=p["r"][:m_sub], mpf_samples=32)
                dt_ms = 1000.0 * (time.perf_counter() - ts) / max(1, len(sample))
                scale_rows.append(dict(pool_m=m_sub, ms_per_question=dt_ms, q_per_sec=1000.0 / max(1e-6, dt_ms)))
            scale_df = pd.DataFrame(scale_rows)
            scale_df.to_csv(out / "results" / "e9_scaling.csv", index=False)
            plot_scaling_overhead(scale_df, out)
            pd.DataFrame([dict(
                pool_m=24, k=8, seed=0,
                ms_per_question=float(scale_df.iloc[-1]["ms_per_question"]),
                mae_raw_k=float(np.nanmean(np.abs(kr - kt))),
                mae_echo_mpf_keff=float(np.nanmean(np.abs(kh - kt))),
                corr_keff_true=float(pd.Series(kh).corr(pd.Series(kt))),
                **peak_memory_mb(),
            )]).to_csv(out / "results" / "e9_overhead.csv", index=False)

            pv_cl = prepare(q_val, None, 0, "indist", wb_val, "val clean")
            pt_cl = prepare(q_test, None, 0, "indist", wb_test, "test clean")
            na_df, ne_df = audit_natural_echoes(pv_cl, pt_cl, 8)
            na_df.to_csv(out / "results" / "e10_triviaqa_lex_audit_s0.csv", index=False)
            ne_df.to_csv(out / "results" / "e10_triviaqa_lex_eval_s0.csv", index=False)
            if not ne_df.empty:
                to_latex(ne_df.round(3).set_index(["stratum", "method"]), out / "tables" / "triviaqa_lex_s0.tex", "Non-circular cross-domain lexical audit on truly clean TriviaQA (seed 0).", "tab:clean_audit")
            status["E7_E9_E10lex"] = "DONE"
        except Exception as exc:
            status["E7_E9_E10lex"] = f"ERROR: {exc}"
            log(f"E7/E9/E10lex error: {exc}")

    # 3. Cross-dataset zero-shot: HotpotQA (50) & RAMDocs (50)
    e11_rows = []
    for ds_name, loader in [("hotpotqa", load_hotpotqa_questions), ("ramdocs", load_ramdocs_questions)]:
        if rem() < 35:
            status[f"E11_{ds_name}"] = "SKIPPED_BUDGET"
            continue
        try:
            log(f"Running {ds_name} (n=50)...")
            qs_ext = loader(50, out, mock=False)
            if len(qs_ext) < 12:
                status[f"E11_{ds_name}"] = f"TOO_FEW ({len(qs_ext)})"
                continue
            wb_ext = [q["gold"] for q in qs_ext]
            n_v = max(10, int(0.3 * len(qs_ext)))
            qv_e, qt_e = qs_ext[:n_v], qs_ext[n_v:]
            for c_ext in (None, 8):
                pv_e = prepare(qv_e, c_ext, 0, "indist", wb_ext[:n_v], f"{ds_name} v {_cname(c_ext)}")
                pt_e = prepare(qt_e, c_ext, 0, "indist", wb_ext[n_v:], f"{ds_name} t {_cname(c_ext)}")
                for meth in ("Majority", "Naive-Bayes", "MinHash-dedup+NB", "TFIDF-dedup+NB", "Skeleton-dedup+NB", "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO-cap", "ECHO-GLS", "ECHO-MPF"):
                    m, _, _ = eval_method(pv_e, pt_e, meth, 8, thr=_method_thr(meth, frozen), reg=frozen["gls_reg"], mpf_samples=32)
                    e11_rows.append(dict(dataset=ds_name, cond=_cname(c_ext), n_val=len(pv_e), n_test=len(pt_e), seed=0, method=meth, **m))
            status[f"E11_{ds_name}"] = f"DONE (n_test={len(qt_e)})"
        except Exception as exc:
            status[f"E11_{ds_name}"] = f"ERROR: {exc}"
            log(f"{ds_name} error: {exc}")
    if e11_rows:
        e11_df = pd.DataFrame(e11_rows)
        e11_df.to_csv(out / "results" / "e11_cross_dataset_s0.csv", index=False)
        to_latex(
            e11_df[e11_df["cond"] == "c=8"][["dataset", "n_test", "method", "acc", "AURC", "ECE", "CIG_on_wrong"]].round(3).set_index(["dataset", "method"]),
            out / "tables" / "cross_dataset_s0.tex",
            "Zero-shot cross-dataset evaluation at c=8 (seed 0; 50 questions per dataset, TriviaQA-trained estimator).",
            "tab:cross_ds",
        )

    store.save()
    elapsed = time.perf_counter() - t0
    (out / "extra_manifest.json").write_text(json.dumps(dict(runtime_sec=round(elapsed, 2), runtime_min=round(elapsed / 60.0, 2), status=status), indent=2), encoding="utf-8")
    log(f"EXTRA DONE in {elapsed/60:.2f} min. Status={status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
