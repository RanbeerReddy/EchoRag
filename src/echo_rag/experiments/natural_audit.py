"""Non-circular natural-echo diagnostic on unperturbed web search contexts."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from echo_rag.fusion.aggregators import eval_method
from echo_rag.models.features import FEAT_NAMES

_FIDX = {n: i for i, n in enumerate(FEAT_NAMES)}


def audit_natural_echoes(
    pv_clean: Sequence[dict[str, Any]],
    pt_clean: Sequence[dict[str, Any]],
    k: int,
    jaccard_thr: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratify unperturbed web contexts using a NON-CIRCULAR lexical signal (3-shingle Jaccard).

    Unlike v1 (which stratified clean questions using the proposed model's own `D` matrix),
    this audit defines natural near-duplication strictly via model-independent lexical overlap
    (cross-domain 3-shingle Jaccard >= jaccard_thr) and also records model-predicted k_eff as a
    separate diagnostic column.
    """
    nat_rows = []
    has_nat_dup: list[bool] = []
    for p in pt_clean:
        idx = np.arange(min(k, len(p["texts"])))
        has = p["cid"][idx] >= 0
        m = int(has.sum())
        if m == 0:
            has_nat_dup.append(False)
            continue
        iu = np.triu_indices(len(idx), 1)
        F_sub = p["F"][np.ix_(idx, idx)]
        if len(iu[0]):
            jacs = F_sub[iu][:, _FIDX["jaccard"]]
            cos_s = F_sub[iu][:, _FIDX["cos"]]
            same_dom = F_sub[iu][:, _FIDX["same_domain"]] > 0.5
            cross_jacs = jacs[~same_dom]
            max_cross_jac = float(cross_jacs.max()) if len(cross_jacs) else 0.0
            max_jac = float(jacs.max())
            max_cos = float(cos_s.max())
        else:
            max_cross_jac = max_jac = max_cos = 0.0

        Dm = p["D"][np.ix_(idx, idx)].copy()
        Dm *= np.outer(has, has)
        np.fill_diagonal(Dm, 0.0)
        soft_k = float((1.0 / (1.0 + Dm.sum(1)))[has].sum())
        dup_flag = bool(max_cross_jac >= jaccard_thr)
        has_nat_dup.append(dup_flag)

        nat_rows.append(
            dict(
                qid=p["qid"],
                m_active=m,
                max_cross_domain_jaccard=max_cross_jac,
                max_jaccard=max_jac,
                max_cos=max_cos,
                k_eff_est_model=soft_k,
                eff_ratio_est_model=soft_k / max(1, m),
                has_lexical_dup_cross_domain=dup_flag,
            )
        )

    audit_df = pd.DataFrame(nat_rows)
    flags = np.asarray(has_nat_dup, dtype=bool)
    strata = {
        "all_clean": np.ones(len(pt_clean), dtype=bool),
        f"lex_dup (cross-dom jac>={jaccard_thr})": flags,
        f"no_lex_dup (cross-dom jac<{jaccard_thr})": ~flags,
    }
    eval_rows = []
    for sname, mask in strata.items():
        if mask.sum() < 5:
            continue
        sub_t = [q for q, keep in zip(pt_clean, mask) if keep]
        for meth in [
            "Majority", "Naive-Bayes", "MinHash-dedup+NB", "Embed-dedup+NB",
            "Hard-dedup+NB", "Rahadi-MC+NB", "ECHO", "ECHO-cap", "ECHO-GLS", "ECHO-MPF",
        ]:
            m, _, _ = eval_method(pv_clean, sub_t, meth, k)
            eval_rows.append(
                dict(
                    stratum=sname,
                    n_questions=int(mask.sum()),
                    method=meth,
                    acc=m["acc"],
                    ECE=m["ECE"],
                    Brier=m["Brier"],
                    AURC=m["AURC"],
                )
            )
    return audit_df, pd.DataFrame(eval_rows)
