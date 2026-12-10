"""Natural-echo audit on unperturbed web search documents (no synthetic injection)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from echo_rag.fusion.aggregators import collect, eval_method


def audit_natural_echoes(
    pv_clean: Sequence[dict[str, Any]],
    pt_clean: Sequence[dict[str, Any]],
    k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure natural passage dependence and stratified fusion behavior on clean web results."""
    nat_rows = []
    ratios = []
    for p in pt_clean:
        idx = np.arange(min(k, len(p["texts"])))
        has = p["cid"][idx] >= 0
        m = int(has.sum())
        if m == 0:
            ratios.append(1.0)
            continue
        Dm = p["D"][np.ix_(idx, idx)].copy()
        Dm *= np.outer(has, has)
        np.fill_diagonal(Dm, 0.0)
        soft_k = float((1.0 / (1.0 + Dm.sum(1)))[has].sum())
        ratios.append(soft_k / max(1, m))

        iu = np.triu_indices(len(idx), 1)
        F_sub = p["F"][np.ix_(idx, idx)]
        max_cos = float(F_sub[iu][:, 0].max()) if len(iu[0]) else 0.0
        max_jac = float(F_sub[iu][:, 1].max()) if len(iu[0]) else 0.0
        max_dep = float(Dm[iu].max()) if len(iu[0]) else 0.0
        nat_rows.append(
            dict(
                qid=p["qid"],
                m_active=m,
                k_eff_est=soft_k,
                eff_ratio=soft_k / max(1, m),
                max_cos=max_cos,
                max_jaccard=max_jac,
                max_D=max_dep,
                has_natural_echo=bool(max_dep > 0.5),
            )
        )

    audit_df = pd.DataFrame(nat_rows)
    ratios_arr = np.asarray(ratios, dtype=float)
    strata = {
        "all_clean": np.ones(len(pt_clean), dtype=bool),
        "natural_echo (eff_ratio < 0.8)": ratios_arr < 0.8,
        "independent (eff_ratio >= 0.8)": ratios_arr >= 0.8,
    }
    eval_rows = []
    for sname, mask in strata.items():
        if mask.sum() < 5:
            continue
        sub_t = [q for q, keep in zip(pt_clean, mask) if keep]
        for meth in ["Majority", "Naive-Bayes", "Hard-dedup+NB", "ECHO", "ECHO-cap", "ECHO-GLS"]:
            m, _, _ = eval_method(pv_clean, sub_t, meth, k)
            eval_rows.append(
                dict(
                    stratum=sname,
                    n_questions=int(mask.sum()),
                    method=meth,
                    acc=m["acc"],
                    ECE=m["ECE"],
                    AURC=m["AURC"],
                )
            )
    return audit_df, pd.DataFrame(eval_rows)
