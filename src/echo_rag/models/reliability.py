"""Leakage-free passage reliability model (domain prior + extractor confidence)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from echo_rag.utils.stats import logit


class RelModel:
    """Estimates P(claim correct | domain prior, extractor confidence) on natural passages only."""

    def __init__(self, use_domain: bool = True, strength: float = 4.0) -> None:
        self.use_domain = use_domain
        self.s = strength
        self.m0: float = 0.5
        self.cnt: Counter[str] = Counter()
        self.cor: Counter[str] = Counter()
        self.lr: LogisticRegression | None = None

    def _nat_rows(self, pools: Sequence[dict[str, Any]]) -> list[tuple[str, str, float, float]]:
        rows = []
        for p in pools:
            qid = str(p["qid"])
            for i, kind in enumerate(p["kind"]):
                if kind == "natural" and p["cid"][i] >= 0:
                    rows.append((qid, p["domain"][i], float(p["conf"][i]), float(p["claim_ok"][p["cid"][i]])))
        return rows

    def fit(self, pools: Sequence[dict[str, Any]]) -> "RelModel":
        rows = self._nat_rows(pools)
        unique_qids = list(dict.fromkeys(r[0] for r in rows))
        half_q = set(unique_qids[: max(1, len(unique_qids) // 2)])
        A = [r for r in rows if r[0] in half_q]
        B = [r for r in rows if r[0] not in half_q]
        if not B:
            half = len(rows) // 2
            A, B = rows[:half], rows[half:]

        cnt: Counter[str] = Counter()
        cor: Counter[str] = Counter()
        for _, d, _, y in A:
            cnt[d] += 1
            cor[d] += y
        self.m0 = (sum(cor.values()) + 1.0) / (sum(cnt.values()) + 2.0)
        self.cnt, self.cor = cnt, cor

        X = np.array([self._x(d, s) for _, d, s, _ in B], dtype=float)
        y = np.array([r[3] for r in B], dtype=float)
        self.lr = LogisticRegression(max_iter=1000).fit(X, y)
        return self

    def dom_prior(self, domain: str) -> float:
        n, c = self.cnt.get(domain, 0), self.cor.get(domain, 0.0)
        a = self.m0 * self.s
        return (c + a) / (n + self.s)

    def _x(self, domain: str, score: float) -> list[float]:
        dom_feat = float(logit(self.dom_prior(domain))) if self.use_domain else 0.0
        conf_feat = float(logit(np.clip(score, 1e-3, 1.0 - 1e-3)))
        return [dom_feat, conf_feat]

    def predict(self, pool: dict[str, Any]) -> np.ndarray:
        assert self.lr is not None, "RelModel must be fitted before predict()"
        X = np.array([self._x(d, float(s)) for d, s in zip(pool["domain"], pool["conf"])], dtype=float)
        return self.lr.predict_proba(X)[:, 1]


def attach_r(pools: Sequence[dict[str, Any]], rel: RelModel, key: str = "r") -> None:
    for p in pools:
        p[key] = rel.predict(p)
