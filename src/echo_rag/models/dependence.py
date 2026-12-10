"""Learned passage-dependence estimators and evaluation diagnostics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def pairs_xy(pools: Sequence[dict[str, Any]], cols: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Flatten upper-triangular passage pairs across question pools into (X, y)."""
    X, y = [], []
    for p in pools:
        m = len(p["texts"])
        if m < 2:
            continue
        iu = np.triu_indices(m, 1)
        X.append(p["F"][iu][:, cols])
        y.append(p["Y"][iu])
    if not X:
        return np.zeros((0, len(cols)), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.vstack(X), np.concatenate(y)


class DepModel:
    """Predicts pairwise probability D_ij = P(o(i) = o(j) | phi_ij)."""

    def __init__(self, cols: Sequence[int], kind: str = "gbdt", seed: int = 0) -> None:
        self.cols = list(cols)
        self.kind = kind
        self.seed = seed
        self.m: Any = None

    def fit(self, pools: Sequence[dict[str, Any]]) -> "DepModel":
        X, y = pairs_xy(pools, self.cols)
        if self.kind == "gbdt":
            self.m = HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.1,
                random_state=self.seed,
            ).fit(X, y)
        elif self.kind == "mlp":
            self.m = make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(32, 16),
                    max_iter=200,
                    early_stopping=True,
                    random_state=self.seed,
                ),
            ).fit(X, y)
        elif self.kind == "logreg":
            self.m = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, C=5.0, random_state=self.seed),
            ).fit(X, y)
        else:
            raise ValueError(f"Unknown dependence model kind: {self.kind}")
        return self

    def matrix(self, F: np.ndarray) -> np.ndarray:
        M = F.shape[0]
        D = np.zeros((M, M), dtype=np.float32)
        if M < 2:
            return D
        iu = np.triu_indices(M, 1)
        probs = self.m.predict_proba(F[iu][:, self.cols])[:, 1]
        D[iu] = probs
        return D + D.T


def attach_D(pools: Sequence[dict[str, Any]], dep: DepModel, key: str = "D") -> None:
    for p in pools:
        p[key] = dep.matrix(p["F"])


def evaluate_dependence_pairs(
    pools: Sequence[dict[str, Any]],
    key: str = "D",
) -> dict[str, float]:
    """Evaluate pairwise dependence accuracy overall and on same-claim hard negatives."""
    yy_list, sc_list, same_c_list = [], [], []
    for p in pools:
        m = len(p["texts"])
        if m < 2:
            continue
        iu = np.triu_indices(m, 1)
        yy_list.append(p["Y"][iu])
        sc_list.append(p[key][iu])
        same_c_list.append(p["F"][iu][:, 6] > 0.5)  # same_claim column

    yy = np.concatenate(yy_list)
    sc = np.concatenate(sc_list)
    same_c = np.concatenate(same_c_list)

    out = dict(
        AUC=float(roc_auc_score(yy, sc)) if len(np.unique(yy)) > 1 else float("nan"),
        AP=float(average_precision_score(yy, sc)) if len(np.unique(yy)) > 1 else float("nan"),
        F1=float(f1_score(yy, sc > 0.5, zero_division=0)),
    )
    if same_c.any() and len(np.unique(yy[same_c])) > 1:
        yy_sc, sc_sc = yy[same_c], sc[same_c]
        neg = yy_sc < 0.5
        out["AUC_same_claim"] = float(roc_auc_score(yy_sc, sc_sc))
        out["AP_same_claim"] = float(average_precision_score(yy_sc, sc_sc))
        out["FPR_same_claim"] = float((sc_sc[neg] > 0.5).mean()) if neg.any() else 0.0
    else:
        out["AUC_same_claim"] = float("nan")
        out["AP_same_claim"] = float("nan")
        out["FPR_same_claim"] = float("nan")
    return out
