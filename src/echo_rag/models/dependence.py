"""Learned passage-dependence estimators, heuristic baselines, calibration, and diagnostics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from echo_rag.models.features import FEAT_NAMES
from echo_rag.utils.stats import brier_score, ece_score
from echo_rag.utils.text import minhash_signature, norm, shingles

_FEAT_IDX = {name: i for i, name in enumerate(FEAT_NAMES)}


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


def _temp_scale_probs(probs: np.ndarray, T: float) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    scaled = logits / max(1e-3, T)
    return 1.0 / (1.0 + np.exp(-np.clip(scaled, -30.0, 30.0)))


class DepModel:
    """Predicts calibrated pairwise probability D_ij = P(o(i) = o(j) | phi_ij)."""

    def __init__(
        self,
        cols: Sequence[int],
        kind: str = "gbdt",
        seed: int = 0,
        calibrate: bool = False,
    ) -> None:
        self.cols = list(cols)
        self.kind = kind
        self.seed = seed
        self.calibrate = calibrate
        self.temp: float = 1.0
        self.m: Any = None

    def fit(self, pools: Sequence[dict[str, Any]], val_pools: Sequence[dict[str, Any]] | None = None) -> "DepModel":
        X, y = pairs_xy(pools, self.cols)
        if len(X) == 0 or len(np.unique(y)) < 2:
            raise ValueError("DepModel.fit requires both positive and negative training pairs.")
        if self.kind in ("gbdt", "calibrated_gbdt"):
            self.m = HistGradientBoostingClassifier(
                max_iter=180,
                learning_rate=0.08,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=self.seed,
            ).fit(X, y)
            if self.kind == "calibrated_gbdt":
                self.calibrate = True
        elif self.kind == "mlp":
            self.m = make_pipeline(
                StandardScaler(),
                MLPClassifier(
                    hidden_layer_sizes=(48, 24),
                    alpha=1e-3,
                    max_iter=250,
                    early_stopping=len(X) >= 200,
                    random_state=self.seed,
                ),
            ).fit(X, y)
        elif self.kind == "logreg":
            self.m = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=1000, C=2.0, random_state=self.seed),
            ).fit(X, y)
        else:
            raise ValueError(f"Unknown dependence model kind: {self.kind}")

        if self.calibrate and val_pools:
            self.fit_temperature(val_pools)
        return self

    def fit_temperature(self, val_pools: Sequence[dict[str, Any]]) -> float:
        """Fit Platt temperature T strictly on validation pools to calibrate edge probabilities."""
        Xv, yv = pairs_xy(val_pools, self.cols)
        if len(Xv) == 0 or len(np.unique(yv)) < 2:
            self.temp = 1.0
            return 1.0
        raw_p = self.m.predict_proba(Xv)[:, 1]
        yv_f = np.asarray(yv, dtype=float)

        def nll(log_t: float) -> float:
            p = np.clip(_temp_scale_probs(raw_p, float(np.exp(log_t))), 1e-6, 1.0 - 1e-6)
            return float(-np.mean(yv_f * np.log(p) + (1.0 - yv_f) * np.log(1.0 - p)))

        res = minimize_scalar(nll, bounds=(np.log(0.2), np.log(8.0)), method="bounded")
        self.temp = float(np.exp(res.x))
        return self.temp

    def predict_pairs(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros((0,), dtype=np.float32)
        p = self.m.predict_proba(X[:, self.cols])[:, 1]
        if self.calibrate and self.temp != 1.0:
            p = _temp_scale_probs(p, self.temp)
        return np.asarray(p, dtype=np.float32)

    def matrix(self, F: np.ndarray) -> np.ndarray:
        M = F.shape[0]
        D = np.zeros((M, M), dtype=np.float32)
        if M < 2:
            return D
        iu = np.triu_indices(M, 1)
        probs = self.predict_pairs(F[iu])
        D[iu] = probs
        return D + D.T


class HeuristicDepDetector:
    """Non-learned pairwise dependence score matrix for fair baseline comparisons.

    Supported kinds:
      - 'exact': normalized exact text equality
      - 'tfidf': TF-IDF (1-2 gram) cosine similarity
      - 'minhash': 64-perm MinHash over 3-word shingles (precomputed col 3)
      - 'minhash5': 64-perm MinHash over 5-word shingles (Metales et al., 2026)
      - 'embed': dense embedding cosine similarity (clipped to [0, 1])
      - 'skeleton': masked writing-skeleton 4-gram Jaccard (Zhou et al., EMNLP 2026)
      - 'entity_novelty': 1 - entity_novelty (Metales et al., 2026)
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind

    def matrix(self, F: np.ndarray, texts: Sequence[str] | None = None) -> np.ndarray:
        M = F.shape[0]
        D = np.zeros((M, M), dtype=np.float32)
        if M < 2:
            return D
        if self.kind == "exact":
            assert texts is not None, "exact detector requires texts"
            nt = [norm(t) for t in texts]
            for i in range(M):
                for j in range(i + 1, M):
                    v = 1.0 if (nt[i] and nt[i] == nt[j]) else 0.0
                    D[i, j] = D[j, i] = v
        elif self.kind == "minhash5":
            assert texts is not None, "minhash5 detector requires texts"
            mh = [minhash_signature(shingles(t, n=5), num_perm=64) for t in texts]
            for i in range(M):
                for j in range(i + 1, M):
                    v = float(np.mean(mh[i] == mh[j]))
                    D[i, j] = D[j, i] = v
        elif self.kind == "tfidf":
            D = np.clip(F[..., _FEAT_IDX["tfidf_cos"]].astype(np.float32), 0.0, 1.0).copy()
        elif self.kind == "minhash":
            D = np.clip(F[..., _FEAT_IDX["minhash"]].astype(np.float32), 0.0, 1.0).copy()
        elif self.kind == "embed":
            D = np.clip(F[..., _FEAT_IDX["cos"]].astype(np.float32), 0.0, 1.0).copy()
        elif self.kind == "skeleton":
            D = np.clip(F[..., _FEAT_IDX["skeleton_jac"]].astype(np.float32), 0.0, 1.0).copy()
        elif self.kind == "entity_novelty":
            D = np.clip(1.0 - F[..., _FEAT_IDX["ent_novelty"]].astype(np.float32), 0.0, 1.0).copy()
        else:
            raise ValueError(f"Unknown heuristic detector kind: {self.kind}")
        np.fill_diagonal(D, 0.0)
        return D


def attach_D(pools: Sequence[dict[str, Any]], dep: DepModel, key: str = "D") -> None:
    for p in pools:
        p[key] = dep.matrix(p["F"])


def attach_heuristic_D(pools: Sequence[dict[str, Any]], kind: str, key: str) -> None:
    det = HeuristicDepDetector(kind)
    for p in pools:
        p[key] = det.matrix(p["F"], texts=p["texts"])


def collect_pair_arrays(
    pools: Sequence[dict[str, Any]],
    key: str = "D",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_score, same_claim_mask) flattened across all pools."""
    yy_list, sc_list, same_c_list = [], [], []
    for p in pools:
        m = len(p["texts"])
        if m < 2:
            continue
        iu = np.triu_indices(m, 1)
        yy_list.append(p["Y"][iu])
        sc_list.append(p[key][iu])
        same_c_list.append(p["F"][iu][:, _FEAT_IDX["same_claim"]] > 0.5)
    if not yy_list:
        return np.array([]), np.array([]), np.array([], dtype=bool)
    return (
        np.concatenate(yy_list).astype(float),
        np.concatenate(sc_list).astype(float),
        np.concatenate(same_c_list).astype(bool),
    )


def tune_threshold_on_val(
    pools: Sequence[dict[str, Any]],
    key: str = "D",
    grid: Sequence[float] | None = None,
    metric: str = "f1",
) -> float:
    """Select binarization threshold strictly on validation pairs."""
    yy, sc, _ = collect_pair_arrays(pools, key=key)
    if len(yy) == 0 or len(np.unique(yy)) < 2:
        return 0.5
    if grid is None:
        grid = np.linspace(0.1, 0.95, 18)
    best_thr, best_val = 0.5, -1.0
    for thr in grid:
        pred = (sc > thr).astype(int)
        if metric == "f1":
            val = float(f1_score(yy, pred, zero_division=0))
        elif metric == "balanced_acc":
            rec = float(recall_score(yy, pred, zero_division=0))
            neg = yy < 0.5
            spec = float((pred[neg] == 0).mean()) if neg.any() else 0.0
            val = 0.5 * (rec + spec)
        else:
            raise ValueError(f"Unknown threshold metric: {metric}")
        if val > best_val:
            best_val, best_thr = val, float(thr)
    return best_thr


def evaluate_dependence_pairs(
    pools: Sequence[dict[str, Any]],
    key: str = "D",
    thr: float = 0.5,
) -> dict[str, float]:
    """Evaluate pairwise dependence quality, hard-negative FPR, false-split FNR, and calibration."""
    yy, sc, same_c = collect_pair_arrays(pools, key=key)
    if len(yy) == 0:
        return {
            k: float("nan")
            for k in (
                "AUC", "AP", "F1", "Precision", "Recall", "FMR", "FSR",
                "AUC_same_claim", "AP_same_claim", "FPR_same_claim",
                "ECE_det", "Brier_det", "n_pairs", "n_pos", "n_same_claim",
            )
        }
    pred = sc > thr
    pos = yy >= 0.5
    neg = ~pos
    out: dict[str, float] = dict(
        AUC=float(roc_auc_score(yy, sc)) if len(np.unique(yy)) > 1 else float("nan"),
        AP=float(average_precision_score(yy, sc)) if len(np.unique(yy)) > 1 else float("nan"),
        F1=float(f1_score(yy, pred, zero_division=0)),
        Precision=float(precision_score(yy, pred, zero_division=0)),
        Recall=float(recall_score(yy, pred, zero_division=0)),
        FMR=float(pred[neg].mean()) if neg.any() else float("nan"),  # false merge rate
        FSR=float((~pred[pos]).mean()) if pos.any() else float("nan"),  # false split rate
        ECE_det=ece_score(np.clip(sc, 0.0, 1.0), yy),
        Brier_det=brier_score(np.clip(sc, 0.0, 1.0), yy),
        n_pairs=float(len(yy)),
        n_pos=float(pos.sum()),
        n_same_claim=float(same_c.sum()),
    )
    if same_c.any() and len(np.unique(yy[same_c])) > 1:
        yy_sc, sc_sc = yy[same_c], sc[same_c]
        neg_sc = yy_sc < 0.5
        out["AUC_same_claim"] = float(roc_auc_score(yy_sc, sc_sc))
        out["AP_same_claim"] = float(average_precision_score(yy_sc, sc_sc))
        out["FPR_same_claim"] = float((sc_sc[neg_sc] > thr).mean()) if neg_sc.any() else 0.0
    else:
        out["AUC_same_claim"] = float("nan")
        out["AP_same_claim"] = float("nan")
        out["FPR_same_claim"] = float("nan")
    return out
