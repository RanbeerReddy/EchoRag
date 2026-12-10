"""Claim fusion baselines and ECHO dependence-aware weighting aggregators."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Sequence

import numpy as np
from scipy.sparse.csgraph import connected_components

from echo_rag.utils.stats import conf_correct, fit_T, llr_vec, metrics_from

METHODS: list[str] = [
    "Top-1",
    "Majority",
    "Naive-Bayes",
    "MMR+NB",
    "Hard-dedup+NB",
    "ECHO",
    "ECHO-cap",
    "ECHO-GLS",
    "ECHO (oracle D)",
    "ECHO-cap (oracle D)",
]

BASELINES: list[str] = [
    "Top-1",
    "Majority",
    "Naive-Bayes",
    "MMR+NB",
    "Hard-dedup+NB",
]


def clusters(Dm: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Connected components over pairwise dependence matrix thresholded at thr."""
    _, lab = connected_components(Dm > thr, directed=False)
    return lab


def echo_weights_soft(Dm: np.ndarray) -> np.ndarray:
    """Kish-style effective weights w_i = 1 / (1 + sum_{j != i} D_ij)."""
    return 1.0 / (1.0 + Dm.sum(axis=1))


def echo_weights_cap(Dm: np.ndarray, has: np.ndarray, thr: float = 0.5) -> np.ndarray:
    """Cluster-capped effective weights ensuring every cluster contributes total weight <= 1."""
    soft = echo_weights_soft(Dm)
    lab = clusters(Dm, thr)
    if not has.any():
        return soft
    counts = np.bincount(lab[has], minlength=int(lab.max()) + 1)
    size = counts[lab]
    return np.minimum(soft, 1.0 / np.maximum(size, 1))


def echo_weights_gls(
    Dm: np.ndarray,
    has: np.ndarray,
    reg: float = 0.15,
    n_iter: int = 40,
) -> np.ndarray:
    """Box-constrained NN-GLS weights solving min_{w in [0,1]^M} 0.5 w^T Sigma_psd w - 1^T w."""
    w = np.zeros(len(Dm), dtype=float)
    active = np.where(has)[0]
    if len(active) == 0:
        return w
    if len(active) == 1:
        w[active[0]] = 1.0
        return w

    D_sub = Dm[np.ix_(active, active)].astype(float)
    S_raw = D_sub + np.eye(len(active), dtype=float)
    vals, vecs = np.linalg.eigh(S_raw)
    vals_clipped = np.clip(vals, reg, None)
    S_psd = (vecs * vals_clipped) @ vecs.T
    L = float(vals_clipped.max())
    x = 1.0 / (1.0 + D_sub.sum(axis=1))
    ones = np.ones(len(active), dtype=float)
    for _ in range(n_iter):
        grad = S_psd @ x - ones
        x = np.clip(x - grad / L, 0.0, 1.0)
    w[active] = x
    return w


def fuse(
    p: dict[str, Any],
    idx: Sequence[int] | np.ndarray,
    method: str,
    D: np.ndarray | None = None,
    r: np.ndarray | None = None,
    thr: float = 0.5,
    n_keep: int | None = None,
    reg: float = 0.15,
) -> dict[str, Any] | None:
    """Fuse claims over selected passage indices idx and return claim logits and k_eff."""
    idx_arr = np.asarray(idx, dtype=int)
    cid = p["cid"][idx_arr]
    has = cid >= 0
    if not has.any():
        return None

    present = np.unique(cid[has])
    K = max(2, len(present) + 1)
    pos = {int(c): j for j, c in enumerate(present)}

    r_base = r if r is not None else p["r"]
    r_i = np.asarray(r_base, dtype=float)[idx_arr]
    s = llr_vec(r_i, K)
    w = has.astype(float)
    z = np.zeros(len(present), dtype=float)
    k_hat = float(has.sum())

    if method == "top1":
        j = int(np.argmax(has))
        z[pos[int(cid[j])]] = 1.0
        k_hat = 1.0
    elif method == "majority":
        for i in np.where(has)[0]:
            z[pos[int(cid[i])]] += 1.0
    elif method == "nb":
        for i in np.where(has)[0]:
            z[pos[int(cid[i])]] += s[i]
    elif method == "mmr_nb":
        keep = n_keep or max(2, len(idx_arr) // 2)
        cos = p["F"][..., 0][np.ix_(idx_arr, idx_arr)]
        rel = p["rel"][idx_arr]
        sel = [int(np.argmax(rel))]
        while len(sel) < min(keep, len(idx_arr)):
            cand = [i for i in range(len(idx_arr)) if i not in sel]
            sc = [0.5 * float(rel[i]) - 0.5 * max(float(cos[i, j]) for j in sel) for i in cand]
            sel.append(cand[int(np.argmax(sc))])
        active_sel = [i for i in sel if has[i]]
        for i in active_sel:
            z[pos[int(cid[i])]] += s[i]
        k_hat = float(len(active_sel))
    else:
        D_src = D if D is not None else p["D"]
        Dm = D_src[np.ix_(idx_arr, idx_arr)].astype(float).copy()
        Dm *= np.outer(has, has)
        np.fill_diagonal(Dm, 0.0)

        if method == "dedup":
            lab = clusters(Dm, thr)
            n_clusters = 0
            for l in np.unique(lab[has]):
                mem = np.where((lab == l) & has)[0]
                maj = Counter(int(x) for x in cid[mem]).most_common(1)[0][0]
                z[pos[maj]] += float(llr_vec(np.array([r_i[mem].mean()]), K)[0])
                n_clusters += 1
            k_hat = float(n_clusters)
        elif method == "echo":
            w = np.where(has, echo_weights_soft(Dm), 0.0)
            for i in np.where(has)[0]:
                z[pos[int(cid[i])]] += w[i] * s[i]
            k_hat = float(w.sum())
        elif method == "echo_cap":
            w = np.where(has, echo_weights_cap(Dm, has, thr=thr), 0.0)
            for i in np.where(has)[0]:
                z[pos[int(cid[i])]] += w[i] * s[i]
            k_hat = float(w.sum())
        elif method == "echo_gls":
            w = echo_weights_gls(Dm, has, reg=reg)
            for i in np.where(has)[0]:
                z[pos[int(cid[i])]] += w[i] * s[i]
            k_hat = float(w.sum())
        else:
            raise ValueError(f"Unknown fusion method: {method}")

    ok = np.array([bool(p["claim_ok"][c]) for c in present], dtype=bool)
    return dict(z=z, ok=ok, cids=present, k_hat=k_hat, weights=w)


def fuse_named(name: str) -> tuple[str, bool]:
    mapping = {
        "Top-1": ("top1", False),
        "Majority": ("majority", False),
        "Naive-Bayes": ("nb", False),
        "MMR+NB": ("mmr_nb", False),
        "Hard-dedup+NB": ("dedup", False),
        "ECHO": ("echo", False),
        "ECHO-cap": ("echo_cap", False),
        "ECHO-GLS": ("echo_gls", False),
        "ECHO (oracle D)": ("echo", True),
        "ECHO-cap (oracle D)": ("echo_cap", True),
    }
    return mapping[name]


def collect(
    pools: Sequence[dict[str, Any]],
    name: str,
    k: int,
    thr: float = 0.5,
    r_override: Callable[[dict[str, Any]], np.ndarray] | None = None,
    Dkey: str = "D",
    reg: float = 0.15,
) -> list[dict[str, Any] | None]:
    method, oracle = fuse_named(name)
    out: list[dict[str, Any] | None] = []
    for p in pools:
        idx = np.arange(min(k, len(p["texts"])))
        D = p["Y"] if oracle else p.get(Dkey)
        r = r_override(p) if r_override is not None else None
        out.append(fuse(p, idx, method, D=D, r=r, thr=thr, reg=reg))
    return out


def eval_method(
    pv: Sequence[dict[str, Any]],
    pt: Sequence[dict[str, Any]],
    name: str,
    k: int,
    **kw: Any,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    T = fit_T(collect(pv, name, k, **kw))
    coll = collect(pt, name, k, **kw)
    conf, cor = conf_correct(coll, T)
    m = metrics_from(conf, cor)
    m["T"] = T
    kh = np.array([e["k_hat"] if e else np.nan for e in coll], dtype=float)
    kt = np.array(
        [len(set(p["origin"][:k][p["cid"][:k] >= 0])) for p in pt],
        dtype=float,
    )
    m["keff_MAE"] = float(np.nanmean(np.abs(kh - kt)))
    return m, conf, cor
