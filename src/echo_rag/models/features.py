"""Pairwise passage dependence features."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from echo_rag.utils.text import longest_common_word_span, minhash_signature, shingles

FEAT_NAMES: list[str] = [
    "cos",
    "jaccard",
    "contain",
    "minhash",
    "lcs_span",
    "same_domain",
    "same_claim",
    "len_ratio",
    "both_claim",
]

FEAT_GROUPS: dict[str, list[int]] = {
    "embedding": [0],
    "lexical": [1, 2, 3, 4],
    "meta": [5, 6, 7, 8],
    "emb+lex": [0, 1, 2, 3, 4],
    "no_claim": [0, 1, 2, 3, 4, 5, 7],
    "all": list(range(len(FEAT_NAMES))),
}


def pair_features(
    texts: Sequence[str],
    E: np.ndarray,
    dom: Sequence[str],
    cid: np.ndarray,
) -> np.ndarray:
    """Compute symmetric (M, M, 9) pairwise feature tensor for candidate passages."""
    M = len(texts)
    n_feat = len(FEAT_NAMES)
    F = np.zeros((M, M, n_feat), dtype=np.float32)
    if M == 0:
        return F

    sh = [shingles(t, n=3) for t in texts]
    mh = [minhash_signature(s, num_perm=64) for s in sh]
    ln = np.array([max(1, len(t.split())) for t in texts], dtype=float)

    if E.shape[0] == M and E.shape[1] > 0:
        F[..., 0] = np.clip(E @ E.T, -1.0, 1.0)

    for i in range(M):
        for j in range(i + 1, M):
            a, b = sh[i], sh[j]
            inter = len(a & b)
            F[i, j, 1] = inter / max(1, len(a | b))
            F[i, j, 2] = inter / max(1, min(len(a), len(b)))
            F[i, j, 3] = float(np.mean(mh[i] == mh[j]))
            F[i, j, 4] = longest_common_word_span(texts[i], texts[j])
            F[i, j, 5] = float(dom[i] == dom[j])
            F[i, j, 6] = float(cid[i] >= 0 and cid[i] == cid[j])
            F[i, j, 7] = float(min(ln[i], ln[j]) / max(ln[i], ln[j]))
            F[i, j, 8] = float(cid[i] >= 0 and cid[j] >= 0)
            F[j, i] = F[i, j]
    return F
