"""Pairwise passage dependence features (v2: 17 surface, structural, entity, rare-detail, and claim features)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from echo_rag.utils.text import (
    entity_novelty_pair,
    extract_entities,
    extract_numbers,
    extract_quotes,
    has_wire_cue,
    longest_common_word_span,
    masked_skeleton_shingles,
    minhash_signature,
    rare_token_overlap_matrix,
    shingles,
    tfidf_cosine_matrix,
)

FEAT_NAMES: list[str] = [
    "cos",             # 0: dense embedding cosine
    "jaccard",         # 1: 3-word shingle Jaccard
    "contain",         # 2: 3-word shingle containment
    "minhash",         # 3: 64-perm MinHash Jaccard estimate
    "lcs_span",        # 4: longest contiguous common word span
    "same_domain",     # 5: domain equality
    "same_claim",      # 6: canonical extracted claim equality
    "len_ratio",       # 7: min/max word-length ratio
    "both_claim",      # 8: both passages yield an extracted claim
    "tfidf_cos",       # 9: IDF-weighted 1-2 gram TF-IDF cosine
    "skeleton_jac",    # 10: masked writing-skeleton 4-gram Jaccard (Zhou et al., EMNLP 2026)
    "ent_jac",         # 11: named entity + number Jaccard
    "ent_novelty",     # 12: min directional entity novelty (Metales et al., 2026; low = copy)
    "num_jac",         # 13: shared numeric value / year Jaccard
    "rare_tok_idf",    # 14: rare-token IDF-weighted overlap (Dong et al., 2009 proxy)
    "quote_jac",       # 15: quoted-span overlap
    "wire_cue_both",   # 16: both carry wire/syndication/press-release attribution markers
]

FEAT_GROUPS: dict[str, list[int]] = {
    "embedding": [0],
    "lexical": [1, 2, 3, 4, 9],
    "structural": [10],
    "entity_detail": [11, 12, 13, 14, 15],
    "meta": [5, 6, 7, 8, 16],
    "v1_9feat": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    "emb+lex": [0, 1, 2, 3, 4, 9],
    "no_claim": [0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16],
    "no_domain": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    "no_skeleton": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16],
    "no_entity": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16],
    "content_transfer": [0, 1, 2, 3, 4, 7, 9, 10, 11, 12, 13, 14, 15],
    "all": list(range(len(FEAT_NAMES))),
}


def pair_features(
    texts: Sequence[str],
    E: np.ndarray,
    dom: Sequence[str],
    cid: np.ndarray,
) -> np.ndarray:
    """Compute symmetric (M, M, 17) pairwise feature tensor for candidate passages."""
    M = len(texts)
    n_feat = len(FEAT_NAMES)
    F = np.zeros((M, M, n_feat), dtype=np.float32)
    if M == 0:
        return F

    sh = [shingles(t, n=3) for t in texts]
    mh = [minhash_signature(s, num_perm=64) for s in sh]
    sk = [masked_skeleton_shingles(t, n=4) for t in texts]
    ents = [extract_entities(t) for t in texts]
    nums = [extract_numbers(t) for t in texts]
    quotes = [extract_quotes(t) for t in texts]
    wires = [has_wire_cue(t) for t in texts]
    ln = np.array([max(1, len(t.split())) for t in texts], dtype=float)

    if E.shape[0] == M and E.shape[1] > 0:
        F[..., 0] = np.clip(E @ E.T, -1.0, 1.0)
    F[..., 9] = tfidf_cosine_matrix(texts)
    F[..., 14] = rare_token_overlap_matrix(texts)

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

            ska, skb = sk[i], sk[j]
            F[i, j, 10] = float(len(ska & skb)) / max(1, len(ska | skb)) if (ska or skb) else 0.0

            ea, eb = ents[i], ents[j]
            F[i, j, 11] = float(len(ea & eb)) / max(1, len(ea | eb)) if (ea or eb) else 0.0
            F[i, j, 12] = entity_novelty_pair(ea, eb)

            na, nb = nums[i], nums[j]
            F[i, j, 13] = float(len(na & nb)) / max(1, len(na | nb)) if (na or nb) else 0.0

            qa, qb = quotes[i], quotes[j]
            F[i, j, 15] = float(len(qa & qb)) / max(1, len(qa | qb)) if (qa or qb) else 0.0

            F[i, j, 16] = float(wires[i] and wires[j])

            F[j, i, :] = F[i, j, :]
    np.fill_diagonal(F[..., 12], 0.0)
    return F
