"""Tests for claim canonicalization, pairwise features, and learned models."""

import numpy as np

from echo_rag.models.dependence import DepModel, attach_D, evaluate_dependence_pairs
from echo_rag.models.features import FEAT_GROUPS, FEAT_NAMES, pair_features
from echo_rag.models.reliability import RelModel
from echo_rag.utils.text import canon_claims, same_claim_str


def test_same_claim_str_guards():
    assert same_claim_str("New York", "New York City")
    assert same_claim_str("Albert Einstein", "Einstein Albert")
    assert not same_claim_str("May", "May 1994")
    assert not same_claim_str("10", "10 million dollars")
    ids, surf, _ = canon_claims(["Paris", "the Paris", "Berlin", ""])
    assert list(ids) == [0, 0, 1, -1]
    assert len(surf) == 2


def test_pair_features_symmetry_and_shape():
    texts = [
        "In the archive the value of Zorvak was recorded as Alpha.",
        "Breaking: In the archive the value of Zorvak was recorded as Alpha. Click here.",
        "Completely unrelated scientific observation about marine biology.",
    ]
    E = np.array([[1.0, 0.0], [0.95, 0.1], [0.0, 1.0]], dtype=np.float32)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    F = pair_features(texts, E, ["a.com", "b.com", "a.com"], np.array([0, 0, 1]))
    assert F.shape == (3, 3, len(FEAT_NAMES))
    assert np.allclose(F, np.transpose(F, (1, 0, 2)))
    assert F[0, 1, 4] > F[0, 2, 4]  # lcs_span higher for echo pair
    assert F[0, 1, 6] == 1.0        # same_claim


def test_dep_and_rel_models_fit_and_predict():
    rng = np.random.default_rng(11)
    pools = []
    for qid in range(12):
        M = 5
        E = rng.normal(size=(M, 8)).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        texts = [
            "The primary value of entity X was recorded as Alpha in 1999.",
            "Breaking: The primary value of entity X was recorded as Alpha in 1999.",
            "Independent observers found entity X was recorded as Beta in 2001.",
            "Another source says entity X was recorded as Alpha in 2002.",
            "Unrelated document without claim.",
        ]
        doms = ["a.com", "agg1.net", "b.com", "c.com", "d.com"]
        cid = np.array([0, 0, 1, 0, -1])
        origin = np.array([0, 0, 1, 2, 3])
        F = pair_features(texts, E, doms, cid)
        Y = (origin[:, None] == origin[None, :]).astype(np.float32)
        pools.append(
            dict(
                qid=f"q{qid}",
                texts=texts,
                domain=doms,
                kind=["natural", "cf_copy", "natural", "natural", "natural"],
                cid=cid,
                claim_ok=np.array([True, False]),
                conf=np.array([0.9, 0.85, 0.6, 0.85, 0.1]),
                F=F,
                Y=Y,
            )
        )

    for kind in ("logreg", "gbdt", "mlp"):
        dm = DepModel(FEAT_GROUPS["all"], kind=kind).fit(pools)
        attach_D(pools, dm)
        D = pools[0]["D"]
        assert D.shape == (5, 5)
        assert np.allclose(np.diag(D), 0.0)
        assert np.allclose(D, D.T)
        ev = evaluate_dependence_pairs(pools)
        assert 0.0 <= ev["AUC"] <= 1.0

    rm = RelModel(use_domain=True).fit(pools)
    preds = rm.predict(pools[0])
    assert preds.shape == (5,)
    assert np.all((preds > 0.0) & (preds < 1.0))
