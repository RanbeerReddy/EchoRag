"""Tests for theoretical Propositions 1 and 2."""

import numpy as np

from echo_rag.theory.verification import verify_proposition_1_mc, verify_proposition_2_flip


def test_proposition_1_equicorrelated_ess():
    df = verify_proposition_1_mc(n=8, trials=50_000, rhos=(0.0, 0.5, 1.0), seed=42)
    for _, row in df.iterrows():
        assert np.isclose(row["n_eff_formula"], row["sum_ECHO_weights"], atol=1e-9)
        assert np.isclose(row["n_eff_formula"], row["sum_GLS_weights"], atol=1e-4)
        assert abs(row["n_eff_MC"] - row["n_eff_formula"]) < 0.25


def test_proposition_2_flip_threshold():
    df = verify_proposition_2_flip(r_wrong=0.65, r_good=0.70, m_good=3, K=5, max_copies=10)
    # At c=1..3, naive shouldn't flip yet; at c>=4 naive flips while echo-aware never flips.
    assert not df.loc[df["copies"] == 1, "naive_picks_wrong"].iloc[0]
    assert df.loc[df["copies"] == 8, "naive_picks_wrong"].iloc[0]
    assert not df["echo_picks_wrong"].any()
