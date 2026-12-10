"""Run theoretical Monte Carlo checks and the EchoSim simulation suite."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from echo_rag.data.echosim import run_echosim_suite
from echo_rag.theory.verification import verify_proposition_1_mc, verify_proposition_2_flip


def main() -> None:
    print("=== Proposition 1: Equicorrelated ESS Monte Carlo Check ===")
    p1 = verify_proposition_1_mc()
    print(p1.round(4).to_string(index=False))

    print("\n=== Proposition 2: Naive vs Echo-Aware Flip Threshold ===")
    p2 = verify_proposition_2_flip()
    print(p2.round(3).to_string(index=False))

    print("\n=== EchoSim Controlled Benchmark (N_test=5000) ===")
    sim = run_echosim_suite()
    print(f"Dependence AUC: {sim['dep_auc']:.4f}")
    print(f"k_eff stats: {sim['keff_stats']}")
    print(sim["main_table"].round(3).to_string())


if __name__ == "__main__":
    main()
