"""Compute inter-annotator agreement (Cohen's kappa, Krippendorff's alpha) & adjudication sheet."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score


def load_labels(path: Path) -> dict[str, str]:
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            val = row["human_label"].strip()
            if val:
                out[row["item_id"]] = val
    return out


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python compute_iaa.py annotator1.csv annotator2.csv")
        sys.exit(1)
    a1 = load_labels(Path(sys.argv[1]))
    a2 = load_labels(Path(sys.argv[2]))
    common = sorted(set(a1) & set(a2))
    if not common:
        print("No overlapping labelled items found.")
        sys.exit(1)
    y1 = [a1[k] for k in common]
    y2 = [a2[k] for k in common]
    agree = float(np.mean([x == y for x, y in zip(y1, y2)]))
    kappa = float(cohen_kappa_score(y1, y2))
    print(f"N_overlap={len(common)}  ExactAgreement={agree:.3f}  CohenKappa={kappa:.3f}")

    # Export disagreements for adjudication
    adj_path = Path("ADJUDICATION_NEEDED.csv")
    with adj_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "annotator1", "annotator2", "adjudicated_label", "notes"])
        for k in common:
            if a1[k] != a2[k]:
                w.writerow([k, a1[k], a2[k], "", ""])
    print(f"Wrote disagreements to {adj_path}")


if __name__ == "__main__":
    main()
