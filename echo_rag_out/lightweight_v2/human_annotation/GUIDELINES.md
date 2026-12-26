# NatProv-Human200 Blind Annotation Guidelines

## Task
Given two news excerpts (A and B) from **different** outlet domains published near the same date, judge whether their core factual reporting derives from the **same underlying source/origin** (copy, wire reprint, press-release rewrite, paraphrase) or represents **independent reporting** (even if they agree on the same event/fact!).

## Labels (`human_label`)
- `1` = **Dependent / Same Origin**: verbatim or near-verbatim reprint, wire-service syndication, lightly edited/reordered copy, press-release rewrite, or paraphrase of the same original article (no new independent reporting).
- `0` = **Independent Origins**: independently written reports by different reporters/newsrooms covering the same event — **including when both state the exact same fact** (these agreeing independent pairs are critical hard negatives!).
- `0.5` = **Partially Dependent**: shares a copied block/wire core or press-release quote, but adds substantial independent reporting, interviews, or original verification.
- `U` = **Ambiguous / Insufficient Evidence**: cannot tell from the excerpts alone.

## Columns to Fill
- `human_label`: `0`, `0.5`, `1`, or `U`
- `confidence_1to3`: `1` (low), `2` (medium), `3` (high)
- `same_claim_yes_no`: `yes` or `no` (do both assert the same central factual claim?)
- `rationale`: short phrase explaining the judgment (e.g., "identical phrasing in lead", "different witnesses interviewed", "shared rare figure with distinct framing").

## Important Rules
- Do **NOT** open `SEALED_STRATUM_KEY_DO_NOT_OPEN_BEFORE_LABELING.csv` before both annotators finish.
- Two annotators should label independently, then run `python compute_iaa.py annotator1.csv annotator2.csv` to compute Cohen's kappa, Krippendorff's alpha, and generate an adjudication sheet for disagreements.
