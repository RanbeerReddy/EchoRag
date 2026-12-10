# Paper Roadmap & Senior Reviewer Defense Matrix

## Target Contributions
- **C1 (Formalism & Theory):** Formalization of *echo contamination* in RAG via latent origin equivalence $o(i)=o(j)$, Kish effective witnesses $k_{\mathrm{eff}}$, echo-flip threshold (Prop. 2), cluster-cap bound (Prop. 3), and submodular DPP independence gain.
- **C2 (Dependence-Aware Fusion):** Claim-aware pairwise dependence estimation ($D_{ij}$) paired with Soft (`ECHO`), Cluster-Capped (`ECHO-cap`), and Precision (`ECHO-GLS`) weighting.
- **C3 (Calibration, Abstention & Echo-Digest):** Calibrated posteriors for selective QA (AURC / ECE) plus an echo-aware evidence digest that isolates computed independence from instruction prompting (`vanilla_warn` ablation).
- **C4 (Independence-Seeking Retrieval):** `ECHO-IR` and submodular log-det `ECHO-DPP` re-retrieval under a fixed passage budget.
- **C5 (EchoBench + Natural Audit):** Reproducible echo-injection benchmark over real TriviaQA web passages (in-dist, held-out LLM paraphrase, adaptive adversarial evasion, benign-echo stress test) + unperturbed natural-echo audit.

## Anticipated Reviewer Objections & Built-in Defenses

| Reviewer Question | Built-in Experiment / Code Defense |
|---|---|
| *"Can't the dependence model distinguish echoes from independent sources that agree on the same answer?"* | `evaluate_dependence_pairs()` explicitly logs `AUC_same_claim`, `AP_same_claim`, and `FPR_same_claim` (agreeing pairs only), plus E6 ablates `no_claim` vs `all` features. |
| *"Does soft weighting beat hard dedup, or is it just dedup?"* | E1/E5/E6 evaluate `Hard-dedup+NB`, `ECHO` (soft), `ECHO-cap`, and `ECHO-GLS`, plus E6 **benign-echo** stress test (echoing the *correct* answer) and calibration/AURC metrics. |
| *"Why does oracle ECHO still fail under strong echo?"* | Ceiling diagnostic shows echoes crowd independent truth out of top-$k$. E7 (`ECHO-IR` & `ECHO-DPP`) directly addresses this under fixed budget $B$. |
| *"In E8, does the LLM improve just because you told it 'passages are not independent', not because of ECHO?"* | E8 includes `vanilla_warn` (exact same anti-echo warning on raw passages without clustering/digest) alongside `vanilla`, `dedup`, and `echo`. |
| *"What about natural web echoes without synthetic injection?"* | E10 (`natural_audit.py`) evaluates unperturbed TriviaQA web contexts stratified by natural $\hat k_{\mathrm{eff}} / k$. |
| *"What about an adaptive attacker using heavy paraphrase?"* | E5 tests both held-out transforms (LLM paraphrase + heavy composition) and `t_adversarial` lexical-evasion transforms. |
| *"Is `RelModel` leaking answer info across passages of the same question?"* | `RelModel.fit()` strictly splits natural training rows by `qid` before estimating domain priors and fitting logistic calibration. |
