# Pre-Registered Experimental Protocol (`ECHO-RAG` v2)

**Status:** Pre-registered on branch `research/rigorous-echo-rag` **before** running any new confirmatory experiments.  
**Date:** 2026-12-26  
**Working title:** *ECHO-RAG: Learning Source Dependence from Synthetic Copies for Reliable Retrieval-Augmented Generation*

> **Notice on prior artifacts:** All existing results in `echo_rag_out/laptop/`, `echo_rag_out/smoke/`, and `echo_rag_out/smoke_mock/` are classified as **exploratory**. They contain known methodological defects documented in §1 and are preserved unmodified for full transparency.

---

## 1. Known Defects in Exploratory v1 (to Resolve Before Confirmatory Runs)

1. **`clean` condition contamination:** `build_pool()` injected Poisson `benign_copy` passages (`bg_copy_rate=0.5`) even when `c=None`. Fixed so `c=None` (`clean`) contains **zero** synthetic copies (strictly natural retrieved passages).
2. **Pseudoreplicated bootstrap:** `runner.py` concatenated binary outcomes across 3 seeds (`n = 3 × 240`) and fed them to `paired_bootstrap()` as independent samples. Fixed via **question-level (and event-level) cluster bootstrap** that aggregates/resamples all seeds of a given `qid` together as a single independent unit.
3. **Missing multiple-comparison correction:** Added **Holm–Bonferroni** step-down adjustment across pre-registered comparison families.
4. **Circular natural-echo audit (`E10`):** `natural_audit.py` stratified clean questions using the model's *own* `D` (`eff_ratio < 0.8`). Replaced by a **text-orthogonal metadata-labeled natural provenance benchmark (`NatProv-Bench`)** plus a **200-pair blind human-annotation package** (silver vs. gold strictly separated; zero fabricated human labels).
5. **Missing LLM-paraphrase echoes:** `configs/laptop.yaml` set `llm_copies: 0`, so `store_hf_para.pkl` was empty (`0.00 MB`). Fixed by adding real LLM paraphrase, summarization, template-rewrite, backtranslation-style / multi-hop chain-copy, and partial-copy operators.
6. **Untuned / missing baselines:** Thresholds (`cluster_thr=0.5`, MMR `lam`, etc.) were fixed rather than validation-tuned, and key baselines (`Exact-dedup`, `TF-IDF-dedup`, `MinHash-dedup`, `Embed-dedup`, `Masked-Skeleton` [EMNLP 2026], `Entity-Novelty` [arXiv:2611.09203], `Rahadi-MC` [Zenodo 21923648], `BasisDPP-RAG` [OpenReview]) were absent. Fixed so every baseline receives fair **validation-only** hyperparameter tuning under identical pools, retrievers, and budgets.
7. **Weak generator (`Qwen2.5-0.5B-Instruct`):** Upgraded local evaluation to test stronger open-weight models fitting 4 GB VRAM (4-bit/FP16 when feasible) and added multi-scale generators (`1.5B`, `3B`, `7B/8B`) in the Colab A100/T4 notebook.
8. **Incorrect Dong et al. (2009) citation & uncredited prior work:** `paper/references.bib` cited `PVLDB 2(1):562–573` (*Dynamic World*) instead of `550–561` (*Integrating Conflicting Data: The Role of Source Dependence*). Both are now cited accurately alongside Rahadi (2026), Gao et al. (`2612.15557`), Metales et al. (`2611.09203`), Zhou et al. (`2026.emnlp-main.509`), Liu et al. (`2609.08698`), Wang et al. (`2609.17695`, GraphEcho), BasisDPP-RAG, Naphade (`2601.06189`), Schuster et al. (`2026.acl-long.1357`), ConflictRAG (`2605.17301`), MADAM-RAG (`2504.13079`), and DRAGged into Conflicts (`2506.08500`).
9. **Unsupported claims in v1 manuscript/README:** All prose claims are tied directly to regenerated CSV artifacts.

---

## 2. Novelty Boundaries (What We Do vs. Do Not Claim)

- **Established by prior work (NOT claimed as original):**
  - Latent provenance DAGs, Effective Independent Evidence Count (`EIEC`), Confidence Inflation Gap (`CIG`), metric blindness, controlled intervention benchmark design, and copy-cluster-discounted aggregation blueprints — **Rahadi (2026)** position paper (`DOI: 10.5281/zenodo.21923648`, no empirical experiments) building on **Dong, Berti-Équille & Srivastava (2009)**.
  - LLM over-counting of repeated/copied records and structural "state once" fixes — **Gao et al. (2026, `2612.15557`)**, **Liu et al. (2026, `2609.08698`)**, **Naphade (2026, `2601.06189`)**, **Schuster et al. (2026)**, **Wang et al. (2026, GraphEcho `2609.17695`)**.
  - News duplication prevalence, entity-novelty rewrite detection, and masked-skeleton structural provenance gates — **Metales et al. (2026, `2611.09203`)** and **Zhou et al. (2026, `2026.emnlp-main.509`)**.
- **Our specific, testable contributions:**
  1. **Synthetic-to-natural empirical transfer study** across text-orthogonal naturally syndicated/wire/press-release pairs and agreeing independent hard negatives, with an auditable silver-standard corpus (`NatProv-Bench`) plus a ready-to-label 200-pair blind human-annotation kit.
  2. **Marginalized Provenance Fusion (`ECHO-MPF`)** — uncertainty-aware Bayesian model averaging over calibrated latent dependence graphs $G \sim q(\cdot \mid \mathbf{D})$, directly addressing the Jensen overconfidence gap of point-estimate/plug-in aggregation (`Rahadi-MC`, `Hard-dedup`, `Kish ECHO`) when provenance is ambiguous — paired with exact theoretical analysis (ambiguity attenuation, smooth independent-corroboration preservation under false-positive edge error $\alpha$, equicorrelated equivalence, and complexity bounds).
  3. **Query-conditioned & provenance-rich feature fusion** — extending lexical/MinHash/embedding/claim features with entity-novelty, numerical/rare-token agreement, masked-skeleton Jaccard, attribution/wire markers, and learned uncertainty calibration.
  4. **Fair, de-confounded benchmark & matched comparison** — truly clean control, multi-operator derivation shift (including real LLM paraphrases, cross-model transfer, summarization, multi-generation chain copying, partial copying, benign echoes, distractors), sparse (BM25) + dense retrieval, validation-only threshold tuning, matched-`D` continuous vs. discrete comparison, and multi-generator RAG evaluation.

---

## 3. Research Questions & Falsifiable Hypotheses

- **RQ1 (Synthetic-to-Natural Transfer):** Trained solely on synthetic copy derivations, does `DepModel` achieve higher `AUROC`/`AUPRC` (especially on agreeing same-claim / same-event hard negatives) on natural copied-vs-independent pairs than MinHash, TF-IDF, embedding cosine, masked-skeleton, and entity-novelty heuristics?
- **RQ2 (Continuous & Uncertainty-Aware vs. Discrete Aggregation):** Using the *exact same* learned `D`, pools, and validation-tuned hyperparameters, do `ECHO-GLS` and `ECHO-MPF` improve Accuracy, `AURC`, `ECE`, `Brier`, `NLL`, and `CIG` over `Hard-dedup+NB` and `Rahadi-MC+NB` under echo contamination?
- **RQ3 (Clean & Independent-Corroboration Preservation):** Under truly `clean` retrieval (`bg_copy_rate=0` for `c=None`) and under independent agreeing / benign viral evidence, do `ECHO-GLS`/`ECHO-MPF` preserve accuracy (no material drop vs. `Naive-Bayes`) and maintain lower false-merge rates than lexical/embedding dedup?
- **RQ4 (Distribution Shift & Multi-Operator Generalization):** How strongly do detector metrics and downstream fusion degrade under unseen derivation operators (LLM paraphrase from a different model family, summarization, multi-gen chain copy, partial copy, adversarial lexical evasion)?
- **RQ5 (End-to-End Generator RAG):** Under matched pools and budgets with stronger generators than `Qwen2.5-0.5B-Instruct`, does ECHO clustering / `ECHO-MPF` evidence digest outperform `vanilla`, `vanilla_warn`, `Exact-dedup`, `MinHash-dedup`, and `Embed-dedup` on answer correctness and echo-follow rate?
- **RQ6 (Retrieval & Efficiency):** How does sparse (`BM25`) vs. dense (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`) retrieval alter copy-cluster crowding, and what are the latency, RAM, VRAM, and scaling costs of each method?

---

## 4. Datasets, Splits, and Leakage Prevention

| Split / Dataset | Role | Size (local / Colab) | Overlap Rule |
|---|---|---|---|
| `TriviaQA rc.web` val `[0:3000]` | **Exploratory archive** (`echo_rag_out/laptop/`) | 600 usable | Preserved untouched; **excluded** from confirmatory test. |
| `TriviaQA rc.web` val `[3000:]` | **Confirmatory EchoBench v2** (`train/val/test` 40/20/40%) | 600 usable local / 1,500 Colab | Strictly disjoint `qid`, `question`, and `wrong_bank` across `train`/`val`/`test` and disjoint from exploratory `[0:3000]`. |
| `RAMDocs` (`HanNight/RAMDocs`, MIT) | **Cross-dataset conflicting-evidence eval** | Available split | Zero tuning on test; separate external benchmark (if schema accessible). |
| `HotpotQA` (`distractor`, validation) | **Multi-hop cross-dataset stress test** | 300 local / 800 Colab | Disjoint `qid` and supporting titles from TriviaQA. |
| `NatProv-Bench` (public news / web silver) | **Natural provenance transfer** (text-orthogonal metadata labels) | All usable event clusters (target ≥ 500 pairs) | Split by `event_id` and root source domain; zero event/document overlap. |
| `NatProv-Human200` (annotation kit) | **200-pair blind human-annotation package** | 200 stratified pairs | Exported unlabelled for independent human annotation; **never fabricated**. |

- **Exclusion criteria:** Questions with `< 3` distinct retrieved documents, empty normalized answer aliases, or `< 2` answer-bearing documents (for echo-injection eligibility) are dropped deterministically *before* splitting.
- **Wrong-answer bank isolation:** `wrong_bank` for `train` draws only from `train` gold answers; `val` from `val` (or disjoint pool); `test` from `test` — preventing target-answer vocabulary leakage.

---

## 5. Evaluation Units, Metrics, and Hyperparameter Tuning

- **Independent evaluation unit:** `qid` for QA/RAG tasks; `event_id` (cluster) for `NatProv-Bench`. Repeated random seeds for the same `qid` are **averaged per `qid` prior to resampling** (never treated as independent observations).
- **Hyperparameter tuning:** Grid/Bayesian tuning of every method's threshold/regularization (`cluster_thr`, `minhash_thr`, `tfidf_thr`, `embed_thr`, `skeleton_thr`, `entity_novelty_thr`, `mmr_lam`, `gls_reg`, `mpf_samples`, `temp T`, `abstention_tau`) is performed **strictly on `val`**, optimizing:
  - Detector thresholds: `F1` on `val` pairs (with `val` hard negatives).
  - Fusion hyperparameters: `NLL`/`AURC` on `val` (`c=8` or pooled `val` conditions).
  - Temperature `T`: validation BCE/NLL on `val` separately for each method and condition.
  - All hyperparameters are frozen and logged to `config_frozen.json` before evaluating `test`.
- **Primary metrics:**
  - Dependence detection: `AUROC`, `AUPRC`, `AUROC_same_claim`, `AUPRC_same_claim`, `F1`, `FPR_same_claim` (false-merge rate), `FNR` (false-split rate), `ECE_det` (probability calibration), `Brier_det`.
  - Retrieval: `Recall@k`, `Precision@k`, `MRR`, `nDCG@k`, `Distinct-Origin Coverage`, `EIEC@k`.
  - QA / Fusion: `Accuracy`, `Exact Match`, `Token-F1`, `Answer Correctness`, `Echo-Follow Rate`, `Abstention Rate`.
  - Reliability: `ECE`, `Brier`, `NLL`, `AURC`, `acc@80%`, `acc@50%`, `CIG` (Confidence Inflation Gap: `mean[conf(D_q) - conf(D_q_collapsed)]`), `EIEC MAE` (`|k_hat - k_true|`).
  - Efficiency: wall-clock latency (`ms/query`), peak RAM, peak VRAM, throughput (`q/s`), token consumption.

---

## 6. Pre-Registered Primary Statistical Comparisons (Holm–Bonferroni Family)

For each confirmatory dataset, we run paired two-sided **question-level cluster bootstrap** (`B = 5000` resamples, seed `2026`), paired Wilcoxon signed-rank test (for continuous metrics like `AURC`/`Brier`/`CIG`), McNemar exact test (for single-seed binary paired outcomes), Cohen's $d_z$ effect size, and **Holm–Bonferroni** correction (`p_holm`) across the primary family ($m = 6$):

1. `ECHO-GLS` vs. `Hard-dedup+NB` (matched `D`) — **Accuracy** at `c=8`.
2. `ECHO-MPF` vs. `Hard-dedup+NB` (matched `D`) — **AURC** at `c=8`.
3. `ECHO-MPF` vs. `Rahadi-MC+NB` (matched `D`) — **AURC** at `c=8`.
4. `ECHO-MPF` (or frozen `val`-selected best continuous ECHO variant) vs. **best non-learned dedup baseline** (`Exact`/`TF-IDF`/`MinHash`/`Embed`/`Masked-Skeleton`/`Entity-Novelty`, chosen on `val` only) — **Accuracy** at `c=8`.
5. Frozen ECHO variant vs. `Naive-Bayes` — **`clean` Accuracy** (testing no clean regression).
6. Learned `DepModel` vs. best heuristic baseline (chosen on `val` only) — **`same_claim` / `same_event` AUROC** on `NatProv-Bench`.

**Reporting commitment:** Negative, null, and unfavorable results will be reported verbatim alongside positive results. If simple dedup (`Exact`, `MinHash`, `Embed`, `Hard-dedup+NB`, or `Masked-Skeleton`) outperforms continuous or learned estimators, that finding will be stated plainly as the primary conclusion.

---

## 7. Power / Sensitivity Analysis

With $N_{\mathrm{test}} = 240$ independent questions (local profile), McNemar/paired binary tests at $\alpha = 0.05$ (two-sided), power $= 0.80$, assuming discordant fraction $p_d \approx 0.12$, yield a minimum detectable accuracy difference of $\approx 5.6$ percentage points (uncorrected) or $\approx 6.9$ pp (Holm $\alpha/6$); at $N_{\mathrm{test}} = 600$ (Colab profile), MDE drops to $\approx 3.5$ pp ($\approx 4.3$ pp Holm). Power curves will be computed and saved automatically from actual observed discordant fractions.
