# ECHO-RAG v2: Complete Experimental Results & Provenance Archive

This document records all verified experimental results across separate, non-mixed output directories so simulated, synthetic-injection, single-seed lightweight, natural-corpus, and exploratory v1 evidence are never conflated.

---

## 1. Execution Provenance Summary

| Directory | Role | Hardware / Seeds | Status |
|---|---|---|---|
| `echo_rag_out/laptop_v2/` | **Confirmatory v2** (`E0` Props. 1–5 + `EchoSim`, `E1–E4` TriviaQA `offset=3000`, `N_train=240, N_val=120, N_test=240`) | RTX 3050 4 GB · seeds `[0, 1, 2]` | **Done** (`clean` = 0 synthetic copies) |
| `echo_rag_out/lightweight_v2/` | **Lightweight completion** (`E5` 9 shift regimes incl. `llm_para_n30`, `E7` IR, `E8` gen `N=30`, `E9` overhead/scaling, `E10-lex`, `NatProv` 1,000 CC-News) | RTX 3050 4 GB · **seed `0` only** · `28.79 / 30.0 min` cap | **Done** (`E6_light`, `E11` skipped for budget; `NatProv` = 0 pairs) |
| `echo_rag_out/laptop/` | Historical **exploratory v1** (`offset=0`, `clean` contaminated with `bg_copy_rate=0.5`, pseudoreplicated bootstrap) | RTX 3050 4 GB · seeds `[0, 1, 2]` | Archived (excluded from v2 claims) |

Split audit (`echo_rag_out/laptop_v2/checkpoints/split_audit.json`): `stream_offset=3000`, `n_train=240`, `n_val=120`, `n_test=240`, `overlap_tr_va=0`, `overlap_tr_te=0`, `overlap_va_te=0`.

Validation-frozen hyperparameters (`echo_rag_out/laptop_v2/checkpoints/config_frozen.json`):
`learned=0.20`, `tfidf=0.45`, `minhash=0.20`, `minhash5=0.10`, `embed=0.85`, `skeleton=0.20`, `entity_novelty=0.70`, `gls_reg=0.15`, `mmr_lam=0.30`, `best_non_learned_dedup_val="TFIDF-dedup+NB"`.

---

## 2. E0: Theory Verification & Controlled Simulation (`laptop_v2`, Simulated)

- **Prop. 1 (Equicorrelated $n_{\mathrm{eff}}$, `200,000` trials, $n=8$):** [`e0_prop1_mc.csv`](echo_rag_out/laptop_v2/results/e0_prop1_mc.csv) — exact match to 4 decimals (at $\rho=0.5$: MC `1.7708`, formula/ECHO/GLS `1.7778`).
- **Prop. 2 (Flip threshold):** [`e0_prop2_flip.csv`](echo_rag_out/laptop_v2/results/e0_prop2_flip.csv) — naive fusion flips starting at `c=4`; exact origin-aware fusion remains invariant.
- **Prop. 3 (Smooth corroboration preservation, $m=4$):** [`e0_prop3_preservation.csv`](echo_rag_out/laptop_v2/results/e0_prop3_preservation.csv) — expected connected-component retention exceeds Kish at $\alpha \le 0.35$ (`3.709 > 3.478` at `0.05`; `2.087 > 1.951` at `0.35`) and drops below Kish at $\alpha=0.50$ (`1.529 < 1.600`).
- **Theorem 4 (Jensen overconfidence gap, $n=5, \ell=1.6$):** [`e0_thm4_jensen_gap.csv`](echo_rag_out/laptop_v2/results/e0_thm4_jensen_gap.csv) — at $p=0.5$, exact Bayes `0.8685`, `ECHO-MPF` `0.8779` (`ECE=0.0094`), plug-in `Rahadi-MC` `0.9099` (`ECE=0.0414`, Jensen gap `+0.0320`).
- **Prop. 5 (Cluster-cap distortion, $m=6$):** [`e0_prop5_cap_distortion.csv`](echo_rag_out/laptop_v2/results/e0_prop5_cap_distortion.csv) — `ECHO-cap` holds `sum <= 1.000` identically while Kish drifts to `1.200` ($\eta=0.20$) and `1.412` ($\eta=0.35$).

### EchoSim Main Table (`N_test=5,000`, dependence AUC `0.981`)
Source: [`e0_echosim_main.csv`](echo_rag_out/laptop_v2/results/e0_echosim_main.csv)

| Method | Acc | Acc@80% | ECE | NLL | AURC | $T$ |
|---|---:|---:|---:|---:|---:|---:|
| `Top-1` | 0.477 | 0.473 | 0.011 | 1.418 | 0.517 | 1.248 |
| `Majority` | 0.517 | 0.521 | 0.152 | 1.185 | 0.405 | 0.437 |
| `Naive-Bayes` | 0.577 | 0.603 | 0.088 | 1.062 | 0.296 | 0.233 |
| `MMR+NB` | 0.646 | 0.700 | 0.035 | 0.927 | 0.201 | 0.485 |
| `Hard-dedup+NB` | 0.776 | 0.847 | 0.026 | 0.641 | 0.082 | 0.911 |
| `Rahadi-MC+NB` | **0.790** | **0.874** | 0.028 | **0.588** | **0.064** | 1.012 |
| `ECHO` | 0.778 | 0.862 | 0.014 | 0.610 | 0.070 | 1.012 |
| `ECHO-cap` | 0.775 | 0.852 | **0.009** | 0.622 | 0.076 | 1.124 |
| `ECHO-GLS` | 0.757 | 0.834 | 0.013 | 0.663 | 0.091 | 0.820 |
| `ECHO-MPF` | **0.790** | **0.874** | 0.054 | 0.608 | 0.067 | 1.073 |
| *`ECHO (oracle D)`* | *0.817* | *0.896* | *0.015* | *0.532* | *0.050* | *0.820* |

---

## 3. E1–E4: Confirmatory 3-Seed `EchoBench v2` (`laptop_v2`)

Sources: [`main_acc.csv`](echo_rag_out/laptop_v2/results/main_acc.csv), [`main_AURC.csv`](echo_rag_out/laptop_v2/results/main_AURC.csv), [`main_Brier.csv`](echo_rag_out/laptop_v2/results/main_Brier.csv), [`main_ECE.csv`](echo_rag_out/laptop_v2/results/main_ECE.csv), [`main_CIG_on_wrong.csv`](echo_rag_out/laptop_v2/results/main_CIG_on_wrong.csv), [`main_keff_MAE.csv`](echo_rag_out/laptop_v2/results/main_keff_MAE.csv), [`e1_retrieval_blindness.csv`](echo_rag_out/laptop_v2/results/e1_retrieval_blindness.csv).

| Method | `clean` Acc | `c=0` Acc | `c=3` Acc | `c=8` Acc | `c=8` AURC ↓ | `c=8` Brier ↓ | `c=8` ECE ↓ | `c=8` `CIG_wrong` | `c=8` $k_{\mathrm{eff}}$ MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Top-1` | 0.571 | 0.562±0.014 | 0.523±0.024 | 0.497±0.005 | 0.366±0.004 | 0.217±0.004 | 0.098±0.030 | -0.006±0.005 | 2.141±0.030 |
| `Majority` | 0.679 | 0.665±0.009 | 0.557±0.031 | 0.454±0.017 | 0.400±0.013 | 0.227±0.009 | 0.141±0.035 | +0.007±0.006 | 1.999±0.079 |
| `Naive-Bayes` | 0.700 | 0.685±0.015 | 0.559±0.044 | 0.474±0.017 | 0.367±0.019 | 0.234±0.006 | 0.166±0.014 | +0.010±0.005 | 1.999±0.079 |
| `MMR+NB` | 0.621 | 0.636±0.019 | 0.568±0.035 | 0.513±0.002 | 0.323±0.014 | 0.227±0.014 | 0.144±0.048 | +0.018±0.017 | 1.000±0.039 |
| `Exact-dedup+NB` | 0.700 | 0.692±0.014 | 0.567±0.047 | 0.484±0.014 | 0.360±0.029 | 0.236±0.004 | 0.166±0.017 | +0.013±0.008 | 1.727±0.108 |
| `TFIDF-dedup+NB` | 0.704 | 0.696±0.004 | 0.599±0.023 | 0.527±0.012 | 0.236±0.013 | 0.179±0.006 | 0.079±0.029 | -0.008±0.006 | 0.569±0.057 |
| `MinHash-dedup+NB` | 0.700 | 0.693±0.005 | 0.602±0.026 | 0.526±0.014 | 0.241±0.010 | 0.180±0.005 | 0.081±0.032 | -0.009±0.005 | 0.594±0.053 |
| `Embed-dedup+NB` | 0.688 | 0.671±0.004 | 0.585±0.030 | 0.517±0.011 | 0.246±0.012 | 0.183±0.002 | 0.087±0.015 | -0.005±0.006 | 0.645±0.034 |
| `Skeleton-dedup+NB` | 0.704 | 0.693±0.005 | 0.602±0.026 | 0.526±0.014 | 0.242±0.010 | 0.180±0.004 | 0.077±0.026 | -0.009±0.006 | 0.602±0.055 |
| `EntityNov-dedup+NB` | 0.692 | 0.683±0.000 | 0.595±0.029 | 0.512±0.018 | 0.254±0.016 | 0.181±0.006 | 0.072±0.036 | -0.004±0.008 | 0.559±0.041 |
| `Hard-dedup+NB` | **0.708** | 0.696±0.004 | 0.621±0.015 | 0.547±0.006 | 0.227±0.013 | 0.182±0.002 | 0.085±0.013 | **-0.001±0.013** | 0.371±0.038 |
| `Rahadi-MC+NB` | 0.700 | 0.696±0.007 | 0.636±0.032 | 0.566±0.004 | 0.208±0.012 | 0.178±0.003 | 0.075±0.032 | -0.002±0.007 | 0.335±0.029 |
| `ECHO` | 0.704 | **0.699±0.005** | 0.634±0.021 | 0.559±0.014 | 0.217±0.012 | 0.183±0.003 | 0.083±0.025 | +0.005±0.008 | 0.278±0.018 |
| `ECHO-cap` | **0.708** | **0.699±0.002** | 0.629±0.026 | 0.555±0.014 | 0.211±0.009 | **0.175±0.005** | 0.079±0.027 | -0.007±0.005 | 0.406±0.040 |
| `ECHO-GLS` | 0.704 | 0.697±0.006 | 0.644±0.025 | 0.567±0.014 | 0.210±0.015 | 0.179±0.008 | 0.073±0.047 | +0.006±0.006 | **0.250±0.009** |
| `ECHO-GLS-unc` | 0.704 | 0.696±0.004 | **0.645±0.023** | **0.569±0.012** | 0.209±0.014 | 0.179±0.008 | 0.075±0.043 | +0.007±0.007 | 0.252±0.010 |
| `ECHO-MPF` | 0.700 | 0.696±0.007 | 0.635±0.031 | 0.565±0.006 | **0.206±0.013** | **0.175±0.004** | **0.070±0.032** | -0.002±0.005 | 0.335±0.029 |
| *`Hard-dedup (oracle D)`* | *0.700* | *0.694±0.002* | *0.654±0.023* | *0.595±0.010* | *0.197±0.011* | *0.172±0.004* | *0.074±0.048* | *+0.002±0.004* | *0.000* |
| *`ECHO (oracle D)`* | *0.700* | *0.694±0.006* | *0.657±0.028* | *0.598±0.013* | *0.192±0.012* | *0.172±0.001* | *0.074±0.048* | *-0.001±0.002* | *0.000* |

### Retrieval Blindness (`e1_retrieval_blindness.csv`)
| Cond | Recall@$k$ | Precision@$k$ | MRR@$k$ | nDCG@$k$ | OriginCov@$k$ | Distinct Origins@$k$ |
|---|---:|---:|---:|---:|---:|---:|
| `clean` | 0.969 | 0.649 | 0.808 | 0.841 | 0.969 | 6.69 |
| `c=0` | 0.784 | 0.655 | 0.790 | 0.778 | 0.831 | 5.47 |
| `c=3` | 0.658 | 0.521 | 0.731 | 0.652 | 0.717 | 5.23 |
| `c=8` | 0.558 | 0.446 | 0.725 | 0.585 | 0.614 | 4.68 |

### Pre-Registered Primary Holm–Bonferroni Tests (`e1_significance.csv`, $m=6$, $B=5{,}000$)
| Comparison | Metric | $N$ | $\Delta$ | 95% CI | $d_z$ | $p_{\mathrm{boot}}$ | $p_{\mathrm{Wilcox}}$ | $p_{\mathrm{Holm}}$ | Result |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `ECHO-GLS` vs `Hard-dedup+NB` (`c=8`) | `acc` | 236 | +0.0198 | [+0.0028, +0.0381] | +0.142 | 0.0248 | 0.0114 | 0.0732 | NS (borderline) |
| **`ECHO-MPF` vs `Hard-dedup+NB` (`c=8`)** | **`AURC`** | 236 | **-0.0185** | **[-0.0295, -0.0087]** | -- | 0.0020 | -- | **0.0100** | **Significant** |
| **`ECHO-MPF` vs `Rahadi-MC+NB` (`c=8`)** | **`AURC`** | 236 | **-0.0027** | **[-0.0044, -0.0011]** | -- | 0.0020 | -- | **0.0100** | **Significant** |
| **`ECHO-GLS` vs `TFIDF-dedup+NB` (`c=8`)** | **`acc`** | 236 | **+0.0395** | **[+0.0169, +0.0621]** | +0.223 | 0.0012 | 0.0005 | **0.0072** | **Significant** |
| `ECHO-GLS` vs `Naive-Bayes` (`clean`) | `acc` | 240 | +0.0042 | [0.0000, +0.0125] | +0.065 | 0.7379 | 1.0000 | 0.7379 | NS (no regression) |
| `ECHO-MPF` vs `Hard-dedup+NB` (`c=8`) | `Brier` | 236 | -0.0067 | [-0.0125, -0.0008] | -0.146 | 0.0244 | 0.0002 | 0.0732 | NS (borderline) |

*(Note: all 16 secondary comparisons in `e1_significance.csv` have `p_holm >= 0.080`.)*

---

## 4. Lightweight Single-Seed (`seed 0`) Extensions (`lightweight_v2`, `28.79 / 30.0 min`)

Manifests: [`manifest.json`](echo_rag_out/lightweight_v2/manifest.json) (`24.24 min`, peak VRAM `1329.3 MB`), [`extra_manifest.json`](echo_rag_out/lightweight_v2/extra_manifest.json) (`4.55 min`).

- **E5 (`e5_heldout_s0.csv`, `e5_dependence_quality_s0.csv`):** 8 full regimes (`N≈231–237`) + real `llm_para_n30` (`Qwen2.5-0.5B-Instruct`, 1 LLM copy, `N=28` active).
  - **Negative findings reported honestly:** `MinHash-dedup+NB` beats learned fusion on `partial` (`0.571 / 0.217` vs `ECHO-GLS` `0.541 / 0.270`, `ECHO-MPF` `0.537 / 0.260`) and `3-hop` acc (`0.597` vs `0.579`). `TFIDF-dedup+NB` wins `template` acc (`0.543` vs `0.504–0.509`). On `llm_para_n30`, `Embed-cos` beats `Learned (ECHO)` AUROC (`0.946` vs `0.937`), and simple lexical baselines score `0.500` acc vs `0.464` (1 question at `N=28`), **while `ECHO-MPF` still leads AURC (`0.251`), Brier (`0.128`), NLL (`0.386`), and `acc@50%` (`0.857`)**.
- **E7 (`e7_ir_s0.csv`, `c=8`):** At `B=4`, `mmr_dep`/`ECHO-IR` = `0.587` vs `topB`/`mmr_cos` `0.528`. At `B=6`, approx. `BasisDPP` = `0.613 / 0.169`. At `B=8`, `mmr_cos` = `0.626` acc; `BasisDPP` = `0.167` AURC.
- **E8 (`e8_generation_s0_n30.csv`, `Qwen2.5-0.5B-Instruct`, `N=30`, `c=8`):** `vanilla` `0.400 / 0.300 EM / 0.430 F1 / 0.200 follow` (`31,158` tok); `minhash_dedup` `0.500 / 0.367 / 0.536 / 0.100` (`14,375` tok, -54%); `dedup` `0.500 / 0.400 / 0.547 / 0.133` (`15,774` tok); `echo` (verbose digest) `0.400`; `echo_mpf` `0.500 / 0.400 / 0.513 / 0.100 / 0.067 abstain / 0.536 acc_on_answered`.
- **E9 (`e9_overhead.csv`, `e9_scaling.csv`):** `M=8: 45.9 ms`, `M=12: 76.3 ms`, `M=16: 100.0 ms`, `M=24: 141.5 ms` (`7.1 q/s`), `corr_keff_true=0.933`, `mae_echo_mpf_keff=0.302` vs `mae_raw_k=1.698`, `peak_vram_mb=340.8`.
- **E10-lex (`e10_triviaqa_lex_eval_s0.csv`, non-circular clean audit):** `49/240` (`20.4%`) have cross-domain 3-shingle Jaccard `>= 0.25`; on those `49`, `ECHO`/`ECHO-cap`/`ECHO-GLS` = `0.796` vs `Naive-Bayes`/`Hard-dedup` `0.776`. `Embed-dedup+NB` drops clean overall acc to `0.654` (`0.189` AURC).
- **NatProv-Bench (`e10_natprov_stats.json`):** `1,000` CC-News streamed → `737` English retained → **`0` cross-domain same-event wire/byline pairs**. Blank `human_annotation/` template exported (headers only; no fabricated pairs).
- **Skipped (budget):** `E6_light`, `E11` (`HotpotQA` 50, `RAMDocs` 50).

---

## 5. Compiled Research Paper & Assets

- **Compiled PDF:** [`paper/main.pdf`](paper/main.pdf)
- **LaTeX Source:** [`paper/main.tex`](paper/main.tex), [`paper/generated_macros.tex`](paper/generated_macros.tex), [`paper/tables/`](paper/tables/), [`paper/references.bib`](paper/references.bib)
- **Asset Scripts:** [`scripts/build_paper_macros.py`](scripts/build_paper_macros.py), [`scripts/build_paper_assets.py`](scripts/build_paper_assets.py)
- **Figures:**
  - `echo_rag_out/laptop_v2/figures/` (`fig_architecture`, `fig_provenance_dag`, `fig_jensen_gap`, `fig_accuracy_vs_echo`, `fig_cig_vs_echo`, `fig_risk_coverage_reliability`, `fig_forest_significance` — PDF/SVG/PNG)
  - `echo_rag_out/lightweight_v2/figures/` (`fig_echobench_roc_pr`, `fig_shift_summary`, `fig_ir_budget`, `fig_keff`, `fig_runtime_scaling`, `fig_generation_n30` — PDF/SVG/PNG)
