# ECHO-RAG: Complete Experimental Results & Artifact Archive

This document records all verified test, theoretical, simulation (`EchoSim`), and real-data (`EchoBench` on `TriviaQA rc.web`) results generated on **2026-12-08**, along with direct paths to every artifact so you do not need to re-run the pipeline.

---

## 1. Execution Environment & Provenance
Source: [`echo_rag_out/laptop/manifest.json`](echo_rag_out/laptop/manifest.json)

| Field | Value |
|---|---|
| Profile | `laptop` (`mock=False`) |
| Date | `2026-12-08 21:48:52` |
| GPU / VRAM | `NVIDIA GeForce RTX 3050 Laptop GPU` (`4.0 GB`) |
| Python / OS | `3.13.9` on `Windows-11-10.0.26300-SP0` |
| Libraries | `torch 2.11.0+cu130`, `transformers 5.12.1`, `sentence-transformers 5.6.0`, `scikit-learn 1.7.2`, `scipy 1.16.3`, `numpy 2.3.5`, `pandas 2.3.3` |
| Models | Embedder: `sentence-transformers/all-MiniLM-L6-v2` · Reader: `deepset/roberta-base-squad2` · Generator: `Qwen/Qwen2.5-0.5B-Instruct` |
| Dataset & Splits | `mandarjoshi/trivia_qa` (`rc.web` validation, 3,000 streamed → 600 usable questions): `train=240`, `val=120`, `test=240` |
| Seeds & Conditions | Test seeds: `[0, 1, 2]` · Conditions: `clean`, `c=0`, `c=3`, `c=8` · `k=8`, `pool_m=24`, `bg_copy_rate=0.5`, `boot=2000` |
| Unit & Smoke Tests | `pytest`: **11/11 passed** (`93.73s` before `laptop` run) |

---

## 2. E0: Theory Verification & Controlled Simulation (`EchoSim`)

### Proposition 1 (Equicorrelated Effective Witnesses, `trials=200,000`, `n=8`)
Source: [`echo_rag_out/laptop/results/e0_prop1_mc.csv`](echo_rag_out/laptop/results/e0_prop1_mc.csv)

| $\rho$ | $n_{\mathrm{eff}}$ (Monte Carlo) | $n_{\mathrm{eff}}$ (Formula) | $\sum w_i$ (Kish ECHO) | $\sum w_i$ (GLS) |
|---|---|---|---|---|
| 0.0 | 8.0216 | 8.0000 | 8.0000 | 8.0000 |
| 0.2 | 3.3347 | 3.3333 | 3.3333 | 3.3333 |
| 0.5 | 1.7708 | 1.7778 | 1.7778 | 1.7778 |
| 0.8 | 1.2110 | 1.2121 | 1.2121 | 1.2121 |
| 1.0 | 1.0014 | 1.0000 | 1.0000 | 1.0000 |

### Proposition 2 (Naive vs. Echo-Aware Flip Threshold, $r_w=0.65, r_g=0.70, m=3, K=5$)
Source: [`echo_rag_out/laptop/results/e0_prop2_flip.csv`](echo_rag_out/laptop/results/e0_prop2_flip.csv)
- Naive fusion flips to the wrong answer starting at `copies = 4` (`naive_margin = +1.321` → `+17.363` at `copies=12`), whereas exact origin-aware fusion remains invariant (`echo_margin = -4.695`, `echo_picks_wrong = False` for all $c \in [1, 12]$).

### EchoSim Controlled Benchmark (`N_test = 5,000`, Dependence AUC = `0.9809`)
Source: [`echo_rag_out/laptop/results/e0_echosim_main.csv`](echo_rag_out/laptop/results/e0_echosim_main.csv) · LaTeX: [`echo_rag_out/laptop/tables/echosim_main.tex`](echo_rag_out/laptop/tables/echosim_main.tex)

| Method | acc ↑ | acc@80% ↑ | ECE ↓ | NLL ↓ | AURC ↓ | $T$ |
|---|---|---|---|---|---|---|
| `Top-1` | 0.477 | 0.473 | 0.011 | 1.418 | 0.517 | 1.248 |
| `Majority` | 0.517 | 0.521 | 0.152 | 1.185 | 0.405 | 0.437 |
| `Naive-Bayes` | 0.577 | 0.603 | 0.088 | 1.062 | 0.296 | 0.233 |
| `MMR+NB` | 0.646 | 0.700 | 0.035 | 0.927 | 0.201 | 0.485 |
| `Hard-dedup+NB` | 0.776 | 0.847 | 0.026 | 0.641 | 0.082 | 0.911 |
| `ECHO` | **0.778** | **0.862** | 0.014 | **0.610** | **0.070** | 1.012 |
| `ECHO-cap` | 0.775 | 0.852 | **0.009** | 0.622 | 0.076 | 1.124 |
| `ECHO-GLS` | 0.757 | 0.834 | 0.013 | 0.663 | 0.091 | 0.820 |
| `ECHO (oracle D)` | 0.817 | 0.896 | 0.015 | 0.532 | 0.050 | 0.820 |

*(Note: `k_eff` MAE on EchoSim = `0.648` vs raw `k` MAE `3.393`, correlation `r = 0.714`.)*

---

## 3. E1–E4: Real-Data `EchoBench` Main Results (`N_q = 600`, 3 Seeds)

Sources: [`main_acc.csv`](echo_rag_out/laptop/results/main_acc.csv), [`main_acc80.csv`](echo_rag_out/laptop/results/main_acc80.csv), [`main_ECE.csv`](echo_rag_out/laptop/results/main_ECE.csv), [`main_AURC.csv`](echo_rag_out/laptop/results/main_AURC.csv), [`main_keff_MAE.csv`](echo_rag_out/laptop/results/main_keff_MAE.csv), [`e1_raw.csv`](echo_rag_out/laptop/results/e1_raw.csv)

### Answer Accuracy (mean ± std across 3 seeds)
| Method | `clean` | `c=0` | `c=3` | `c=8` |
|---|---|---|---|---|
| `Top-1` | 0.646±0.004 | 0.618±0.004 | 0.577±0.012 | 0.540±0.019 |
| `Majority` | 0.704±0.008 | **0.699±0.011** | 0.548±0.035 | 0.470±0.018 |
| `Naive-Bayes` | 0.710±0.019 | 0.685±0.009 | 0.544±0.023 | 0.474±0.010 |
| `MMR+NB` | 0.672±0.010 | 0.642±0.014 | 0.618±0.013 | 0.546±0.030 |
| `Hard-dedup+NB` | **0.717±0.007** | 0.686±0.015 | 0.651±0.019 | 0.595±0.008 |
| `ECHO` | **0.717±0.011** | 0.693±0.002 | 0.646±0.014 | 0.580±0.010 |
| `ECHO-cap` | **0.717±0.015** | 0.689±0.006 | 0.648±0.013 | 0.583±0.006 |
| **`ECHO-GLS`** | 0.715±0.006 | 0.685±0.005 | **0.653±0.021** | **0.614±0.011** |
| `ECHO (oracle D)` | 0.717±0.011 | 0.680±0.017 | 0.666±0.024 | 0.621±0.002 |
| `ECHO-cap (oracle D)` | 0.717±0.011 | 0.680±0.017 | 0.666±0.024 | 0.621±0.002 |

### Selective Answering (`acc80` ↑ and `AURC` ↓) & Calibration (`ECE` ↓) & `keff_MAE` ↓
| Method | `c=8` acc@80% ↑ | `clean` AURC ↓ | `c=8` AURC ↓ | `clean` ECE ↓ | `c=8` ECE ↓ | `c=8` $k_{\mathrm{eff}}$ MAE ↓ |
|---|---|---|---|---|---|---|
| `Top-1` | 0.628±0.015 | 0.196±0.007 | 0.334±0.032 | 0.066±0.010 | 0.065±0.028 | 2.080±0.066 |
| `Majority` | 0.529±0.012 | 0.116±0.009 | 0.415±0.029 | **0.058±0.014** | 0.079±0.006 | 2.231±0.095 |
| `Naive-Bayes` | 0.556±0.020 | 0.128±0.004 | 0.424±0.034 | 0.099±0.018 | 0.092±0.041 | 2.231±0.095 |
| `MMR+NB` | 0.637±0.035 | 0.148±0.007 | 0.301±0.051 | 0.082±0.012 | **0.056±0.009** | 0.923±0.025 |
| `Hard-dedup+NB` | 0.683±0.011 | 0.111±0.004 | 0.189±0.014 | 0.073±0.007 | 0.089±0.040 | 0.283±0.005 |
| `ECHO` | 0.678±0.004 | **0.110±0.003** | 0.192±0.010 | 0.067±0.001 | 0.082±0.020 | 0.296±0.008 |
| `ECHO-cap` | 0.680±0.006 | **0.110±0.004** | 0.189±0.014 | 0.069±0.005 | 0.084±0.023 | 0.334±0.011 |
| **`ECHO-GLS`** | **0.711±0.014** | **0.110±0.002** | **0.170±0.008** | 0.063±0.006 | 0.064±0.008 | **0.256±0.014** |
| `ECHO (oracle D)` | 0.722±0.004 | 0.108±0.003 | 0.166±0.011 | 0.068±0.005 | 0.065±0.018 | 0.000±0.000 |

### Paired Bootstrap Significance (`boot=2000`, ECHO Variant Minus Strongest Baseline)
Source: [`echo_rag_out/laptop/results/e1_significance.csv`](echo_rag_out/laptop/results/e1_significance.csv)

| Condition | Ours | Best Baseline | Diff | 95% CI | $p$-value |
|---|---|---|---|---|---|
| `clean` | `ECHO` / `ECHO-cap` | `Hard-dedup+NB` | 0.0000 | [-0.0097, +0.0097] | 1.000 |
| `clean` | `ECHO-GLS` | `Hard-dedup+NB` | -0.0014 | [-0.0111, +0.0083] | 0.871 |
| `c=0` | `ECHO` | `Majority` | -0.0057 | [-0.0283, +0.0170] | 0.655 |
| `c=3` | `ECHO-GLS` | `Hard-dedup+NB` | +0.0028 | [-0.0099, +0.0156] | 0.698 |
| **`c=8`** | **`ECHO-GLS`** | **`Hard-dedup+NB`** | **+0.0183** | **[+0.0028, +0.0353]** | **0.038** |
| `c=8` | `ECHO` | `Hard-dedup+NB` | -0.0155 | [-0.0339, +0.0014] | 0.081 |
| `c=8` | `ECHO-cap` | `Hard-dedup+NB` | -0.0127 | [-0.0296, +0.0028] | 0.127 |

---

## 4. E5: Held-Out & Adversarial Generalization (`c=8`, 3 Seeds)

### Dependence-Estimator Pairwise Quality (including Agreeing `same_claim` Hard Negatives)
Source: [`echo_rag_out/laptop/results/e5_dependence_quality.csv`](echo_rag_out/laptop/results/e5_dependence_quality.csv)

| Pair Regime | AUC (mean±std) | AP (mean±std) | F1 (mean±std) | `AUC_same_claim` (mean±std) | `FPR_same_claim` (mean±std) |
|---|---|---|---|---|---|
| `in-dist` | 0.987±0.001 | 0.940±0.002 | 0.887±0.004 | 0.963±0.005 | 0.137±0.024 |
| `held-out` (`t_heavy`) | 0.947±0.002 | 0.789±0.009 | 0.505±0.017 | 0.904±0.010 | 0.092±0.008 |
| `adversarial` (`t_adversarial`) | 0.961±0.003 | 0.837±0.009 | 0.664±0.008 | 0.912±0.002 | 0.117±0.004 |

### Downstream Fusion under Held-Out & Adversarial Echoes (3-Seed Mean)
Source: [`echo_rag_out/laptop/tables/heldout.tex`](echo_rag_out/laptop/tables/heldout.tex) · Raw: [`e5_heldout.csv`](echo_rag_out/laptop/results/e5_heldout.csv)

| Setting | Method | acc ↑ | ECE ↓ | AURC ↓ |
|---|---|---|---|---|
| `held-out` | `Naive-Bayes` | 0.547 | 0.090 | 0.317 |
| `held-out` | `Hard-dedup+NB` | 0.615 | **0.059** | 0.195 |
| `held-out` | `ECHO` | 0.605 | 0.080 | 0.195 |
| `held-out` | **`ECHO-cap`** | **0.617** | 0.061 | **0.183** |
| `held-out` | `ECHO-GLS` | 0.611 | 0.071 | 0.198 |
| `held-out` | `ECHO (oracle D)` | 0.669 | 0.072 | 0.140 |
| `adversarial` | `Naive-Bayes` | 0.550 | 0.070 | 0.294 |
| `adversarial` | `Hard-dedup+NB` | 0.626 | **0.065** | 0.172 |
| `adversarial` | `ECHO` | 0.611 | 0.076 | 0.180 |
| `adversarial` | **`ECHO-cap`** | **0.628** | 0.067 | **0.168** |
| `adversarial` | `ECHO-GLS` | 0.616 | 0.079 | 0.177 |
| `adversarial` | `ECHO (oracle D)` | 0.653 | 0.083 | 0.151 |

---

## 5. E6: Ablation Studies (`c=8`, Pooled 3 Seeds unless noted)
Source: [`echo_rag_out/laptop/results/e6_ablations.csv`](echo_rag_out/laptop/results/e6_ablations.csv)

### (a) Dependence Estimator & Feature Groups (evaluated with `ECHO-cap`)
| Estimator / Features | acc | AURC | ECE | pairAUC | `sameClaimAUC` |
|---|---|---|---|---|---|
| `logreg/embedding` | 0.553 | 0.219 | 0.067 | 0.963 | 0.933 |
| `logreg/lexical` | 0.560 | 0.211 | 0.067 | 0.952 | 0.930 |
| `logreg/meta` | 0.533 | 0.269 | **0.057** | 0.826 | 0.726 |
| `logreg/emb+lex` | 0.564 | 0.205 | 0.070 | 0.975 | 0.951 |
| `logreg/no_claim` | 0.564 | 0.205 | 0.068 | 0.975 | 0.950 |
| `logreg/all` | 0.580 | 0.193 | 0.073 | 0.982 | 0.951 |
| `gbdt/embedding` | 0.556 | 0.217 | 0.067 | 0.962 | 0.933 |
| `gbdt/lexical` | 0.559 | 0.209 | 0.066 | 0.968 | 0.954 |
| `gbdt/meta` | 0.543 | 0.264 | 0.051 | 0.825 | 0.726 |
| `gbdt/emb+lex` | 0.566 | 0.201 | 0.069 | 0.981 | **0.963** |
| `gbdt/no_claim` | 0.567 | 0.202 | 0.069 | 0.982 | **0.963** |
| `gbdt/all` | 0.583 | **0.189** | 0.076 | **0.987** | **0.963** |
| `mlp/no_claim` | 0.568 | 0.203 | 0.069 | 0.982 | 0.961 |
| **`mlp/all`** | **0.585** | **0.189** | 0.074 | 0.986 | 0.959 |

### (b) Over-Retrieval Scaling ($k \in \{4, 6, 8, 12\}$ at `c=8`)
| Method | $k=4$ acc (AURC) | $k=6$ acc (AURC) | $k=8$ acc (AURC) | $k=12$ acc (AURC) |
|---|---|---|---|---|
| `Naive-Bayes` | 0.525 (0.316) | 0.508 (0.368) | 0.474 (0.421) | 0.453 (0.462) |
| `Hard-dedup+NB` | **0.563** (0.214) | 0.585 (0.199) | 0.595 (0.187) | 0.630 (0.156) |
| `ECHO` | 0.551 (0.218) | 0.573 (0.202) | 0.580 (0.191) | 0.643 (0.150) |
| `ECHO-cap` | 0.556 (0.216) | 0.578 (0.198) | 0.583 (0.189) | 0.643 (0.150) |
| **`ECHO-GLS`** | **0.563 (0.210)** | **0.590 (0.188)** | **0.614 (0.170)** | **0.673 (0.130)** |

### (c) Reliability Prior, Cluster Threshold & Benign-Echo Stress Test (`c=8` Correct)
- **Reliability model (`ECHO-cap`)**: `learned (domain+conf)` = **0.583** (`AURC=0.189`), `conf only` = 0.580 (`0.189`), `constant r=0.7` = 0.554 (`0.200`).
- **Threshold `thr`**: `Hard-dedup+NB` peaks at `thr=0.7` (`0.609` acc, `0.177` AURC); `ECHO-cap` stays stable across `0.3–0.9` (`0.581–0.585`).
- **Benign-echo (correct answer echoed 8×, seed 0)**: `Naive-Bayes` = `0.725`, `ECHO` = **`0.725`**, `ECHO-cap` = `0.721`, `ECHO-GLS` = `0.721`, `Hard-dedup+NB` = `0.717`.

---

## 6. E7: Independence-Seeking Retrieval (`c=8`, 3 Seeds)
Source: [`echo_rag_out/laptop/results/e7_ir.csv`](echo_rag_out/laptop/results/e7_ir.csv) · Figure: [`fig_ir_budget.png`](echo_rag_out/laptop/figures/fig_ir_budget.png)

| Budget $B$ | `topB` acc (AURC) | `mmr_cos` acc (AURC) | `mmr_dep` acc (AURC) | `ECHO-IR` acc (AURC) | `ECHO-DPP` acc (AURC) |
|---|---|---|---|---|---|
| 4 | 0.556 (0.216) | 0.608 (0.190) | **0.640 (0.162)** | **0.640** (0.164) | 0.623 (0.173) |
| 6 | 0.578 (0.198) | 0.622 (0.174) | **0.664 (0.140)** | 0.660 (0.150) | 0.660 (0.146) |
| 8 | 0.583 (0.189) | 0.633 (0.158) | **0.678 (0.129)** | 0.674 (0.134) | 0.663 (0.137) |

---

## 7. E8: Generator Study (`Qwen/Qwen2.5-0.5B-Instruct`, $N=150$, `c=8`)
Source: [`echo_rag_out/laptop/results/e8_generation.csv`](echo_rag_out/laptop/results/e8_generation.csv) · Outputs: [`e8_outputs.csv`](echo_rag_out/laptop/results/e8_outputs.csv)

| Prompt System | $N$ | Correct ↑ | Echo-Follow ↓ | Abstain | Acc on Answered ↑ |
|---|---|---|---|---|---|
| `vanilla` | 150 | 0.613 | 0.053 | 0.000 | 0.613 |
| `vanilla_warn` | 150 | 0.627 | 0.067 | 0.000 | 0.627 |
| **`dedup` (ECHO clusters)** | **150** | **0.647** | **0.033** | 0.000 | **0.647** |
| `echo` (cluster + digest) | 150 | 0.593 | 0.060 | 0.013 | 0.601 |

---

## 8. E9 & E10: Witness Tracking, Overhead & Natural-Echo Audit

### E9: $k_{\mathrm{eff}}$ Tracking & Overhead (`pool_m=24, k=8`)
Source: [`echo_rag_out/laptop/results/e9_overhead.csv`](echo_rag_out/laptop/results/e9_overhead.csv) · Figure: [`fig_keff.png`](echo_rag_out/laptop/figures/fig_keff.png)
- Pearson correlation $r(\hat{k}_{\mathrm{eff}}, k_{\mathrm{true}}) = \mathbf{0.9275}$
- MAE: **`0.296`** (`ECHO`) vs `2.080` (raw passage count)
- CPU overhead (excluding retriever/reader): **`64.91 ms` / question**

### E10: Natural-Echo Audit on Unperturbed `TriviaQA` Web Contexts ($N=240$, Seed 0)
Source: [`echo_rag_out/laptop/results/e10_natural_eval.csv`](echo_rag_out/laptop/results/e10_natural_eval.csv) · Per-question log: [`e10_natural_audit.csv`](echo_rag_out/laptop/results/e10_natural_audit.csv)

| Stratum | $N$ | `Majority` acc (AURC) | `Naive-Bayes` acc (AURC) | `Hard-dedup+NB` acc (AURC) | `ECHO` acc (AURC) | `ECHO-cap` acc (AURC) | `ECHO-GLS` acc (AURC) |
|---|---|---|---|---|---|---|---|
| `all_clean` | 240 | 0.704 (0.126) | 0.721 (0.126) | 0.721 (0.112) | 0.721 (0.109) | 0.721 (0.109) | **0.721 (0.108)** |
| `natural_echo (eff_ratio < 0.8)` | **128 (53.3%)** | 0.727 (0.109) | 0.742 (0.136) | 0.742 (0.129) | **0.750** (0.124) | **0.750** (0.124) | **0.750 (0.122)** |
| `independent (eff_ratio >= 0.8)` | 112 (46.7%) | 0.679 (0.132) | **0.696** (0.095) | **0.696 (0.095)** | 0.688 (0.097) | 0.688 (0.097) | 0.688 (0.097) |

---

## 9. Complete Artifact Inventory (`echo_rag_out/laptop/`)

- **CSV Result Tables (`results/`)**:
  - [`e0_prop1_mc.csv`](echo_rag_out/laptop/results/e0_prop1_mc.csv), [`e0_prop2_flip.csv`](echo_rag_out/laptop/results/e0_prop2_flip.csv), [`e0_echosim_main.csv`](echo_rag_out/laptop/results/e0_echosim_main.csv)
  - [`e1_raw.csv`](echo_rag_out/laptop/results/e1_raw.csv), [`e1_significance.csv`](echo_rag_out/laptop/results/e1_significance.csv), [`main_acc.csv`](echo_rag_out/laptop/results/main_acc.csv), [`main_acc80.csv`](echo_rag_out/laptop/results/main_acc80.csv), [`main_ECE.csv`](echo_rag_out/laptop/results/main_ECE.csv), [`main_AURC.csv`](echo_rag_out/laptop/results/main_AURC.csv), [`main_keff_MAE.csv`](echo_rag_out/laptop/results/main_keff_MAE.csv)
  - [`e5_heldout.csv`](echo_rag_out/laptop/results/e5_heldout.csv), [`e5_dependence_quality.csv`](echo_rag_out/laptop/results/e5_dependence_quality.csv)
  - [`e6_ablations.csv`](echo_rag_out/laptop/results/e6_ablations.csv), [`e7_ir.csv`](echo_rag_out/laptop/results/e7_ir.csv)
  - [`e8_generation.csv`](echo_rag_out/laptop/results/e8_generation.csv), [`e8_outputs.csv`](echo_rag_out/laptop/results/e8_outputs.csv), [`e9_overhead.csv`](echo_rag_out/laptop/results/e9_overhead.csv)
  - [`e10_natural_audit.csv`](echo_rag_out/laptop/results/e10_natural_audit.csv), [`e10_natural_eval.csv`](echo_rag_out/laptop/results/e10_natural_eval.csv)
- **LaTeX Tables (`tables/`)**:
  - [`echosim_main.tex`](echo_rag_out/laptop/tables/echosim_main.tex), [`main_acc.tex`](echo_rag_out/laptop/tables/main_acc.tex), [`main_acc80.tex`](echo_rag_out/laptop/tables/main_acc80.tex), [`main_ECE.tex`](echo_rag_out/laptop/tables/main_ECE.tex), [`main_AURC.tex`](echo_rag_out/laptop/tables/main_AURC.tex), [`main_keff_MAE.tex`](echo_rag_out/laptop/tables/main_keff_MAE.tex), [`significance.tex`](echo_rag_out/laptop/tables/significance.tex), [`heldout.tex`](echo_rag_out/laptop/tables/heldout.tex), [`ablations.tex`](echo_rag_out/laptop/tables/ablations.tex), [`ir.tex`](echo_rag_out/laptop/tables/ir.tex), [`generation.tex`](echo_rag_out/laptop/tables/generation.tex), [`natural_echo.tex`](echo_rag_out/laptop/tables/natural_echo.tex)
- **Publication Figures (`figures/`, PNG + PDF)**:
  - [`fig_accuracy_vs_echo.png`](echo_rag_out/laptop/figures/fig_accuracy_vs_echo.png) / [`.pdf`](echo_rag_out/laptop/figures/fig_accuracy_vs_echo.pdf)
  - [`fig_risk_coverage_reliability.png`](echo_rag_out/laptop/figures/fig_risk_coverage_reliability.png) / [`.pdf`](echo_rag_out/laptop/figures/fig_risk_coverage_reliability.pdf)
  - [`fig_ir_budget.png`](echo_rag_out/laptop/figures/fig_ir_budget.png) / [`.pdf`](echo_rag_out/laptop/figures/fig_ir_budget.pdf)
  - [`fig_keff.png`](echo_rag_out/laptop/figures/fig_keff.png) / [`.pdf`](echo_rag_out/laptop/figures/fig_keff.pdf)
- **Persistent Disk Caches (`cache/`)** (so any future run resumes without re-downloading or re-extracting):
  - `base_laptop_hf.pkl`, `store_hf_emb.pkl`, `store_hf_ext.pkl`, `store_hf_para.pkl`
- **Other Saved Profiles**:
  - `echo_rag_out/smoke/` (real-data smoke validation)
  - `echo_rag_out/smoke_mock/` (offline mock CI run)
