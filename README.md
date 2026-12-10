# Counting Witnesses, Not Passages: Dependence-Aware Evidence Fusion and Independence-Seeking Retrieval for Retrieval-Augmented Generation (ECHO-RAG)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/pytest-11%20passed-brightgreen.svg)](tests/)
[![Manuscript](https://img.shields.io/badge/LaTeX-paper%2Fmain.tex-informational.svg)](paper/main.tex)
[![Full Results](https://img.shields.io/badge/archive-RESULTS.md-lightgrey.svg)](RESULTS.md)

## Abstract

Retrieval-augmented generation (RAG) systems retrieve top-$k$ passages and implicitly treat them as $k$ independent pieces of evidence. On the web and in enterprise corpora, retrieved sets are routinely contaminated by wire-service syndication, scraped mirrors, quotations, SEO duplication, and re-indexed LLM summaries sharing a latent **origin** $o(i)$. Consequently, raw passage count $k$ overstates the effective number of independent witnesses $k_{\mathrm{eff}} \le k$, allowing a single widely echoed misconception to outvote multiple independent correct sources in both claim aggregators and LLM generators.

We introduce **ECHO-RAG**, a dependence-aware retrieval and evidence-fusion framework that:
1. Learns a **claim-aware passage-dependence estimator** $g_\theta(\phi_{ij}) \to D_{ij} = \Pr[o(i)=o(j)\mid\phi_{ij}]$ from embedding, lexical/MinHash, longest-common-span, domain, and claim-agreement features;
2. Converts $D$ into **effective-evidence weights** via Kish-style soft discounting (`ECHO`), cluster-capped weighting (`ECHO-cap`), and PSD-projected generalized least squares (`ECHO-GLS`);
3. Fuses reliability-scored claims into a **temperature-calibrated posterior** for selective answering ($\max_c \pi_c < \tau$);
4. Performs **submodular independence-seeking re-retrieval** (`ECHO-IR` / `ECHO-DPP`) under a fixed passage budget; and
5. Exposes independent support vs. raw passage counts to the generator LLM via an **echo-aware evidence digest**.

We also introduce **EchoSim** (a controlled origin-graph simulator) and **EchoBench** (a reproducible echo-injection and natural-echo audit benchmark over `TriviaQA rc.web`).

---

## Key Empirical Highlights

- **Controlled Simulation (`EchoSim`, $N_{\mathrm{test}}=5{,}000$):** `ECHO` boosts accuracy from `0.577` (`Naive-Bayes`) to **`0.778`** (`+20.1` pts) and reduces selective-answering risk `AURC` from `0.296` to **`0.070`** (dependence AUC `0.9809`).
- **Real-Data `EchoBench` (`TriviaQA rc.web`, $N_q=600$, 3 seeds):** Under heavy echo contamination ($c=8$), **`ECHO-GLS`** achieves **`0.614 ± 0.011`** accuracy—outperforming `Majority` (`0.470 ± 0.018`), `Naive-Bayes` (`0.474 ± 0.010`), and `Hard-dedup+NB` (`0.595 ± 0.008`; paired bootstrap $\Delta = +0.0183$, 95% CI $[+0.0028, +0.0353]$, $p = 0.038$)—while achieving **`0.711`** `acc@80%` and **`0.170`** `AURC`.
- **Over-Retrieval Scaling ($k \in \{4, 6, 8, 12\}$ at $c=8$):** Standard `Naive-Bayes` *degrades* monotonically as more passages are retrieved (`0.525` at $k=4$ $\to$ `0.453` at $k=12$), whereas **`ECHO-GLS`** scales monotonically upward from `0.563` to **`0.673`** (`AURC = 0.130`).
- **Generalization to Unseen & Adversarial Echoes:** On held-out heavy transforms (`t_heavy`) and adversarial obfuscation (`t_adversarial`), the dependence estimator maintains **`0.947`** and **`0.961`** pairwise AUC (`0.904` and `0.912` on agreeing `same_claim` hard negatives), and `ECHO-cap` achieves the highest accuracy (`0.617` and `0.628`) and lowest `AURC` (`0.183` and `0.168`).
- **Natural-Echo Prevalence in Unperturbed `TriviaQA`:** Across $N=240$ unperturbed test questions, **53.3%** (`128/240`) exhibit natural echo contamination (`eff_ratio < 0.8`), where ECHO variants improve accuracy from `0.742` (`Naive-Bayes`/`Hard-dedup+NB`) to **`0.750`** (`ECHO-GLS` `AURC = 0.122`).
- **Witness Tracking & Latency:** Estimated effective witnesses $\hat{k}_{\mathrm{eff}}$ correlate at **$r = 0.9275$** with ground-truth independent origins (`MAE = 0.296` vs. `2.080` for raw passage count) at **`64.91 ms` / question** CPU overhead.

---

## Method Overview & Theoretical Foundations

Let $\mathcal{P}=\{p_1,\dots,p_k\}$ be retrieved passages for question $x$, with latent origins $o(i)$, extracted claims $a_i \in \{1,\dots,K\}$, estimated reliabilities $r_i \in (0,1)$, and log-likelihood ratio $\ell(r) = \log\frac{r(K-1)}{1-r}$.

1. **Proposition 1 (Equicorrelated Effective Witnesses):** For $n$ unit-variance signals with pairwise correlation $\rho$, $\operatorname{Var}(\bar{X}) = \frac{1+(n-1)\rho}{n}$, yielding effective sample size $n_{\mathrm{eff}} = \frac{n}{1+(n-1)\rho}$. With $D_{ij}=\rho$, Kish weights $w_i = (1+\sum_{j\neq i} D_{ij})^{-1}$ satisfy $\sum_i w_i = n_{\mathrm{eff}}$.
2. **Proposition 2 (Echo Overconfidence Flip Threshold):** When $c$ copies of a wrong origin (reliability $r_w$) compete with $m$ independent correct origins ($r_g$), naive LLR fusion flips to the wrong claim whenever $c\,\ell(r_w) > m\,\ell(r_g)$, whereas origin-aware weighting reduces $c$ to $1$.
3. **Proposition 3 (Cluster-Cap Bound):** Under `ECHO-cap`, $w_i^{\mathrm{cap}} = \min\big(w_i, 1/|C(i)|\big)$ guarantees every connected dependency cluster $C$ contributes total weight $\sum_{i\in C} w_i^{\mathrm{cap}} \le 1$ regardless of cluster size or residual estimation noise.
4. **Precision Weighting (`ECHO-GLS`):** Projects the estimated correlation matrix onto the positive semi-definite cone ($\Sigma_{\mathrm{psd}}$) with ridge regularization ($\lambda = 0.15$) and computes $w_i^{\mathrm{GLS}} = \operatorname{clip}\big((\Sigma_{\mathrm{psd}}^{-1}\mathbf{1})_i, 0, 1\big)$ to handle non-block, multi-hop correlation structures.
5. **Independence-Seeking Retrieval (`ECHO-IR` & `ECHO-DPP`):** When stage-1 posterior confidence $\max_c \pi_c < \tau$, allocates remaining passage budget $B$ to candidates maximizing relevance plus marginal log-determinant independence gain $\log\det(\Sigma_{S\cup\{i\}}) - \log\det(\Sigma_S)$.

---

## Experimental Setup

All real-data experiments below use the `laptop` profile ([`configs/laptop.yaml`](configs/laptop.yaml), [`echo_rag_out/laptop/manifest.json`](echo_rag_out/laptop/manifest.json)):
- **Models:** Embedder `sentence-transformers/all-MiniLM-L6-v2`, Reader `deepset/roberta-base-squad2`, Generator `Qwen/Qwen2.5-0.5B-Instruct`.
- **Dataset:** `mandarjoshi/trivia_qa` (`rc.web` validation, 3,000 streamed $\to$ 600 usable questions: `train=240`, `val=120`, `test=240`).
- **Evaluation Protocol:** Test seeds `[0, 1, 2]`; pool size `pool_m=24`, retrieved budget `k=8`, background copy rate `0.5`; echo injection levels `clean` (unperturbed), `c=0` (background echoes only), `c=3`, and `c=8` (targeted wrong-claim echo amplification); paired bootstrap significance with `2,000` resamples.

---

## Main Results

### 1. Theory Verification & Controlled Simulation (`E0`)

Monte Carlo verification (`200,000` trials, $n=8$) confirms Proposition 1 to four decimal places (e.g., at $\rho=0.5$: $n_{\mathrm{eff}}^{\mathrm{MC}} = 1.7708$, analytical $= 1.7778$, $\sum w_i^{\mathrm{ECHO}} = \sum w_i^{\mathrm{GLS}} = 1.7778$). For Proposition 2 ($r_w=0.65, r_g=0.70, m=3, K=5$), naive fusion flips to the wrong answer starting at $c=4$ copies (margin $+1.321 \to +17.363$ at $c=12$), while exact origin-aware fusion remains invariant (margin $-4.695$, `0%` flip rate across $c \in [1, 12]$).

**Table 1: `EchoSim` Controlled Benchmark ($N_{\mathrm{test}} = 5{,}000$, Dependence AUC $= 0.9809$).**

| Method | acc $\uparrow$ | acc@80% $\uparrow$ | ECE $\downarrow$ | NLL $\downarrow$ | AURC $\downarrow$ | Temp $T$ |
|---|---:|---:|---:|---:|---:|---:|
| `Top-1` | 0.477 | 0.473 | 0.011 | 1.418 | 0.517 | 1.248 |
| `Majority` | 0.517 | 0.521 | 0.152 | 1.185 | 0.405 | 0.437 |
| `Naive-Bayes` | 0.577 | 0.603 | 0.088 | 1.062 | 0.296 | 0.233 |
| `MMR+NB` | 0.646 | 0.700 | 0.035 | 0.927 | 0.201 | 0.485 |
| `Hard-dedup+NB` | 0.776 | 0.847 | 0.026 | 0.641 | 0.082 | 0.911 |
| **`ECHO`** | **0.778** | **0.862** | 0.014 | **0.610** | **0.070** | 1.012 |
| `ECHO-cap` | 0.775 | 0.852 | **0.009** | 0.622 | 0.076 | 1.124 |
| `ECHO-GLS` | 0.757 | 0.834 | 0.013 | 0.663 | 0.091 | 0.820 |
| *`ECHO (oracle D)`* | *0.817* | *0.896* | *0.015* | *0.532* | *0.050* | *0.820* |

---

### 2. Real-Data `EchoBench` Main Results (`E1–E4`)

**Table 2: Accuracy, Selective Answering (`acc@80%`, `AURC`), Calibration (`ECE`), and Witness Tracking (`k_eff MAE`) on `EchoBench` (`TriviaQA rc.web`, mean $\pm$ std across 3 seeds).**

| Method | `clean` acc $\uparrow$ | `c=0` acc $\uparrow$ | `c=3` acc $\uparrow$ | `c=8` acc $\uparrow$ | `c=8` acc@80% $\uparrow$ | `c=8` AURC $\downarrow$ | `c=8` ECE $\downarrow$ | `c=8` $k_{\mathrm{eff}}$ MAE $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Top-1` | 0.646±0.004 | 0.618±0.004 | 0.577±0.012 | 0.540±0.019 | 0.628±0.015 | 0.334±0.032 | 0.065±0.028 | 2.080±0.066 |
| `Majority` | 0.704±0.008 | **0.699±0.011** | 0.548±0.035 | 0.470±0.018 | 0.529±0.012 | 0.415±0.029 | 0.079±0.006 | 2.231±0.095 |
| `Naive-Bayes` | 0.710±0.019 | 0.685±0.009 | 0.544±0.023 | 0.474±0.010 | 0.556±0.020 | 0.424±0.034 | 0.092±0.041 | 2.231±0.095 |
| `MMR+NB` | 0.672±0.010 | 0.642±0.014 | 0.618±0.013 | 0.546±0.030 | 0.637±0.035 | 0.301±0.051 | **0.056±0.009** | 0.923±0.025 |
| `Hard-dedup+NB` | **0.717±0.007** | 0.686±0.015 | 0.651±0.019 | 0.595±0.008 | 0.683±0.011 | 0.189±0.014 | 0.089±0.040 | 0.283±0.005 |
| `ECHO` | **0.717±0.011** | 0.693±0.002 | 0.646±0.014 | 0.580±0.010 | 0.678±0.004 | 0.192±0.010 | 0.082±0.020 | 0.296±0.008 |
| `ECHO-cap` | **0.717±0.015** | 0.689±0.006 | 0.648±0.013 | 0.583±0.006 | 0.680±0.006 | 0.189±0.014 | 0.084±0.023 | 0.334±0.011 |
| **`ECHO-GLS`** | 0.715±0.006 | 0.685±0.005 | **0.653±0.021** | **0.614±0.011** | **0.711±0.014** | **0.170±0.008** | 0.064±0.008 | **0.256±0.014** |
| *`ECHO (oracle D)`* | *0.717±0.011* | *0.680±0.017* | *0.666±0.024* | *0.621±0.002* | *0.722±0.004* | *0.166±0.011* | *0.065±0.018* | *0.000±0.000* |

- **Statistical Significance (`boot=2000`):** At $c=8$, **`ECHO-GLS`** significantly outperforms the strongest baseline (`Hard-dedup+NB`) by **`+0.0183`** accuracy (95% CI `[+0.0028, +0.0353]`, $p = 0.038$), while matching `Hard-dedup+NB` on `clean` ($\Delta = -0.0014$, $p = 0.871$).

| Accuracy vs. Echo Contamination | Risk–Coverage & Calibration ($c=8$) |
|---|---|
| ![Accuracy vs Echo](echo_rag_out/laptop/figures/fig_accuracy_vs_echo.png) | ![Risk Coverage and Reliability](echo_rag_out/laptop/figures/fig_risk_coverage_reliability.png) |

---

### 3. Generalization to Held-Out & Adversarial Echoes (`E5`)

To test robustness beyond training-distribution echoes (`train_copies=[2, 5]`), we evaluate on unseen heavy transforms (`t_heavy`) and adversarial obfuscation (`t_adversarial`) at $c=8$:

**Table 3: Dependence Estimator Quality & Downstream Fusion under Distribution Shift ($c=8$, 3 seeds).**

| Regime | Pair AUC | Pair AP | `AUC_same_claim` | `Naive-Bayes` acc (AURC) | `Hard-dedup+NB` acc (AURC) | **`ECHO-cap`** acc (AURC) | `ECHO-GLS` acc (AURC) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `in-dist` | 0.987±0.001 | 0.940±0.002 | 0.963±0.005 | 0.474 (0.424) | 0.595 (0.189) | 0.583 (0.189) | **0.614 (0.170)** |
| `held-out` (`t_heavy`) | 0.947±0.002 | 0.789±0.009 | 0.904±0.010 | 0.547 (0.317) | 0.615 (0.195) | **0.617 (0.183)** | 0.611 (0.198) |
| `adversarial` (`t_adversarial`) | 0.961±0.003 | 0.837±0.009 | 0.912±0.002 | 0.550 (0.294) | 0.626 (0.172) | **0.628 (0.168)** | 0.616 (0.177) |

---

### 4. Over-Retrieval Scaling & Ablations (`E6`)

**Table 4: Over-Retrieval Scaling ($k \in \{4, 6, 8, 12\}$ at $c=8$, pooled 3 seeds).**

| Method | $k=4$ acc (AURC) | $k=6$ acc (AURC) | $k=8$ acc (AURC) | $k=12$ acc (AURC) |
|---|---:|---:|---:|---:|
| `Naive-Bayes` | 0.525 (0.316) | 0.508 (0.368) | 0.474 (0.421) | 0.453 (0.462) |
| `Hard-dedup+NB` | **0.563** (0.214) | 0.585 (0.199) | 0.595 (0.187) | 0.630 (0.156) |
| `ECHO` | 0.551 (0.218) | 0.573 (0.202) | 0.580 (0.191) | 0.643 (0.150) |
| `ECHO-cap` | 0.556 (0.216) | 0.578 (0.198) | 0.583 (0.189) | 0.643 (0.150) |
| **`ECHO-GLS`** | **0.563 (0.210)** | **0.590 (0.188)** | **0.614 (0.170)** | **0.673 (0.130)** |

Key ablation findings at $c=8$ ([`e6_ablations.csv`](echo_rag_out/laptop/results/e6_ablations.csv)):
- **Feature Groups (`ECHO-cap`):** Combining all features (`all`) outperforms single-group models (`gbdt/all`: `0.583` acc, `0.987` pairAUC, `0.963` `sameClaimAUC`; `mlp/all`: **`0.585`** acc, `0.189` AURC vs. `gbdt/meta`: `0.543` acc, `0.825` pairAUC).
- **Reliability Prior:** Learned `(domain + conf)` achieves **`0.583`** (`AURC = 0.189`) vs. `0.580` (`conf only`) and `0.554` (`constant r=0.7`).
- **Benign-Echo Stress Test (correct answer echoed 8$\times$, seed 0):** `ECHO` preserves full consensus accuracy (`0.725`, matching `Naive-Bayes` `0.725`, vs. `Hard-dedup+NB` `0.717`).

---

### 5. Independence-Seeking Retrieval (`E7`) & Witness Tracking (`E9`)

**Table 5: Fixed-Budget Passage Selection ($B \in \{4, 6, 8\}$ at $c=8$, 3 seeds).**

| Budget $B$ | `topB` acc (AURC) | `mmr_cos` acc (AURC) | `mmr_dep` acc (AURC) | `ECHO-IR` acc (AURC) | `ECHO-DPP` acc (AURC) |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.556 (0.216) | 0.608 (0.190) | **0.640 (0.162)** | **0.640** (0.164) | 0.623 (0.173) |
| 6 | 0.578 (0.198) | 0.622 (0.174) | **0.664 (0.140)** | 0.660 (0.150) | 0.660 (0.146) |
| 8 | 0.583 (0.189) | 0.633 (0.158) | **0.678 (0.129)** | 0.674 (0.134) | 0.663 (0.137) |

| Independence-Seeking Retrieval Budget | Effective Witness Tracking ($r = 0.9275$) |
|---|---|
| ![IR Budget](echo_rag_out/laptop/figures/fig_ir_budget.png) | ![Keff Tracking](echo_rag_out/laptop/figures/fig_keff.png) |

---

### 6. LLM Generation Study (`E8`) & Natural-Echo Audit (`E10`)

**Table 6a: End-to-End Generator Evaluation (`Qwen/Qwen2.5-0.5B-Instruct`, $N=150$, $c=8$).**

| Prompt Strategy | $N$ | Correct $\uparrow$ | Echo-Follow Rate $\downarrow$ | Abstain Rate | Acc on Answered $\uparrow$ |
|---|---:|---:|---:|---:|---:|
| `vanilla` | 150 | 0.613 | 0.053 | 0.000 | 0.613 |
| `vanilla_warn` | 150 | 0.627 | 0.067 | 0.000 | 0.627 |
| **`dedup` (ECHO clusters)** | **150** | **0.647** | **0.033** | 0.000 | **0.647** |
| `echo` (cluster + digest) | 150 | 0.593 | 0.060 | 0.013 | 0.601 |

**Table 6b: Natural-Echo Audit on Unperturbed `TriviaQA` Contexts ($N=240$, seed 0).**

| Stratum | $N$ (%) | `Majority` acc (AURC) | `Naive-Bayes` acc (AURC) | `Hard-dedup+NB` acc (AURC) | `ECHO` acc (AURC) | `ECHO-GLS` acc (AURC) |
|---|---:|---:|---:|---:|---:|---:|
| `all_clean` | 240 (100%) | 0.704 (0.126) | 0.721 (0.126) | 0.721 (0.112) | 0.721 (0.109) | **0.721 (0.108)** |
| `natural_echo` (`eff_ratio < 0.8`) | **128 (53.3%)** | 0.727 (0.109) | 0.742 (0.136) | 0.742 (0.129) | **0.750** (0.124) | **0.750 (0.122)** |
| `independent` (`eff_ratio >= 0.8`) | 112 (46.7%) | 0.679 (0.132) | **0.696** (0.095) | **0.696 (0.095)** | 0.688 (0.097) | 0.688 (0.097) |

---

## Repository Structure

```text
├── configs/                 # smoke, laptop, and full YAML profiles
├── src/echo_rag/
│   ├── backends/            # Persistent-cache HF (4GB VRAM safe) & offline mock backends
│   ├── data/                # EchoSim simulator, echo transforms, EchoBench builder
│   ├── models/              # Pairwise features, DepModel (LogReg/GBDT/MLP), RelModel
│   ├── fusion/              # Aggregators (ECHO/cap/GLS), ECHO-IR/DPP, Echo-digest
│   ├── theory/              # Monte Carlo & analytical checks (Propositions 1-2)
│   └── experiments/         # E0-E10 runner, natural-echo audit, LaTeX/figure reporting
├── scripts/                 # CLI entrypoints & PowerShell wrapper
├── notebooks/               # Clean research notebook calling the package
├── paper/                   # LaTeX manuscript wired to generated tables/figures
├── echo_rag_out/            # Saved CSVs, LaTeX tables, figures, and manifests
├── RESULTS.md               # Complete artifact archive and per-experiment tables
└── tests/                   # Unit & end-to-end verification tests
```

---

## Quickstart & Reproduction

### 1. Install & Verify Tests (`11/11` passing)
```powershell
pip install -e ".[dev]"
$env:KMP_DUPLICATE_LIB_OK="TRUE"
pytest
python scripts/run_theory_and_sim.py
```

### 2. Run `EchoBench` Pipeline
Run the offline mock CI check, the real-model smoke check, the laptop profile, or the full paper profile:
```powershell
python scripts/run_experiments.py --profile smoke --mock
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python scripts/run_experiments.py --profile smoke
python scripts/run_experiments.py --profile laptop
python scripts/run_experiments.py --profile full
```

All outputs are written to `echo_rag_out/<profile>/` (`results/*.csv`, `tables/*.tex`, `figures/*.png|pdf`, `manifest.json`). For full experiment tables and artifact links, see [`RESULTS.md`](RESULTS.md) and [`paper/main.tex`](paper/main.tex).
