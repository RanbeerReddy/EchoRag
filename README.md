# ECHO-RAG v2: Learning Source Dependence from Synthetic Copies for Reliable Retrieval-Augmented Generation

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Research Paper](https://img.shields.io/badge/PDF-paper%2Fmain.pdf-red.svg)](paper/main.pdf)
[![Protocol](https://img.shields.io/badge/pre--registered-PROTOCOL.md-blue.svg)](PROTOCOL.md)
[![Results](https://img.shields.io/badge/archive-RESULTS.md-lightgrey.svg)](RESULTS.md)

An independent, reproducible technical research study testing whether a pairwise source-dependence estimator trained on synthetic copy derivations transfers across obfuscation operators, real LLM paraphrases, and naturally syndicated news — and whether continuous, uncertainty-aware evidence aggregation (**`ECHO-MPF`**, **`ECHO-GLS`**) beats matched hard deduplication and plug-in Monte Carlo discounting in RAG.

> **Transparency Note:** Confirmatory 3-seed results (`echo_rag_out/laptop_v2/`), lightweight single-seed (`seed 0`) extensions (`echo_rag_out/lightweight_v2/`), and historical exploratory v1 results (`echo_rag_out/laptop/`, contaminated `clean` split) are stored separately and never mixed. No cloud/Colab runs were executed; [`ECHO_RAG_Complete_Research.ipynb`](ECHO_RAG_Complete_Research.ipynb) is provided as an optional reproduction environment.

---

## Architecture

![ECHO-RAG v2 Architecture](echo_rag_out/laptop_v2/figures/fig_architecture.png)

Core pipeline components:
1. **Claim & Reliability Extraction:** `deepset/roberta-base-squad2` spans with question-split empirical-Bayes domain priors (zero cross-passage leakage).
2. **17-Feature Pairwise Dependence Estimator:** Dense cosine (`all-MiniLM-L6-v2`), lexical/MinHash/TF-IDF/LCS, masked writing skeletons ([Zhou et al., EMNLP 2026](https://aclanthology.org/2026.emnlp-main.509/)), entity novelty ([Metales et al., 2026](https://arxiv.org/abs/2611.09203)), numeric/quote/rare-IDF overlap ([Dong et al., PVLDB 2009](https://www.vldb.org/pvldb/vol2/vldb09-pvldb47.pdf)), and Platt probability calibration on validation pools.
3. **Marginalized Provenance Fusion (`ECHO-MPF`):** Averages post-softmax posteriors over sampled Bernoulli dependence graphs rather than plugging expected weights into softmax (eliminating Jensen overconfidence; Theorem 4).
4. **Baselines & Diagnostics:** Matched `Hard-dedup+NB`, plug-in `Rahadi-MC+NB` (approx. [Rahadi, 2026](https://doi.org/10.5281/zenodo.21923648)), `Exact`/`TF-IDF`/`MinHash`/`Embed`/`Skeleton`/`EntityNov`, `MMR+NB`, approximate `BasisDPP-RAG`, and Confidence Inflation Gap (`CIG`).

---

## Key Results Summary

### Confirmatory 3-Seed `EchoBench v2` (`TriviaQA rc.web`, `offset=3000`, `clean` = 0 copies)

| Method | `clean` Acc | `c=8` Acc | `c=8` AURC ↓ | `c=8` Brier ↓ | `c=8` ECE ↓ | `c=8` `k_eff` MAE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `Naive-Bayes` | 0.700 | 0.474±0.017 | 0.367±0.019 | 0.234±0.006 | 0.166±0.014 | 1.999 |
| `TFIDF-dedup+NB` (val-tuned NL) | 0.704 | 0.527±0.012 | 0.236±0.013 | 0.179±0.006 | 0.079±0.029 | 0.569 |
| `MinHash-dedup+NB` | 0.700 | 0.526±0.014 | 0.241±0.010 | 0.180±0.005 | 0.081±0.032 | 0.594 |
| `Hard-dedup+NB` (matched `D`) | **0.708** | 0.547±0.006 | 0.227±0.013 | 0.182±0.002 | 0.085±0.013 | 0.371 |
| `Rahadi-MC+NB` (plug-in) | 0.700 | 0.566±0.004 | 0.208±0.012 | 0.178±0.003 | 0.075±0.032 | 0.335 |
| `ECHO-GLS` | 0.704 | 0.567±0.014 | 0.210±0.015 | 0.179±0.008 | 0.073±0.047 | **0.250** |
| **`ECHO-MPF` (ours)** | 0.700 | 0.565±0.006 | **0.206±0.013** | **0.175±0.004** | **0.070±0.032** | 0.335 |
| *`ECHO (oracle D)`* | *0.700* | *0.598±0.013* | *0.192±0.012* | *0.172±0.001* | *0.074±0.048* | *0.000* |

**Pre-registered Holm–Bonferroni Primary Family (`m=6`, question-level cluster bootstrap, `B=5,000`):**
- **Significant (3/6):** `ECHO-MPF` vs `Hard-dedup+NB` AURC (`-0.0185`, **`p_Holm=0.010`**); `ECHO-MPF` vs `Rahadi-MC+NB` AURC (`-0.0027`, **`p_Holm=0.010`**); `ECHO-GLS` vs `TFIDF-dedup+NB` acc (`+0.0395`, **`p_Holm=0.007`**).
- **Borderline NS after Holm (2/6):** `ECHO-GLS` vs `Hard-dedup+NB` acc (`+0.0198`, `p=0.025`, `p_Holm=0.073`); `ECHO-MPF` vs `Hard-dedup+NB` Brier (`-0.0067`, `p=0.024`, `p_Holm=0.073`).
- **No clean regression (1/6):** `ECHO-GLS` vs `Naive-Bayes` on truly `clean` (`+0.0042`, `p_Holm=0.738`).

### Key Single-Seed (`seed 0`) & Negative Findings (`echo_rag_out/lightweight_v2/`, `28.79 / 30 min`)
- **Simple heuristics win some shifts:** `MinHash-dedup+NB` wins `partial` (`0.571 / 0.217` vs `ECHO-GLS` `0.541 / 0.270`), and `TFIDF-dedup+NB` wins `template` accuracy (`0.543` vs `0.504–0.509`).
- **Real LLM paraphrases (`llm_para_n30`, `Qwen2.5-0.5B-Instruct`, `N=28` active):** `Embed-cos` beats `Learned (ECHO)` AUROC (`0.946` vs `0.937`), though **`ECHO-MPF`** achieves best `AURC` (`0.251`), `Brier` (`0.128`), `NLL` (`0.386`), and `acc@50%` (`0.857`).
- **Generation (`N=30`, `Qwen2.5-0.5B-Instruct`, directional):** Compact deduplication lifts correctness from `0.400` (`vanilla`) to **`0.500`** (`minhash_dedup` at `-54%` prompt tokens, ECHO `dedup` best F1 `0.547`, `echo_mpf` `0.536` acc-on-answered with `0.067` abstention); verbose `echo` digests hurt the 0.5B generator (`0.400`).
- **Natural CC-News sparsity:** Streaming `1,000` `vblagoje/cc_news` articles (`737` English) produced **`0`** cross-domain same-event wire/byline pairs; `NatProv-Human200` export contains headers only (zero fabricated human labels).
- **Overhead (`E9`):** `45.9 ms` (`M=8`) to `141.5 ms` (`M=24`, `7.1 q/s`), `r(k_eff, true) = 0.933`, peak VRAM `341 MB` (excl. retriever/reader).
- **Skipped for budget:** `E6_light` feature ablations and `E11` (`HotpotQA` 50 / `RAMDocs` 50).

See [`paper/main.pdf`](paper/main.pdf) for the full technical paper and [`RESULTS.md`](RESULTS.md) for complete tables and artifact links.

| Accuracy vs. Contamination (`laptop_v2`) | Operator Shift Summary (`lightweight_v2`, `seed 0`) |
|---|---|
| ![Accuracy vs Echo](echo_rag_out/laptop_v2/figures/fig_accuracy_vs_echo.png) | ![Shift Summary](echo_rag_out/lightweight_v2/figures/fig_shift_summary.png) |

---

## Repository Layout

```text
├── configs/                          # smoke_v2, laptop_v2, lightweight_v2, t4, a100 YAML configs
├── src/echo_rag/                     # Core package (data, models, fusion, theory, backends, experiments)
├── scripts/                          # Experiment runners, macro & asset generators
├── paper/                            # LaTeX manuscript (main.tex, generated_macros.tex, tables/, main.pdf)
├── echo_rag_out/
│   ├── laptop_v2/                    # Confirmatory 3-seed E0 + E1–E4 results, tables, figures, caches
│   ├── lightweight_v2/               # Single-seed s0 E5/E7/E8/E9/E10-lex + NatProv stats & blank kit
│   └── laptop/                       # Preserved historical exploratory v1 archive
├── ECHO_RAG_Complete_Research.ipynb  # Optional Colab A100/T4 reproduction notebook (not executed here)
├── PROTOCOL.md                       # Pre-registered hypotheses, metrics, and Holm family
├── RESULTS.md                        # Complete consolidated results archive
├── LICENSES.md                       # Dataset/model licensing (CC-News copyright notice)
├── REPRODUCIBILITY.md                # Environment & reproduction notes
└── tests/                            # Unit, leakage, clean-control, theory, and smoke tests
```

---

## Installation & Reproduction

### Install & Run Tests
```powershell
pip install -e ".[dev]"
$env:KMP_DUPLICATE_LIB_OK="TRUE"
pytest -v
```

### Regenerate Paper Assets (Zero Model Calls)
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python scripts/build_paper_macros.py --full-dir echo_rag_out/laptop_v2 --light-dir echo_rag_out/lightweight_v2 --tex-out paper/generated_macros.tex
python scripts/build_paper_assets.py
```

### Re-run Experiments (Optional)
```powershell
# Offline mock smoke test
python scripts/run_experiments.py --profile smoke_v2 --mock

# Confirmatory v2 (requires GPU; slow on 4GB VRAM)
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python scripts/run_experiments.py --profile laptop_v2

# Optional cloud scaling (A100/T4): open ECHO_RAG_Complete_Research.ipynb
```

For `NatProv-Bench`, increase `ccnews_max_articles` to `>=20,000–200,000` (or sample targeted breaking-news events) so cross-domain wire/byline pairs populate `human_annotation/ANNOTATIONS_200_BLIND.csv`. Raw CC-News text is excluded by `.gitignore`.
