# ECHO-RAG: Counting Witnesses, Not Passages

**Dependence-Aware Evidence Fusion and Independence-Seeking Retrieval for Retrieval-Augmented Generation**

## Research Idea
Retrieval-augmented generation (RAG) systems retrieve top-$k$ passages and implicitly treat them as $k$ independent pieces of evidence. In web and enterprise corpora, passages frequently share a latent **origin** $o(i)$ due to wire-service syndication, scraping, quotation, SEO duplication, and re-indexed LLM summaries. Consequently, raw passage count $k$ overstates the effective number of independent witnesses $k_{\mathrm{eff}} \le k$, allowing a single viral misconception to outvote multiple independent correct sources.

**ECHO-RAG** addresses this at retrieval time via five tightly integrated components:
1. **Claim-Aware Dependence Estimator** $g_\theta(\phi_{ij}) \to D_{ij} \in [0, 1]$ estimating $\Pr[o(i)=o(j)]$ from embedding, lexical/MinHash, longest-common-span, domain, and claim-agreement features.
2. **Effective-Evidence Weighting**:
   - **ECHO (Kish-Soft)**: $w_i = (1 + \sum_{j \neq i} D_{ij})^{-1}$, yielding $k_{\mathrm{eff}} = \sum_i w_i$.
   - **ECHO-cap**: Cluster-capped weights $w_i^{\mathrm{cap}} = \min(w_i, 1/|C(i)|)$ guaranteeing every dependency cluster contributes total weight $\le 1$.
   - **ECHO-GLS**: PSD-projected precision weights $\operatorname{clip}((\Sigma_{\mathrm{psd}})^{-1}\mathbf{1}, 0, 1)$ accounting for multi-hop/non-block correlation structure.
3. **Calibrated Claim Fusion & Selective Answering**: Reliability-weighted log-likelihood-ratio votes with validation temperature scaling for abstention ($\max_c \pi_c < \tau$).
4. **Independence-Seeking Retrieval (`ECHO-IR` & `ECHO-DPP`)**: When stage-1 posterior confidence is low, allocates remaining passage budget to passages maximizing relevance plus marginal log-determinant independence gain.
5. **Echo-Aware Evidence Digest**: Exposes raw passage count vs. estimated independent sources and calibrated posterior directly to the generator LLM.

## Repository Structure

```text
├── configs/                 # Smoke, laptop (RTX 3050 4GB), and full paper profiles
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
└── tests/                   # Unit & end-to-end verification tests
```

## Quickstart

### 1. Verify tests & theory/simulation
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
pytest
python scripts/run_theory_and_sim.py
```

### 2. Run EchoBench pipeline
Start with `smoke` on real HuggingFace models (`all-MiniLM-L6-v2`, `roberta-base-squad2`, `Qwen2.5-0.5B-Instruct`):
```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python scripts/run_experiments.py --profile smoke
```
Or run offline code-path smoke test:
```powershell
python scripts/run_experiments.py --profile smoke --mock
```
For laptop (RTX 3050 4GB VRAM) and full paper runs:
```powershell
python scripts/run_experiments.py --profile laptop
python scripts/run_experiments.py --profile full
```

All outputs are written to `echo_rag_out/<profile>/` (`results/*.csv`, `tables/*.tex`, `figures/*.png|pdf`, `manifest.json`).
