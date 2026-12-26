# Reproducibility Guide (`ECHO-RAG` v2)

## 1. Environment & Single-Command Reproduction
```powershell
pip install -e ".[dev]"
pip install rank-bm25
$env:KMP_DUPLICATE_LIB_OK="TRUE"

# 1. Automated verification suite (clean integrity, cluster bootstrap, theory, smoke pipeline)
pytest -v

# 2. Offline CI smoke check (mock backend - NEVER report paper numbers from mock)
python scripts/run_full_research.py --profile smoke_v2 --mock

# 3. Real-data confirmatory run on 4 GB VRAM GPU (RTX 3050 class)
python scripts/run_full_research.py --profile laptop_v2

# 4. Larger GPU runs (Kaggle T4 / Colab A100)
python scripts/run_full_research.py --profile t4
python scripts/run_full_research.py --profile a100
```

## 2. Google Colab / Kaggle One-Click Reproduction
Open [`ECHO_RAG_Complete_Research.ipynb`](ECHO_RAG_Complete_Research.ipynb) and click **Runtime → Run all**. The notebook automatically detects VRAM (`a100` vs `t4` vs `laptop_v2`), installs dependencies, runs `pytest`, executes `E0–E11`, displays tables/figures, optionally compiles `paper/main.tex`, and downloads a single ZIP archive directly to your computer (no Google Drive needed).

## 3. Preserving Exploratory vs. Confirmatory Splits
- `echo_rag_out/laptop/` holds the original **exploratory** v1 run (`TriviaQA rc.web`, validation items `[0:3000]`).
- `configs/laptop_v2.yaml`, `configs/t4.yaml`, and `configs/a100.yaml` all set `stream_offset: 3000` and `split_seed: 2026`, producing strictly disjoint question IDs and split-scoped `wrong_bank`s (verified by `checkpoints/split_audit.json`).
- Validation-only tuned hyperparameters are frozen into `checkpoints/config_frozen.json` before evaluating the test split.

## 4. Resume Safety & Checkpointing
- Content-addressed disk caches live under `<out_dir>/cache/` (`store_hf_emb.pkl`, `store_hf_ext.pkl`, `store_hf_para.pkl`, `base_*.pkl`, `natprov_*.pkl`, `hotpotqa_*.pkl`, `ramdocs_*.pkl`). Re-running after an interruption resumes immediately without re-streaming or re-embedding cached items.
- Models and frozen settings save to `<out_dir>/checkpoints/models.pkl` and `config_frozen.json`.

## 5. Human Annotation Workflow (`NatProv-Human200`)
After running `laptop_v2` / `t4` / `a100`, open `<out_dir>/human_annotation/human_annotator.html` locally in any browser (two independent annotators). Export both CSVs, then compute inter-annotator agreement:
```bash
python echo_rag_out/laptop_v2/human_annotation/compute_iaa.py annotator1.csv annotator2.csv
```
Do **not** open `SEALED_STRATUM_KEY_DO_NOT_OPEN_BEFORE_LABELING.csv` until both annotators complete labeling.

## 6. Compiling the LaTeX Manuscript
With `tectonic` (or `pdflatex` + `bibtex`):
```bash
cd paper
tectonic main.tex
```
