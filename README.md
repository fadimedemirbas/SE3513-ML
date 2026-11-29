# SE3513-ML
SE3513 Machine Learning Project — Fake Job Posting Detection

## Contents

| Path | Description |
|---|---|
| [**Final model**](models/final_step2_model.joblib) | The selected Step 2 word and character SVM, its Platt calibrator and decision thresholds, trained on all development postings. Use this file for predictions and the demo. From the repo root run `python finalize_model.py --verify` to check saved predictions or `python finalize_model.py` to rebuild from development data. |
| `app.py` | Streamlit demo of the final model: fraud probability for a posting, the words that drove the score, and the precision–recall trade-off of the threshold |
| `fake_job_detection.ipynb` | Main notebook: data exploration, grouped split, Experiments 1–6, reference model and limitations |
| `fake_job_structured_model.joblib` | Early reference model from the main notebook (Experiments 1–6), used as the Step 1 baseline. Not the final model. |
| `evaluation_framework.ipynb` | Step 1: repeated grouped cross-validation protocol and baseline results |
| `feature_engineering.ipynb` | Step 2: feature engineering ablations and the selected feature configuration |
| `robustness_checks.ipynb` | Checks before Step 3: Step 2 selection on fresh CV folds and label-noise sensitivity analysis |
| `model_extensions.ipynb` | Step 3: calibration, sentence-embedding features and LightGBM stacking against the Step 2 model |
| `distilbert_ensemble.ipynb` | Step 5 (run on a GPU, e.g. Colab): fine-tuned DistilBERT and an SVM + DistilBERT ensemble in the same grouped cross-validation |
| `f2_threshold.ipynb` | Recall-oriented operating point: an F2 threshold chosen on the same inner out-of-fold scores, compared with the F1 threshold |
| `text_cleaning.ipynb` | Data-quality check: words joined when the HTML was removed, and whether repairing them improves the selected model |
| `interpretation.ipynb` | Interpreting the selected SVM: strongest word and phrase weights, company-profile removal and company-name masking checks, errors on empty and filled profiles, and the single-split DistilBERT pilot |
| `f1_improvements.ipynb` | F1 experiments for postings without a company profile: group thresholds, interaction features and an SVM + logistic regression ensemble |
| `fakejob/` | Shared code: data loading and split (`data.py`), evaluation protocol (`evaluation.py`), model definitions (`models.py`), Step 2 features and configurable pipelines (`features.py`), sentence embeddings (`embeddings.py`), DistilBERT fine-tuning (`transformer.py`) |
| `results/` | Fold-level CV results and test confidence intervals, used for paired comparisons |
| [Experiment progress and next steps](docs/experiment_progress.md) | Working comparison of completed experiments and open verification tasks |
| `docs/pre_development_research_report.md` | Review of public notebooks on this dataset and the planned methodology |
| `docs/pre_development_research_report_tr.md` | Turkish version of the same report |

## Setup

Tested with Python 3.13. The notebooks check the scikit-learn version (1.6.1) and stop if it differs, so install the pinned versions below.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only PyTorch, much smaller
pip install -r requirements.txt
```

`distilbert_ensemble.ipynb` needs a GPU; on CPU it would take many hours. Run it on Colab (T4 GPU), or locally install the CUDA build of PyTorch instead of the CPU build, for example `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`. All other notebooks run on CPU.

The dataset (version 1) is downloaded automatically with `kagglehub` on first run. Notebooks must be run from the repository root so that `import fakejob` works. The sentence-embedding model (`all-MiniLM-L6-v2`, about 90 MB) is downloaded from Hugging Face on first use, and the embeddings are cached in `cache/` (not tracked).

## Demo

To run only the demo, a much smaller install is enough (no PyTorch or transformers). From the repository root:

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install scikit-learn==1.6.1 numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 joblib==1.6.0 streamlit==1.66.1
streamlit run app.py
```

If you already installed everything from `requirements.txt`, only the last line is needed.

The demo opens in the browser and uses only the saved final model and the saved development predictions in `results/`, so it needs no dataset download, GPU or internet connection. The page checks one posting at a time: it says whether the posting looks fake, the estimated chance, how often similar postings in the data were fake, and the main reasons. Below it, three numbers show how reliable the model is; the threshold trade-off, the comparison with the alternatives that were tested, model details and a CSV upload for many postings are in collapsible sections.
