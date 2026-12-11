# Tourism Experience Analytics

End-to-end analytics and ML project over the tourism dataset in `data/raw/` (City, Continent, Country, Item, Mode, Region, Transaction, Type, User).

## What it does
- **Data pipeline**: cleans and merges raw Excel files into a master dataset.
- **Regression**: predicts attraction `Rating` (XGBoost / LightGBM, native APIs).
- **Classification**: predicts `VisitMode` (Business/Couples/Family/Friends/Solo).
- **Recommendation**: hybrid content + item-item collaborative filtering recommender.
- **Streamlit app**: interactive UI for prediction, recommendation, and analytics.

## Project structure
```text
app.py                         # Streamlit app (4 modules)
src/
  config.py                    # paths, constants, data-fix mapping
  data_pipeline.py             # raw load/clean/merge
  features.py                  # feature preprocessing (no sklearn)
  metrics.py / splitting.py    # metrics and group-aware split
  gbdt.py                      # native XGBoost/LightGBM wrappers
  train_regression.py          # rating model training/eval
  train_classification.py      # visit-mode model training/eval
  recommender.py               # hybrid recommender + evaluation
  eda.py                       # EDA figures/summary
  run_all.py                   # one-command end-to-end runner
scripts/smoke_test.py          # smoke test (data/models/app)
scripts/execute_notebook.py    # headless notebook execution (nbclient)
tests/test_smoke.py            # unittest smoke tests
notebooks/                     # executed analysis notebooks (EDA/modeling/recommender)
data/raw/                      # source Excel files
data/processed/                # tourism_master.parquet / .csv
models/                        # saved models + preprocessors + metadata
reports/                       # metrics JSON/CSV, figures, docs
reports/PROJECT_REPORT.md      # consolidated report
reports/DATA_DICTIONARY.md     # schema + feature definitions
reports/MODEL_CARD.md          # model use/limitations/metrics
reports/APP_GUIDE.md           # app walkthrough + screenshot checklist
requirements-lock.txt          # exact validated versions
requirements-dev.txt           # notebook/dev tooling
Dockerfile                     # containerized app
.github/workflows/smoke.yml    # CI smoke test
```

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt        # flexible ranges
# pip install -r requirements-lock.txt # exact validated versions
# pip install -r requirements-dev.txt  # notebooks + pytest tooling
```

## Run
```powershell
# One command: build data + train + evaluate recommender
python -m src.run_all

# Optional: also regenerate EDA figures
python -m src.run_all --with-eda

# Or run steps individually
python -m src.data_pipeline
python -m src.train_regression
python -m src.train_classification
python -m src.recommender
python -m src.eda

# CLI predictions (uses saved artifacts)
python -m src.predict rating --user-continent Europe --user-region "Western Europe" --user-country "United Kingdom" --user-city London --attraction-id 640 --visit-mode Couples --year 2018 --month 7
python -m src.predict visit-mode --user-continent Europe --user-region "Western Europe" --user-country "United Kingdom" --user-city London --attraction-id 640 --year 2018 --month 7

# Launch app
streamlit run app.py
```

Windows shortcuts: `run_pipeline.cmd`, `run_app.cmd`.

## Notebooks
Executed notebooks (open with Jupyter):
- `01_Data_Understanding.ipynb` - raw table audit (9 tables, shapes, dtypes, missing/duplicates)
- `notebooks/eda_analysis.ipynb` - EDA tables + figures
- `notebooks/modeling_results.ipynb` - regression/classification holdout, CV, importance, confusion matrix
- `notebooks/recommendation_analysis.ipynb` - recommender examples + metrics

Re-execute all notebooks:
```powershell
python scripts/execute_notebook.py 01_Data_Understanding.ipynb notebooks/eda_analysis.ipynb notebooks/modeling_results.ipynb notebooks/recommendation_analysis.ipynb
```

## Documentation
- `reports/PROJECT_REPORT.md` - consolidated results report
- `reports/DATA_DICTIONARY.md` - raw schema, master columns, features, data-quality notes
- `reports/MODEL_CARD.md` - intended use, metrics, limitations for all three models
- `reports/APP_GUIDE.md` - module walkthrough + screenshot checklist

## Accuracy check
Retrains on a fresh 80% split and scores the untouched 20% (no train leakage):
```powershell
python scripts/evaluate_models.py
```
Writes `reports/accuracy_check.json` with regression/classification/recommender hold-out metrics.

## Smoke test
```powershell
python scripts/smoke_test.py
python scripts/smoke_test.py --with-app   # also exercises the Streamlit UI
```

## Docker
```powershell
docker build -t tourism-analytics .
docker run --rm -p 8501:8501 tourism-analytics
```

## Data / feature notes
- `Item.AttractionCityId` local codes `1/2/3` collide with global `City` IDs (African cities). They are remapped to Bali/Malang/Yogyakarta (Indonesia) via `config.ATTRACTION_CITY_ID_FIX` in `src/data_pipeline.py`.
- Feature set uses temporal/cyclical month, label-encoded geo/season, frequency-encoded country/city, attraction IDs/type/city, attraction popularity, and user visit count (`VisitModeCode` included for regression only). Rating-derived target encodings were removed after leakage/mismatch checks.

## Environment constraint (important)
On this machine, `scikit-learn` fails to import under Windows Smart App Control (`Win32Error: An Application Control policy has blocked this file` for `_isfinite`). Reinstall/unblock did not resolve it. The project therefore uses **native XGBoost/LightGBM APIs** and custom NumPy/Pandas/SciPy preprocessing and metrics (no sklearn dependency).

## Results (holdout)
- **Regression (best: XGBoost):** RMSE `0.9060`, MAE `0.7085`, R2 `0.1289` (baseline RMSE `0.9707`).
- **Classification (best: LightGBM):** Accuracy `0.5211`, Macro F1 `0.3832`, Weighted F1 `0.4897` (baseline accuracy `0.4085`).
- **Recommender (CF rating prediction):** RMSE `0.9073`, MAE `0.7124`, R2 `0.1072`; Ranking@10 (500 users): Precision `0.066`, Recall `0.66`, MAP `0.2567`.

Detailed summary: `reports/PROJECT_REPORT.md`. Deployment artifacts (`models/*_metadata.joblib`) record the selected best library and feature schema; `app.py` loads by metadata.