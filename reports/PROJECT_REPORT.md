# Tourism Experience Analytics - Project Report

## Objective
Build an end-to-end Tourism Experience Analytics system that:
- consolidates raw tourism tables,
- predicts attraction ratings (regression),
- predicts visit mode (classification),
- recommends attractions (content + collaborative + hybrid),
- serves insights through a Streamlit app.

## Data
- Source: 9 Excel tables in `data/raw/` (Transaction, User, City, Item, Type, Mode, Region, Country, Continent).
- Master dataset: `data/processed/tourism_master.parquet` — **52,930 rows × 30 columns**.
- Data quality fix: `Item.AttractionCityId` local codes `1/2/3` collided with global City IDs; remapped to Bali/Malang/Yogyakarta (Indonesia) via `config.ATTRACTION_CITY_ID_FIX`.

## Modeling approach
- Environment constraint: `scikit-learn` DLL import blocked by Windows Smart App Control on this machine; pipeline uses **native XGBoost/LightGBM APIs** + custom NumPy/Pandas/SciPy preprocessing/metrics (no sklearn).
- Features (leakage-safe): temporal (`VisitYear`, `VisitMonth`, cyclical month sin/cos), label-encoded geo/season, frequency-encoded user country/city, attraction/type/city IDs, attraction popularity, user visit count. `VisitModeCode` used for regression only.
- Rating-derived target encodings were evaluated and removed (did not improve holdout; leakage risk).

## Results (holdout)

### Regression — Rating prediction
| Model | RMSE | MAE | R2 |
|---|---:|---:|---:|
| XGBoost (best) | 0.9060 | 0.7085 | 0.1289 |
| LightGBM | 0.9119 | 0.7171 | 0.1174 |
| Baseline (global mean) | 0.9707 | 0.7765 | -0.0000 |

- 5-fold CV (XGBoost): RMSE 0.9044 ± 0.0064, R2 0.1138 ± 0.0068.
- Top features (gain): AttractionPopularity, AttractionId, SeasonCode, AttractionTypeId.

### Classification — Visit mode prediction
Classes: Business, Couples, Family, Friends, Solo (imbalanced; Couples largest).

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| LightGBM (best) | 0.5211 | 0.3832 | 0.4897 |
| XGBoost | 0.5091 | 0.3183 | 0.4633 |
| Baseline (majority) | 0.4085 | 0.1160 | 0.2369 |

- 5-fold CV (LightGBM): Accuracy 0.5271 ± 0.0045, Weighted F1 0.4985 ± 0.0047.

### Recommendation
- Hybrid recommender: content features (type/city/country/rating/popularity) + item-item collaborative filtering + popularity prior.
- CF rating prediction (sampled pairs): RMSE 0.9073, MAE 0.7124, R2 0.1072 (9032 pairs).
- Ranking@10 (500 users): Precision 0.066, Recall 0.660, MAP 0.2567.

## Deliverables
- Pipeline/train/eval: `src/data_pipeline.py`, `src/train_regression.py`, `src/train_classification.py`, `src/recommender.py`, `src/eda.py`, `src/run_all.py`.
- CLI inference: `src/predict.py`.
- App: `app.py` (Rating Predictor, Visit Mode Classifier, Attraction Recommender, Analytics Dashboard).
- Notebooks: `01_Data_Understanding.ipynb`, `notebooks/eda_analysis.ipynb`, `notebooks/modeling_results.ipynb`, `notebooks/recommendation_analysis.ipynb`.
- Documentation: `reports/DATA_DICTIONARY.md`, `reports/MODEL_CARD.md`, `reports/APP_GUIDE.md`.
- Artifacts: `models/*` (model + preprocessor + metadata), `reports/*` (metrics + figures).
- Quality/handoff: `scripts/smoke_test.py`, `scripts/execute_notebook.py`, `tests/test_smoke.py`, `Dockerfile`, `.github/workflows/smoke.yml`, `README.md`.

## How to run
```powershell
python -m src.run_all
python scripts/smoke_test.py --with-app
streamlit run app.py
```
