# Model Card - Tourism Experience Analytics

This project ships three models. All are trained with native gradient-boosting APIs
(no scikit-learn) and consumed by the Streamlit app through saved artifacts.

---

## Model 1 - Attraction Rating Regressor

| Field | Value |
|---|---|
| Task | Regression (rating 1-5) |
| Target | `Rating` |
| Selected model | XGBoost (`models/rating_regressor.json`) |
| Preprocessor | `models/rating_preprocessor.joblib` |
| Metadata | `models/rating_metadata.joblib` |
| Training data | 52,930 visits (2013-2022), full-data refit after model selection |
| Evaluation | Held-out 20% + 5-fold cross-validation |

### Metrics (holdout)

| Model | RMSE | MAE | R2 |
|---|---:|---:|---:|
| XGBoost | 0.9060 | 0.7085 | 0.1289 |
| LightGBM | 0.9074 | 0.7095 | 0.1262 |
| Baseline (global mean) | 0.9707 | 0.7619 | 0.0000 |

5-fold CV (XGBoost): RMSE 0.9044 +/- 0.0064, R2 0.1138 +/- 0.0068.

### Intended use
Estimate the rating a traveller is likely to give an attraction, for ranking and planning support.

### Limitations
- Ratings are highly skewed (mean 4.16); only ~13% of variance is explained.
- Unseen attractions/users fall back to frequency/ID defaults and predictions regress toward the mean.
- No text/review, price, weather or seasonality-by-attraction signals are available in the dataset.

---

## Model 2 - Visit Mode Classifier

| Field | Value |
|---|---|
| Task | Multiclass classification |
| Target | `VisitModeName` (Business, Couples, Family, Friends, Solo) |
| Selected model | LightGBM (`models/visit_mode_classifier.txt`) |
| Preprocessor | `models/visit_mode_preprocessor.joblib` |
| Metadata | `models/visit_mode_metadata.joblib` |

### Metrics (holdout)

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| LightGBM | 0.5211 | 0.3832 | 0.4897 |
| XGBoost | 0.5091 | 0.3183 | 0.4633 |
| Baseline (majority class) | 0.4085 | 0.1160 | 0.2369 |

5-fold CV (LightGBM): Accuracy 0.5271 +/- 0.0045, Weighted F1 0.4985 +/- 0.0047.

### Intended use
Segment an upcoming visit by likely travel party to support targeted recommendations and messaging.

### Limitations
- Business class is rare (~1.2%) and poorly recalled.
- Strong class imbalance; macro F1 (~0.38) is a better summary than accuracy.
- The model should not be used for individual-level decisions without human review.

---

## Model 3 - Hybrid Attraction Recommender

| Field | Value |
|---|---|
| Task | Top-N recommendation + rating prediction |
| Strategy | content similarity + item-item collaborative filtering + popularity/rating priors |
| Implementation | `src/recommender.py` (in-memory, built from the master dataset) |
| Artifacts | `reports/recommendation_metrics.json` |

### Metrics
- CF rating prediction (sampled pairs): RMSE 0.9073, MAE 0.7124, R2 0.1072 (9,032 pairs).
- Ranking@10 over 500 users: Precision 0.066, Recall 0.660, MAP 0.2567.

### Intended use
Surface relevant attractions to existing travellers and cold-start ("new traveller") profiles.

### Limitations
- Small catalog (30 attractions) and implicit-only feedback limit ranking precision.
- Cold-start users depend on content/popularity, not personal history.
- Rebuilt in memory at app start; not persisted as a trained artifact.

---

## Reproducibility

```powershell
python -m src.run_all                 # data + train + recommender eval
python -m src.train_regression        # rating model
python -m src.train_classification    # visit-mode model
python -m src.recommender             # recommender evaluation
```

Random seed: `42` (`src/config.py`). Test size: 20%. CV folds: 5.

## Environment note
`scikit-learn` cannot be imported on the original Windows machine (Smart App Control DLL block).
All preprocessing, metrics and model handling therefore use NumPy/Pandas/SciPy and the native
XGBoost/LightGBM APIs, so results are fully reproducible without scikit-learn.
