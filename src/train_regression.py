"""Regression task: predict the rating a visitor will give an attraction.

Trains and compares native XGBoost and LightGBM regressors, reports hold-out
and cross-validation metrics, and persists the best model for the Streamlit app.

Run with::

    python -m src.train_regression
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config, gbdt
from .data_pipeline import load_master
from .features import FeaturePreprocessor, feature_columns
from .metrics import regression_metrics
from .splitting import stratified_kfold_indices, stratified_split_indices

TARGET = "Rating"
LIBRARIES = ("xgboost", "lightgbm")
LIBRARY_LABELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}

PREPROCESSOR_PATH = config.MODELS_DIR / "rating_preprocessor.joblib"
METRICS_PATH = config.REPORTS_DIR / "regression_metrics.json"
COMPARISON_PATH = config.REPORTS_DIR / "regression_model_comparison.csv"
IMPORTANCE_PATH = config.REPORTS_DIR / "regression_feature_importance.csv"


def _model_path(library: str):
    ext = "json" if library == "xgboost" else "txt"
    return config.MODELS_DIR / f"rating_regressor.{ext}"


def _fit_fold(train_df: pd.DataFrame, apply_df: pd.DataFrame):
    pre = FeaturePreprocessor("regression").fit(train_df)
    x_train = pre.transform(train_df)
    x_apply = pre.transform(apply_df)
    return pre, x_train, x_apply


def _score(library: str, booster, x_val, y_val) -> dict:
    pred = np.clip(gbdt.predict(library, booster, "regression", x_val), 1.0, 5.0)
    metrics = regression_metrics(y_val, pred)
    metrics["model"] = LIBRARY_LABELS[library]
    return metrics


def holdout_evaluation(master: pd.DataFrame):
    train_idx, test_idx = stratified_split_indices(
        master[TARGET].values, test_size=config.TEST_SIZE, seed=config.RANDOM_STATE
    )
    train_df, test_df = master.iloc[train_idx], master.iloc[test_idx]

    _, x_train, x_test = _fit_fold(train_df, test_df)
    y_train = train_df[TARGET].values
    y_test = test_df[TARGET].values

    baseline = regression_metrics(y_test, np.full_like(y_test, y_train.mean(), dtype=float))
    baseline["model"] = "Baseline (global mean)"
    rows = [baseline]

    for library in LIBRARIES:
        booster = gbdt.fit(library, "regression", x_train, y_train)
        rows.append(_score(library, booster, x_test, y_test))

    return rows, {"n_train": len(train_df), "n_test": len(test_df)}


def cross_validation(master: pd.DataFrame) -> pd.DataFrame:
    folds = list(
        stratified_kfold_indices(master[TARGET].values, config.CV_FOLDS, config.RANDOM_STATE)
    )
    rows = []
    for library in LIBRARIES:
        fold_metrics = []
        for train_idx, val_idx in folds:
            train_df, val_df = master.iloc[train_idx], master.iloc[val_idx]
            _, x_train, x_val = _fit_fold(train_df, val_df)
            booster = gbdt.fit(library, "regression", x_train, train_df[TARGET].values)
            fold_metrics.append(_score(library, booster, x_val, val_df[TARGET].values))

        rows.append(
            {
                "model": LIBRARY_LABELS[library],
                **{
                    f"cv_{metric}_{stat}": float(
                        (np.mean if stat == "mean" else np.std)([f[metric] for f in fold_metrics])
                    )
                    for metric in ("RMSE", "MAE", "R2")
                    for stat in ("mean", "std")
                },
            }
        )
    return pd.DataFrame(rows)


def train_deployment_model(master: pd.DataFrame, library: str):
    pre = FeaturePreprocessor("regression").fit(master)
    x_all = pre.transform(master)
    booster = gbdt.fit(library, "regression", x_all, master[TARGET].values)
    return booster, pre


def main() -> None:
    master = load_master()

    holdout_rows, split_info = holdout_evaluation(master)
    holdout = pd.DataFrame(holdout_rows)[["model", "MSE", "RMSE", "MAE", "R2"]]
    cv = cross_validation(master)

    comparison = holdout.merge(cv, on="model", how="left").sort_values("RMSE")
    comparison.to_csv(COMPARISON_PATH, index=False)

    print("Hold-out performance (lower RMSE / higher R2 is better):")
    print(holdout.sort_values("RMSE").to_string(index=False))
    print("\n5-fold cross-validation:")
    print(cv.to_string(index=False))

    best = comparison.iloc[0]["model"]
    best_library = "xgboost" if best == "XGBoost" else "lightgbm"
    model_path = _model_path(best_library)

    booster, pre = train_deployment_model(master, best_library)
    gbdt.save(best_library, booster, model_path)
    pre.save(PREPROCESSOR_PATH)

    importance = gbdt.feature_importance(best_library, booster, feature_columns("regression"))
    importance.to_csv(IMPORTANCE_PATH, index=False)

    joblib.dump(
        {"library": best_library, "features": feature_columns("regression"), "target": TARGET},
        config.MODELS_DIR / "rating_metadata.joblib",
    )

    results = {
        "task": "regression",
        "target": TARGET,
        "split": split_info,
        "holdout": holdout.to_dict(orient="records"),
        "cross_validation": cv.to_dict(orient="records"),
        "best_model": best,
        "deployment_model": f"{best} (retrained on 100%)",
        "feature_importance": importance.to_dict(orient="records"),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=float)

    print(f"\nBest hold-out model: {best}")
    print(f"Saved model -> {model_path}")
    print(f"Saved preprocessor -> {PREPROCESSOR_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
