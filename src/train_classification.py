"""Classification task: predict the visit mode (Business, Couples, Family, ...).

Compares native XGBoost and LightGBM multiclass classifiers, reports hold-out
and cross-validation metrics (accuracy, precision, recall, F1) and saves the
best model for the Streamlit app.

Run with::

    python -m src.train_classification
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, gbdt
from .data_pipeline import load_master
from .features import FeaturePreprocessor, feature_columns
from .metrics import classification_metrics
from .splitting import stratified_kfold_indices, stratified_split_indices

TARGET = "VisitModeName"
LIBRARIES = ("xgboost", "lightgbm")
LIBRARY_LABELS = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}

PREPROCESSOR_PATH = config.MODELS_DIR / "visit_mode_preprocessor.joblib"
METRICS_PATH = config.REPORTS_DIR / "classification_metrics.json"
COMPARISON_PATH = config.REPORTS_DIR / "classification_model_comparison.csv"
REPORT_PATH = config.REPORTS_DIR / "classification_report.csv"


def _model_path(library: str):
    ext = "json" if library == "xgboost" else "txt"
    return config.MODELS_DIR / f"visit_mode_classifier.{ext}"


def _fit_fold(train_df: pd.DataFrame, apply_df: pd.DataFrame):
    pre = FeaturePreprocessor("classification").fit(train_df)
    x_train = pre.transform(train_df)
    x_apply = pre.transform(apply_df)
    return pre, x_train, x_apply


def _score(library: str, booster, x_val, y_val, classes) -> dict:
    raw = gbdt.predict(library, booster, "classification", x_val)
    pred = np.asarray(classes)[raw]
    metrics = classification_metrics(y_val, pred, labels=list(classes))
    metrics["model"] = LIBRARY_LABELS[library]
    return metrics


def holdout_evaluation(master: pd.DataFrame, classes: list[str]):
    codes = {label: i for i, label in enumerate(classes)}
    y_all = master[TARGET].map(codes).values

    train_idx, test_idx = stratified_split_indices(
        y_all, test_size=config.TEST_SIZE, seed=config.RANDOM_STATE
    )
    train_df, test_df = master.iloc[train_idx], master.iloc[test_idx]

    _, x_train, x_test = _fit_fold(train_df, test_df)
    y_train = train_df[TARGET].map(codes).values
    y_test = test_df[TARGET].values

    majority = train_df[TARGET].value_counts().idxmax()
    baseline = classification_metrics(
        y_test, np.full(len(y_test), majority, dtype=object), labels=list(classes)
    )
    baseline["model"] = "Baseline (majority class)"
    rows = [baseline]

    for library in LIBRARIES:
        booster = gbdt.fit(library, "classification", x_train, y_train, n_classes=len(classes))
        rows.append(_score(library, booster, x_test, y_test, classes))

    return rows, {"n_train": len(train_df), "n_test": len(test_df)}


def cross_validation(master: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    codes = {label: i for i, label in enumerate(classes)}
    y_all = master[TARGET].map(codes).values
    folds = list(stratified_kfold_indices(y_all, config.CV_FOLDS, config.RANDOM_STATE))

    metric_names = ["accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro"]
    rows = []
    for library in LIBRARIES:
        fold_metrics = []
        for train_idx, val_idx in folds:
            train_df, val_df = master.iloc[train_idx], master.iloc[val_idx]
            _, x_train, x_val = _fit_fold(train_df, val_df)
            booster = gbdt.fit(
                library, "classification", x_train,
                train_df[TARGET].map(codes).values, n_classes=len(classes),
            )
            fold_metrics.append(_score(library, booster, x_val, val_df[TARGET].values, classes))

        row = {"model": LIBRARY_LABELS[library]}
        for metric in metric_names:
            row[f"cv_{metric}_mean"] = float(np.mean([f[metric] for f in fold_metrics]))
            row[f"cv_{metric}_std"] = float(np.std([f[metric] for f in fold_metrics]))
        rows.append(row)
    return pd.DataFrame(rows)


def train_deployment_model(master: pd.DataFrame, classes: list[str], library: str):
    codes = {label: i for i, label in enumerate(classes)}
    pre = FeaturePreprocessor("classification").fit(master)
    x_all = pre.transform(master)
    booster = gbdt.fit(
        library, "classification", x_all,
        master[TARGET].map(codes).values, n_classes=len(classes),
    )
    return booster, pre


def main() -> None:
    master = load_master()
    classes = sorted(master[TARGET].unique())

    holdout_rows, split_info = holdout_evaluation(master, classes)
    holdout = pd.DataFrame(holdout_rows)[
        ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
         "precision_weighted", "recall_weighted", "f1_weighted"]
    ]
    cv = cross_validation(master, classes)
    comparison = holdout.merge(cv, on="model", how="left").sort_values("f1_weighted", ascending=False)
    comparison.to_csv(COMPARISON_PATH, index=False)

    best_row = max(holdout_rows, key=lambda r: r["f1_weighted"])
    per_class = pd.DataFrame(best_row["per_class"]).T
    per_class.index.name = "class"
    per_class.to_csv(REPORT_PATH)

    print("Hold-out performance:")
    print(holdout.sort_values("f1_weighted", ascending=False).to_string(index=False))
    print("\n5-fold cross-validation:")
    print(cv.to_string(index=False))
    print(f"\nPer-class report ({best_row['model']}):")
    print(per_class.to_string())

    best_name = comparison.iloc[0]["model"]
    best_library = "xgboost" if best_name == "XGBoost" else "lightgbm"
    model_path = _model_path(best_library)

    booster, pre = train_deployment_model(master, classes, best_library)
    gbdt.save(best_library, booster, model_path)
    pre.save(PREPROCESSOR_PATH)

    import joblib

    joblib.dump(
        {"library": best_library, "classes": classes,
         "features": feature_columns("classification")},
        config.MODELS_DIR / "visit_mode_metadata.joblib",
    )

    results = {
        "task": "classification",
        "target": TARGET,
        "classes": classes,
        "split": split_info,
        "holdout": holdout.to_dict(orient="records"),
        "cross_validation": cv.to_dict(orient="records"),
        "best_model": best_name,
        "deployment_model": f"{best_name} (retrained on 100%)",
        "per_class_best_model": best_row["per_class"],
        "confusion_matrix_best_model": best_row["confusion_matrix"],
        "class_distribution": master[TARGET].value_counts(normalize=True).round(4).to_dict(),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=float)

    print(f"\nBest hold-out model: {best_name}")
    print(f"Saved model -> {model_path}")
    print(f"Saved preprocessor -> {PREPROCESSOR_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
