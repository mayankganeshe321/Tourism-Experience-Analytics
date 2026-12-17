"""Honest accuracy check for the tourism ML models.

Unlike the app (whose saved models are trained on 100% of the data), this
script retrains on a fresh 80% split and scores the untouched 20% hold-out.
It reports the standard metrics plus practical accuracy stats (tolerance
rates, Pearson r, top-2 accuracy) and the recommender's offline scores.

Usage:
    python scripts/evaluate_models.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, gbdt  # noqa: E402
from src.data_pipeline import load_master  # noqa: E402
from src.features import FeaturePreprocessor  # noqa: E402
from src.metrics import classification_metrics, regression_metrics  # noqa: E402
from src.recommender import evaluate_ranking, evaluate_rating_prediction  # noqa: E402
from src.splitting import stratified_split_indices  # noqa: E402

OUTPUT_PATH = config.REPORTS_DIR / "accuracy_check.json"


def regression_extra(y_true, y_pred) -> dict:
    err = np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))
    return {
        "within_0.25": float(np.mean(err <= 0.25)),
        "within_0.50": float(np.mean(err <= 0.50)),
        "within_0.75": float(np.mean(err <= 0.75)),
        "within_1.00": float(np.mean(err <= 1.00)),
        "error_p50": float(np.percentile(err, 50)),
        "error_p90": float(np.percentile(err, 90)),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]),
    }


def evaluate_regression(master: pd.DataFrame) -> dict:
    y_all = master["Rating"].values
    train_idx, test_idx = stratified_split_indices(
        y_all, test_size=config.TEST_SIZE, seed=config.RANDOM_STATE
    )
    train_df, test_df = master.iloc[train_idx], master.iloc[test_idx]

    pre = FeaturePreprocessor("regression").fit(train_df)
    x_train, x_test = pre.transform(train_df), pre.transform(test_df)
    y_train, y_test = train_df["Rating"].values, test_df["Rating"].values

    rows = []
    base = np.full_like(y_test, y_train.mean(), dtype=float)
    rows.append({"model": "Baseline (global mean)", **regression_metrics(y_test, base),
                 **regression_extra(y_test, base)})

    for library in ("xgboost", "lightgbm"):
        booster = gbdt.fit(library, "regression", x_train, y_train)
        pred = np.clip(gbdt.predict(library, booster, "regression", x_test), 1.0, 5.0)
        rows.append({"model": library, **regression_metrics(y_test, pred),
                     **regression_extra(y_test, pred)})

    return {"split": {"n_train": len(train_df), "n_test": len(test_df)}, "results": rows}


def evaluate_classification(master: pd.DataFrame) -> dict:
    classes = sorted(master["VisitModeName"].unique())
    codes = {label: i for i, label in enumerate(classes)}
    y_all = master["VisitModeName"].map(codes).values

    train_idx, test_idx = stratified_split_indices(
        y_all, test_size=config.TEST_SIZE, seed=config.RANDOM_STATE
    )
    train_df, test_df = master.iloc[train_idx], master.iloc[test_idx]

    pre = FeaturePreprocessor("classification").fit(train_df)
    x_train, x_test = pre.transform(train_df), pre.transform(test_df)
    y_train_codes = train_df["VisitModeName"].map(codes).values
    y_test = test_df["VisitModeName"].values
    y_test_codes = test_df["VisitModeName"].map(codes).values

    majority_code = int(pd.Series(y_train_codes).value_counts().idxmax())
    majority_label = np.full(len(y_test), classes[majority_code], dtype=object)
    base = classification_metrics(y_test, majority_label, labels=classes)

    rows = [{
        "model": "Baseline (majority class)",
        "accuracy": base["accuracy"],
        "top2_accuracy": base["accuracy"],
        "precision_macro": base["precision_macro"],
        "recall_macro": base["recall_macro"],
        "f1_macro": base["f1_macro"],
        "f1_weighted": base["f1_weighted"],
    }]

    per_class = {}
    for library in ("xgboost", "lightgbm"):
        boosters = gbdt.fit(library, "classification", x_train, y_train_codes,
                            n_classes=len(classes))
        pred_codes = gbdt.predict(library, boosters, "classification", x_test)
        proba = gbdt.predict_proba(library, boosters, x_test)
        pred = np.asarray(classes)[pred_codes]
        metrics = classification_metrics(y_test, pred, labels=classes)
        top2 = np.argsort(proba, axis=1)[:, -2:]
        top2_hit = np.mean([int(t) in row for t, row in zip(y_test_codes, top2)])
        rows.append({
            "model": library,
            "accuracy": metrics["accuracy"],
            "top2_accuracy": float(top2_hit),
            "precision_macro": metrics["precision_macro"],
            "recall_macro": metrics["recall_macro"],
            "f1_macro": metrics["f1_macro"],
            "f1_weighted": metrics["f1_weighted"],
        })
        per_class[library] = {
            label: {k: metrics["per_class"][label][k] for k in ("precision", "recall", "f1", "support")}
            for label in classes
        }

    return {
        "split": {"n_train": len(train_df), "n_test": len(test_df)},
        "classes": classes,
        "class_distribution": test_df["VisitModeName"].value_counts(normalize=True).round(4).to_dict(),
        "results": rows,
        "per_class": per_class,
    }


def main() -> None:
    master = load_master()
    print(f"Master: {master.shape[0]:,} rows x {master.shape[1]} cols\n")

    print("=== Regression: predict Rating (honest 80/20 hold-out) ===")
    regression = evaluate_regression(master)
    reg_table = pd.DataFrame(regression["results"])
    print(reg_table[["model", "RMSE", "MAE", "R2", "within_0.50", "within_1.00", "pearson_r"]]
          .sort_values("RMSE").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    print("=== Classification: predict VisitModeName (honest 80/20 hold-out) ===")
    classification = evaluate_classification(master)
    clf_table = pd.DataFrame(classification["results"])
    print(clf_table[["model", "accuracy", "top2_accuracy", "f1_macro", "f1_weighted"]]
          .sort_values("f1_weighted", ascending=False)
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()

    print("=== Recommender: offline evaluation ===")
    rating_eval = evaluate_rating_prediction(master)
    ranking_eval = evaluate_ranking(master, k=10)
    print("Rating prediction (held-out user-attraction pairs):")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in rating_eval.items()})
    print("Ranking@10 (leave-one-liked-out):")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in ranking_eval.items()})
    print()

    output = {
        "master_shape": list(master.shape),
        "regression": regression,
        "classification": classification,
        "recommender": {"rating_prediction": rating_eval, "ranking": ranking_eval},
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as fh:
        json.dump(output, fh, indent=2, default=float)
    print(f"Saved -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
