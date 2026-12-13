"""Thin wrappers around the native XGBoost and LightGBM training APIs.

The scikit-learn compatibility wrappers of both libraries import scikit-learn,
which is blocked by Windows Smart App Control on this machine. The native
``xgb.train`` / ``lgb.train`` APIs do not require scikit-learn, so we use them
directly.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

from . import config

N_THREADS = max(1, min(os.cpu_count() or 1, 8))


def _xgb_params(task: str, n_classes: int | None) -> dict:
    params = {
        "eta": 0.05,
        "max_depth": 6,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_weight": 3,
        "lambda": 1.0,
        "tree_method": "hist",
        "nthread": N_THREADS,
        "seed": config.RANDOM_STATE,
    }
    if task == "regression":
        params["objective"] = "reg:squarederror"
        params["eval_metric"] = "rmse"
    elif task == "classification":
        params["objective"] = "multi:softprob"
        params["num_class"] = int(n_classes)
        params["eval_metric"] = "mlogloss"
    else:
        raise ValueError(f"Unknown task: {task}")
    return params


def _lgb_params(task: str, n_classes: int | None) -> dict:
    params = {
        "learning_rate": 0.05,
        "num_leaves": 63,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "min_data_in_leaf": 20,
        "lambda_l2": 1.0,
        "verbose": -1,
        "num_threads": N_THREADS,
        "seed": config.RANDOM_STATE,
    }
    if task == "regression":
        params["objective"] = "regression"
        params["metric"] = "rmse"
    elif task == "classification":
        params["objective"] = "multiclass"
        params["num_class"] = int(n_classes)
        params["metric"] = "multi_logloss"
    else:
        raise ValueError(f"Unknown task: {task}")
    return params


def fit(library: str, task: str, X: pd.DataFrame, y: np.ndarray,
        n_classes: int | None = None):
    """Train a model and return the native booster."""
    feature_names = list(X.columns)
    if library == "xgboost":
        dtrain = xgb.DMatrix(X, label=y, feature_names=feature_names)
        rounds = 500 if task == "regression" else 600
        return xgb.train(_xgb_params(task, n_classes), dtrain, num_boost_round=rounds)

    if library == "lightgbm":
        dtrain = lgb.Dataset(X, label=y)
        rounds = 700 if task == "regression" else 800
        return lgb.train(_lgb_params(task, n_classes), dtrain, num_boost_round=rounds)

    raise ValueError(f"Unknown library: {library}")


def predict_raw(library: str, booster, task: str, X: pd.DataFrame) -> np.ndarray:
    feature_names = list(X.columns)
    if library == "xgboost":
        pred = booster.predict(xgb.DMatrix(X, feature_names=feature_names))
    elif library == "lightgbm":
        pred = booster.predict(X)
    else:
        raise ValueError(f"Unknown library: {library}")
    return np.asarray(pred)


def predict(library: str, booster, task: str, X: pd.DataFrame) -> np.ndarray:
    """Return point predictions (regression) or integer class indices (classification)."""
    raw = predict_raw(library, booster, task, X)
    if task == "regression":
        return raw.ravel()
    return np.argmax(raw, axis=1)


def predict_proba(library: str, booster, X: pd.DataFrame) -> np.ndarray:
    raw = predict_raw(library, booster, "classification", X)
    return raw


def feature_importance(library: str, booster, feature_names: list[str]) -> pd.DataFrame:
    if library == "xgboost":
        gains = booster.get_score(importance_type="gain")
        values = [gains.get(name, 0.0) for name in feature_names]
    else:
        values = booster.feature_importance(importance_type="gain").tolist()
    return (
        pd.DataFrame({"feature": feature_names, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save(library: str, booster, path) -> None:
    path = str(path)
    if library == "xgboost":
        booster.save_model(path)
    else:
        booster.save_model(path)


def load(library: str, path):
    if library == "xgboost":
        booster = xgb.Booster()
        booster.load_model(str(path))
        return booster
    return lgb.Booster(model_file=str(path))
