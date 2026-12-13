"""Feature engineering for the tourism models.

Produces a purely numeric matrix for gradient boosted trees:

* temporal features (year, month and a cyclical month encoding),
* label-encoded user geography and season,
* frequency-encoded high-cardinality country / city,
* attraction identifiers plus popularity and user-activity counts.

Attraction and type identifiers let the tree models learn attraction-level
rating and visit-mode effects directly. Target (rating) encoded features were
evaluated but did not improve hold-out performance, so they are intentionally
not used, keeping the pipeline leakage-free.
"""

from __future__ import annotations

import joblib
import pandas as pd

CATEGORICAL_COLS = ["UserContinent", "UserRegion", "Season"]
FREQUENCY_COLS = ["UserCountry", "UserCity"]

NUMERIC_BASE = ["VisitYear", "VisitMonth", "MonthSin", "MonthCos"]

_COMMON_FEATURES = [
    *NUMERIC_BASE,
    "UserContinentCode",
    "UserRegionCode",
    "UserCountryFreq",
    "UserCityFreq",
    "SeasonCode",
    "AttractionId",
    "AttractionTypeId",
    "AttractionCityId",
    "AttractionPopularity",
    "UserVisitCount",
]

REGRESSION_FEATURES = [*_COMMON_FEATURES[:12], "VisitModeCode", *_COMMON_FEATURES[12:]]
CLASSIFICATION_FEATURES = list(_COMMON_FEATURES)


def feature_columns(task: str) -> list[str]:
    if task == "regression":
        return REGRESSION_FEATURES
    if task == "classification":
        return CLASSIFICATION_FEATURES
    raise ValueError(f"Unknown task: {task}")


class FeaturePreprocessor:
    """Fit encodings on a training frame, then encode any frame identically."""

    def __init__(self, task: str = "regression"):
        if task not in ("regression", "classification"):
            raise ValueError(f"Unknown task: {task}")
        self.task = task
        self.category_maps: dict[str, dict] = {}
        self.frequency_maps: dict[str, pd.Series] = {}
        self._attraction_count = None
        self._user_count = None

    # ------------------------------------------------------------------ #
    def _categorical_columns(self) -> list[str]:
        cols = list(CATEGORICAL_COLS)
        if self.task == "regression":
            cols.append("VisitModeName")
        return cols

    def fit(self, df: pd.DataFrame) -> "FeaturePreprocessor":
        self.category_maps = {
            col: {value: idx for idx, value in enumerate(sorted(df[col].dropna().unique()))}
            for col in self._categorical_columns()
        }
        self.frequency_maps = {
            col: df[col].value_counts(normalize=True).astype(float)
            for col in FREQUENCY_COLS
        }
        self._attraction_count = df.groupby("AttractionId").size()
        self._user_count = df.groupby("UserId").size()
        return self

    # ------------------------------------------------------------------ #
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        for col in self._categorical_columns():
            mapping = self.category_maps[col]
            out_col = "VisitModeCode" if col == "VisitModeName" else f"{col}Code"
            out[out_col] = out[col].map(mapping).fillna(-1).astype(int)

        for col in FREQUENCY_COLS:
            out[f"{col}Freq"] = (
                out[col].map(self.frequency_maps[col]).fillna(0.0).astype(float)
            )

        out["AttractionPopularity"] = (
            out["AttractionId"].map(self._attraction_count).fillna(0.0).astype(float)
        )
        out["UserVisitCount"] = (
            out["UserId"].map(self._user_count).fillna(0.0).astype(float)
        )

        return out[feature_columns(self.task)].astype(float)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    # ------------------------------------------------------------------ #
    def save(self, path) -> None:
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path) -> "FeaturePreprocessor":
        return joblib.load(path)
