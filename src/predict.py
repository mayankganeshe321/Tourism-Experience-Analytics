"""CLI for quick predictions using the trained artifacts.

Examples:
  python -m src.predict rating --user-continent Europe --user-country "United Kingdom" --user-city London --user-region "Western Europe" --attraction-id 640 --visit-mode Couples --year 2018 --month 7
  python -m src.predict visit-mode --user-continent Europe --user-country "United Kingdom" --user-city London --user-region "Western Europe" --attraction-id 640 --year 2018 --month 7
"""

from __future__ import annotations

import argparse
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

from . import config, gbdt
from .data_pipeline import load_master
from .features import FeaturePreprocessor


def _load_models():
    models = config.MODELS_DIR
    reg_meta = joblib.load(models / "rating_metadata.joblib")
    reg_ext = "json" if reg_meta["library"] == "xgboost" else "txt"
    reg_booster = gbdt.load(reg_meta["library"], models / f"rating_regressor.{reg_ext}")
    reg_pre = FeaturePreprocessor.load(models / "rating_preprocessor.joblib")

    clf_meta = joblib.load(models / "visit_mode_metadata.joblib")
    clf_ext = "json" if clf_meta["library"] == "xgboost" else "txt"
    clf_booster = gbdt.load(clf_meta["library"], models / f"visit_mode_classifier.{clf_ext}")
    clf_pre = FeaturePreprocessor.load(models / "visit_mode_preprocessor.joblib")
    return (reg_meta, reg_booster, reg_pre), (clf_meta, clf_booster, clf_pre)


def _build_row(master: pd.DataFrame, args: argparse.Namespace, include_visit_mode: bool) -> pd.DataFrame:
    attr = master.loc[master["AttractionId"] == args.attraction_id].iloc[0]
    dt = datetime(args.year, args.month, 1)
    season_map = config.SEASON_MAP
    row = {
        "VisitYear": args.year,
        "VisitMonth": args.month,
        "MonthSin": float(np.sin(2 * np.pi * args.month / 12)),
        "MonthCos": float(np.cos(2 * np.pi * args.month / 12)),
        "Season": season_map[args.month],
        "UserContinent": args.user_continent,
        "UserRegion": args.user_region,
        "UserCountry": args.user_country,
        "UserCity": args.user_city,
        "AttractionId": int(args.attraction_id),
        "AttractionTypeId": int(attr["AttractionTypeId"]),
        "AttractionCityId": int(attr["AttractionCityId"]),
        "Attraction": attr["Attraction"],
        "AttractionType": attr["AttractionType"],
        "AttractionCity": attr["AttractionCity"],
        "UserId": -1,
    }
    if include_visit_mode:
        row["VisitModeName"] = args.visit_mode
    return pd.DataFrame([row])


def cmd_rating(args: argparse.Namespace) -> None:
    master = load_master()
    (reg_meta, reg_booster, reg_pre), _ = _load_models()
    row = _build_row(master, args, include_visit_mode=True)
    features = reg_pre.transform(row)
    pred = float(np.clip(gbdt.predict(reg_meta["library"], reg_booster, "regression", features)[0], 1, 5))
    attr = master.loc[master["AttractionId"] == args.attraction_id].iloc[0]
    print(f"Attraction: {attr['Attraction']} ({attr['AttractionCity']}, {attr['AttractionType']})")
    print(f"Predicted rating: {pred:.2f} / 5")


def cmd_visit_mode(args: argparse.Namespace) -> None:
    master = load_master()
    _, (clf_meta, clf_booster, clf_pre) = _load_models()
    row = _build_row(master, args, include_visit_mode=False)
    features = clf_pre.transform(row)
    proba = gbdt.predict_proba(clf_meta["library"], clf_booster, features)[0]
    classes = clf_meta["classes"]
    order = np.argsort(proba)[::-1]
    attr = master.loc[master["AttractionId"] == args.attraction_id].iloc[0]
    print(f"Attraction: {attr['Attraction']} ({attr['AttractionCity']}, {attr['AttractionType']})")
    print("Predicted visit mode probabilities:")
    for i in order:
        print(f"  {classes[i]}: {proba[i]:.3f}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tourism Experience Analytics CLI predictor")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--attraction-id", type=int, required=True)
        sp.add_argument("--user-continent", required=True)
        sp.add_argument("--user-region", required=True)
        sp.add_argument("--user-country", required=True)
        sp.add_argument("--user-city", required=True)
        sp.add_argument("--year", type=int, default=2018)
        sp.add_argument("--month", type=int, default=7)

    r = sub.add_parser("rating", help="Predict attraction rating")
    add_common(r)
    r.add_argument("--visit-mode", required=True, choices=["Business", "Couples", "Family", "Friends", "Solo"])
    r.set_defaults(func=cmd_rating)

    v = sub.add_parser("visit-mode", help="Predict visit mode")
    add_common(v)
    v.set_defaults(func=cmd_visit_mode)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
