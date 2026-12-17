"""Lightweight smoke test for the Tourism Experience Analytics project.

Checks imports, processed data, model artifacts, recommendation, and (optionally) the
Streamlit app via AppTest. Does NOT retrain models.

Usage:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --with-app
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    msg = f"[{status}] {name}"
    if detail:
        msg += f" - {detail}"
    print(msg)
    if not condition:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-app", action="store_true", help="Also smoke-test the Streamlit app")
    args = parser.parse_args()

    from src.config import MASTER_FILE, MODELS_DIR, REPORTS_DIR
    from src.data_pipeline import load_master
    from src.recommender import build_recommender
    from src import gbdt

    # Data
    check("processed master exists", MASTER_FILE.exists(), str(MASTER_FILE))
    master = load_master()
    check("master shape", master.shape[0] > 50000 and master.shape[1] >= 25, str(master.shape))
    required = {"UserId", "AttractionId", "Rating", "VisitMode", "AttractionCity"}
    check("required columns present", required.issubset(master.columns))

    # Artifacts
    for name in [
        "rating_regressor.json",
        "rating_preprocessor.joblib",
        "rating_metadata.joblib",
        "visit_mode_classifier.txt",
        "visit_mode_preprocessor.joblib",
        "visit_mode_metadata.joblib",
    ]:
        check(f"artifact {name}", (MODELS_DIR / name).exists())

    # Models load
    import joblib

    reg_meta = joblib.load(MODELS_DIR / "rating_metadata.joblib")
    clf_meta = joblib.load(MODELS_DIR / "visit_mode_metadata.joblib")
    reg_ext = "json" if reg_meta["library"] == "xgboost" else "txt"
    clf_ext = "json" if clf_meta["library"] == "xgboost" else "txt"
    reg_model = gbdt.load(reg_meta["library"], MODELS_DIR / f"rating_regressor.{reg_ext}")
    clf_model = gbdt.load(clf_meta["library"], MODELS_DIR / f"visit_mode_classifier.{clf_ext}")
    check("regression model loads", reg_model is not None)
    check("classification model loads", clf_model is not None)
    check("regression metadata has features", len(reg_meta.get("features", [])) > 5)
    check("classification metadata has classes", len(clf_meta.get("classes", [])) == 5)

    # Recommender
    rec = build_recommender(master)
    sample_user = next(uid for uid, idx in rec.user_index.items() if rec._user_row(uid).astype(bool).sum() >= 3)
    recs = rec.recommend_for_user(sample_user, top_n=5, method="hybrid")
    check("recommender returns rows", len(recs) == 5, f"user={sample_user}")
    recs2 = rec.recommend_for_preferences(["Beaches"], None, top_n=5, method="content")
    check("preference recommender returns rows", len(recs2) == 5)

    # Reports
    for name in ["regression_metrics.json", "classification_metrics.json", "recommendation_metrics.json"]:
        path = REPORTS_DIR / name
        check(f"report {name}", path.exists())
        data = json.loads(path.read_text(encoding="utf-8"))
        check(f"report {name} non-empty", isinstance(data, dict) and len(data) > 0)

    # CLI predictor
    import subprocess
    cli = subprocess.run(
        [sys.executable, "-m", "src.predict", "rating",
         "--user-continent", "Europe", "--user-region", "Western Europe",
         "--user-country", "United Kingdom", "--user-city", "London",
         "--attraction-id", "640", "--visit-mode", "Couples", "--year", "2018", "--month", "7"],
        cwd=ROOT, capture_output=True, text=True,
    )
    check("cli rating runs", cli.returncode == 0, (cli.stderr or cli.stdout)[-200:])
    check("cli rating output", "Predicted rating:" in cli.stdout)

    if args.with_app:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=240).run()
        check("app initial render", len(at.exception) == 0, f"exceptions={len(at.exception)}")
        at.button[0].click().run()
        check("rating predict", len(at.exception) == 0)
        at.sidebar.radio[0].set_value("Visit Mode Classifier").run()
        at.button[0].click().run()
        check("classification predict", len(at.exception) == 0)
        at.sidebar.radio[0].set_value("Attraction Recommender").run()
        for r in at.radio:
            opts = getattr(r, "options", [])
            if "New traveller" in opts:
                r.set_value("New traveller").run()
                break
        check("recommender render", len(at.exception) == 0)
        at.sidebar.radio[0].set_value("Analytics Dashboard").run()
        check("analytics render", len(at.exception) == 0)

    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
