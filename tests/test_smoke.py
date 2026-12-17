from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MASTER_FILE, MODELS_DIR
from src.data_pipeline import load_master
from src.recommender import build_recommender


class SmokeTests(unittest.TestCase):
    def test_master_dataset_loads(self):
        df = load_master()
        self.assertGreater(len(df), 50000)
        self.assertTrue({"UserId", "AttractionId", "Rating", "VisitMode"}.issubset(df.columns))

    def test_model_artifacts_exist(self):
        expected = [
            "rating_regressor.json",
            "rating_preprocessor.joblib",
            "rating_metadata.joblib",
            "visit_mode_classifier.txt",
            "visit_mode_preprocessor.joblib",
            "visit_mode_metadata.joblib",
        ]
        for name in expected:
            self.assertTrue((MODELS_DIR / name).exists(), name)

    def test_recommender_returns_results(self):
        df = load_master()
        rec = build_recommender(df)
        user = next(uid for uid in rec.user_index if rec._user_row(uid).astype(bool).sum() >= 3)
        out = rec.recommend_for_user(user, top_n=5, method="hybrid")
        self.assertEqual(len(out), 5)
        self.assertIn("Attraction", out.columns)

    def test_master_file_path(self):
        self.assertEqual(MASTER_FILE.name, "tourism_master.parquet")


if __name__ == "__main__":
    unittest.main()
