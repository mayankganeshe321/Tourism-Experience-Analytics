# App Guide - Tourism Intelligence (Streamlit)

Run: `streamlit run app.py` (or `run_app.cmd`). The app has four modules selectable in the sidebar.

## Module 1 - Rating Predictor
- Inputs: traveller profile (continent/region/country/city), attraction, visit mode, year, month.
- Output: expected satisfaction (1-5), shown as a metric and gauge.
- Model: XGBoost regressor loaded via `models/rating_metadata.joblib` + `rating_regressor.json`.

## Module 2 - Visit Mode Classifier
- Inputs: traveller profile, attraction, year, month.
- Output: most likely visit mode plus a probability breakdown across Business/Couples/Family/Friends/Solo.
- Model: LightGBM classifier (`models/visit_mode_classifier.txt`).

## Module 3 - Attraction Recommender
- Strategy selector: Hybrid (recommended) / Content-based / Collaborative.
- Existing traveller: choose an active user, inspect history, get top-N with match scores.
- New traveller: choose preferred types and optional city, get top-N recommendations.
- Similar attractions: pick a seed attraction to see nearest neighbours.
- Recommender is built in memory from the master dataset.

## Module 4 - Analytics Dashboard
- KPI tiles (visits, travellers, attractions, mean rating, countries).
- Published model metrics (RMSE, Precision@10, MAP).
- Visits by year, visit-mode mix, top attractions/types, geography and EDA figure gallery.

## Screenshot checklist (for report / presentation)
1. Sidebar + hero header (landing view).
2. Rating Predictor with a filled form and predicted score.
3. Visit Mode Classifier probability chart.
4. Recommender: existing-traveller history + top-10 table/chart.
5. Recommender: new-traveller preferences.
6. Analytics dashboard KPI row.
7. Analytics dashboard charts/EDA gallery.

Save screenshots under `reports/screenshots/` using names such as
`01_home.png`, `02_rating.png`, `03_visit_mode.png`, `04_recommender_existing.png`,
`05_recommender_new.png`, `06_dashboard_kpis.png`, `07_dashboard_charts.png`.

## Smoke test
`python scripts/smoke_test.py --with-app` exercises all four modules headlessly with Streamlit `AppTest`.
