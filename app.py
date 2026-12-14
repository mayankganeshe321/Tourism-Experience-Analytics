"""Tourism Intelligence - SMART TRAVEL, PERSONALIZED DISCOVERY.

A single Streamlit application integrating:
  1. Rating Predictor           (XGBoost regression)
  2. Visit Mode Classifier      (LightGBM multiclass)
  3. Attraction Recommender     (content / collaborative / hybrid)
  4. Tourism Analytics Dashboard

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import config, gbdt
from src.data_pipeline import load_master
from src.features import FeaturePreprocessor
from src.recommender import build_recommender

st.set_page_config(
    page_title="Tourism Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODELS = config.MODELS_DIR
REPORTS = config.REPORTS_DIR
FIGURES = config.FIGURES_DIR

METHODS = {
    "Hybrid (recommended)": "hybrid",
    "Content-based": "content",
    "Collaborative": "collaborative",
}

MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June",
    7: "July", 8: "August", 9: "September", 10: "October", 11: "November", 12: "December",
}


# --------------------------------------------------------------------------- #
# Cached data / artifacts
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def get_master() -> pd.DataFrame:
    return load_master()


@st.cache_data(show_spinner=False)
def get_attraction_table() -> pd.DataFrame:
    master = get_master()
    table = (
        master.groupby("AttractionId")
        .agg(
            Attraction=("Attraction", "first"),
            AttractionType=("AttractionType", "first"),
            AttractionTypeId=("AttractionTypeId", "first"),
            AttractionCity=("AttractionCity", "first"),
            AttractionCityId=("AttractionCityId", "first"),
            AttractionCountry=("AttractionCountry", "first"),
            AttractionRegion=("AttractionRegion", "first"),
            MeanRating=("Rating", "mean"),
            Visits=("Rating", "size"),
        )
        .reset_index()
        .sort_values("Attraction")
    )
    return table


@st.cache_data(show_spinner=False)
def get_active_users(min_ratings: int = 3, limit: int = 500) -> list[int]:
    master = get_master()
    counts = master.groupby("UserId").size()
    active = counts[counts >= min_ratings].index.tolist()
    active = sorted(active)
    if len(active) > limit:
        rng = np.random.default_rng(config.RANDOM_STATE)
        active = sorted(rng.choice(active, size=limit, replace=False).tolist())
    return active


@st.cache_resource(show_spinner="Loading machine-learning models...")
def load_all_models():
    required = [
        MODELS / "rating_metadata.joblib",
        MODELS / "rating_preprocessor.joblib",
        MODELS / "visit_mode_metadata.joblib",
        MODELS / "visit_mode_preprocessor.joblib",
    ]
    missing = [str(p.name) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts: " + ", ".join(missing)
            + ". Run `python -m src.train_regression` and "
              "`python -m src.train_classification` first."
        )

    rating_meta = joblib.load(MODELS / "rating_metadata.joblib")
    rating_ext = "json" if rating_meta["library"] == "xgboost" else "txt"
    rating_booster = gbdt.load(
        rating_meta["library"], MODELS / f"rating_regressor.{rating_ext}"
    )
    rating_pre = FeaturePreprocessor.load(MODELS / "rating_preprocessor.joblib")

    clf_meta = joblib.load(MODELS / "visit_mode_metadata.joblib")
    clf_ext = "json" if clf_meta["library"] == "xgboost" else "txt"
    clf_booster = gbdt.load(
        clf_meta["library"], MODELS / f"visit_mode_classifier.{clf_ext}"
    )
    clf_pre = FeaturePreprocessor.load(MODELS / "visit_mode_preprocessor.joblib")

    return {
        "rating": (rating_booster, rating_pre, rating_meta),
        "clf": (clf_booster, clf_pre, clf_meta),
    }


@st.cache_resource(show_spinner="Preparing the recommendation engine...")
def get_recommender():
    return build_recommender(get_master())


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict:
    path = REPORTS / name
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def build_input_frame(
    continent: str,
    region: str,
    country: str,
    city: str,
    year: int,
    month: int,
    attraction_id: int,
    attraction_table: pd.DataFrame,
    visit_mode: str | None = None,
) -> pd.DataFrame:
    row = attraction_table.loc[attraction_table["AttractionId"] == attraction_id].iloc[0]
    record = {
        "UserId": -1,
        "UserContinent": continent,
        "UserRegion": region,
        "UserCountry": country,
        "UserCity": city,
        "VisitYear": int(year),
        "VisitMonth": int(month),
        "MonthSin": np.sin(2 * np.pi * month / 12.0),
        "MonthCos": np.cos(2 * np.pi * month / 12.0),
        "Season": config.SEASON_MAP[int(month)],
        "AttractionId": int(attraction_id),
        "AttractionTypeId": int(row["AttractionTypeId"]),
        "AttractionCityId": int(row["AttractionCityId"]),
    }
    if visit_mode is not None:
        record["VisitModeName"] = visit_mode
    return pd.DataFrame([record])


def generate_location_inputs(master: pd.DataFrame, key_prefix: str):
    """Render dependent continent -> region -> country -> city selectors."""
    c1, c2 = st.columns(2)
    with c1:
        continents = sorted(master["UserContinent"].unique())
        continent = st.selectbox("Continent", continents, key=f"{key_prefix}_continent")
    regions = sorted(master.loc[master["UserContinent"] == continent, "UserRegion"].unique())
    with c2:
        region = st.selectbox("Region", regions, key=f"{key_prefix}_region")

    countries = sorted(
        master.loc[
            (master["UserContinent"] == continent) & (master["UserRegion"] == region),
            "UserCountry",
        ].unique()
    )
    c3, c4 = st.columns(2)
    with c3:
        country = st.selectbox("Country", countries, key=f"{key_prefix}_country")
    cities = sorted(
        master.loc[
            (master["UserCountry"] == country) & (master["UserCity"].notna()),
            "UserCity",
        ].unique()
    )
    city_options = ["Unknown"] + [c for c in cities if c != "Unknown"]
    with c4:
        city = st.selectbox("City", city_options, key=f"{key_prefix}_city")
    return continent, region, country, city


def attraction_selector(attraction_table: pd.DataFrame, key_prefix: str) -> int:
    labels = {
        f"{row.Attraction}  -  {row.AttractionType} ({row.AttractionCity})": int(row.AttractionId)
        for row in attraction_table.itertuples(index=False)
    }
    labels = dict(sorted(labels.items()))
    choice = st.selectbox("Attraction", list(labels.keys()), key=f"{key_prefix}_attraction")
    return labels[choice]


def render_attraction_card(attraction_table: pd.DataFrame, attraction_id: int) -> None:
    row = attraction_table.loc[attraction_table["AttractionId"] == attraction_id].iloc[0]
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-title">{row['Attraction']}</div>
            <div class="info-sub">{row['AttractionType']} &middot; {row['AttractionCity']}, {row['AttractionCountry']}</div>
            <div class="info-metrics">
                <span>Historical mean rating <b>{row['MeanRating']:.2f}</b></span>
                <span>Recorded visits <b>{int(row['Visits']):,}</b></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Module 1: Rating Predictor
# --------------------------------------------------------------------------- #
def rating_predictor(models, master, attraction_table) -> None:
    st.header("01  Rating Predictor")
    st.caption("Estimate the rating a visitor is likely to give an attraction.")

    left, right = st.columns([1.1, 1])
    with left:
        continent, region, country, city = generate_location_inputs(master, "rating")
        c1, c2, c3 = st.columns(3)
        with c1:
            visit_mode = st.selectbox(
                "Visit mode", ["Business", "Couples", "Family", "Friends", "Solo"]
            )
        with c2:
            year = st.selectbox("Year", list(range(2022, 2012, -1)))
        with c3:
            month = st.selectbox(
                "Month", list(MONTH_NAMES.keys()), format_func=lambda m: MONTH_NAMES[m]
            )
        attraction_id = attraction_selector(attraction_table, "rating")
        predict = st.button("Predict rating", type="primary", width="stretch")

    with right:
        render_attraction_card(attraction_table, attraction_id)
        if predict:
            booster, pre, meta = models["rating"]
            frame = build_input_frame(
                continent, region, country, city, year, month,
                attraction_id, attraction_table, visit_mode=visit_mode,
            )
            features = pre.transform(frame)
            score = float(np.clip(gbdt.predict(meta["library"], booster, "regression", features)[0], 1, 5))

            st.markdown("### Predicted rating")
            st.metric("Expected satisfaction", f"{score:.2f} / 5", f"{score - 4.1577:+.2f} vs overall mean")
            st.progress(score / 5.0)
            if score >= 4.3:
                st.success("Likely to be a highly satisfying visit.")
            elif score >= 3.8:
                st.info("Expected to be a generally positive visit.")
            else:
                st.warning("Risk of a below-average experience - consider managing expectations.")
        else:
            st.info("Set the traveller profile and press **Predict rating**.")


# --------------------------------------------------------------------------- #
# Module 2: Visit Mode Classifier
# --------------------------------------------------------------------------- #
def visit_mode_classifier(models, master, attraction_table) -> None:
    st.header("02  Visit Mode Classifier")
    st.caption("Predict whether a traveller is likely to visit as Couples, Family, Friends, Solo or Business.")

    left, right = st.columns([1.1, 1])
    with left:
        continent, region, country, city = generate_location_inputs(master, "clf")
        c1, c2 = st.columns(2)
        with c1:
            year = st.selectbox("Year", list(range(2022, 2012, -1)), key="clf_year")
        with c2:
            month = st.selectbox(
                "Month", list(MONTH_NAMES.keys()),
                format_func=lambda m: MONTH_NAMES[m], key="clf_month",
            )
        attraction_id = attraction_selector(attraction_table, "clf")
        predict = st.button("Predict visit mode", type="primary", width="stretch")

    with right:
        render_attraction_card(attraction_table, attraction_id)
        if predict:
            booster, pre, meta = models["clf"]
            frame = build_input_frame(
                continent, region, country, city, year, month, attraction_id, attraction_table
            )
            features = pre.transform(frame)
            proba = gbdt.predict_proba(meta["library"], booster, features)[0]
            classes = meta["classes"]
            best = int(np.argmax(proba))

            st.markdown("### Predicted visit mode")
            st.metric("Most likely mode", classes[best], f"{proba[best] * 100:.1f}% confidence")

            proba_df = (
                pd.DataFrame({"Visit mode": classes, "Probability": proba})
                .sort_values("Probability", ascending=True)
            )
            fig = px.bar(
                proba_df, x="Probability", y="Visit mode", orientation="h",
                color="Probability", color_continuous_scale="Teal",
                text=proba_df["Probability"].map(lambda v: f"{v * 100:.1f}%"),
            )
            fig.update_layout(
                height=320, margin=dict(l=0, r=0, t=10, b=0),
                coloraxis_showscale=False, xaxis_tickformat=".0%",
                xaxis_title="Probability", yaxis_title="",
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Set the traveller profile and press **Predict visit mode**.")


# --------------------------------------------------------------------------- #
# Module 3: Attraction Recommender
# --------------------------------------------------------------------------- #
def recommender_module(master, attraction_table) -> None:
    st.header("03  Attraction Recommender")
    st.caption("Discover attractions aligned with a traveller's history and preferences.")

    recommender = get_recommender()

    c1, c2, c3 = st.columns(3)
    with c1:
        method_label = st.selectbox("Recommendation strategy", list(METHODS.keys()))
    with c2:
        profile_type = st.radio("Traveller profile", ["Existing traveller", "New traveller"], horizontal=False)
    with c3:
        top_n = st.slider("Number of recommendations", 5, 15, 10)

    method = METHODS[method_label]

    if profile_type == "Existing traveller":
        users = get_active_users()
        user_id = st.selectbox("Select a traveller (with at least 3 visits)", users)
        history = (
            master.loc[master["UserId"] == user_id]
            .sort_values("Rating", ascending=False)
            .drop_duplicates("AttractionId")
        )
        with st.expander(f"View history for traveller {user_id} ({len(history)} attractions)"):
            st.dataframe(
                history[["Attraction", "AttractionType", "AttractionCity", "Rating"]]
                .reset_index(drop=True),
                width="stretch", hide_index=True,
            )
        recs = recommender.recommend_for_user(user_id, top_n=top_n, method=method)
    else:
        c1, c2 = st.columns(2)
        with c1:
            types = sorted(attraction_table["AttractionType"].unique())
            preferred_types = st.multiselect("Preferred attraction types", types, default=["Beaches"])
        with c2:
            cities = sorted(attraction_table["AttractionCity"].unique())
            preferred_city = st.selectbox("Preferred city (optional)", ["Any"] + cities)
        preferred_city = None if preferred_city == "Any" else preferred_city
        recs = recommender.recommend_for_preferences(
            preferred_types=preferred_types,
            preferred_city=preferred_city,
            top_n=top_n,
            method=method,
        )

    st.markdown(f"### Top {len(recs)} recommendations")
    if recs.empty:
        st.warning("No recommendations available for this profile.")
    else:
        display = recs.copy()
        display.insert(0, "Rank", range(1, len(display) + 1))
        display = display.rename(
            columns={
                "Attraction": "Attraction", "AttractionType": "Type",
                "AttractionCity": "City", "MeanRating": "Mean rating",
                "Visits": "Visits", "Score": "Match score",
            }
        )
        st.dataframe(
            display[["Rank", "Attraction", "Type", "City", "Mean rating", "Visits", "Match score"]],
            width="stretch", hide_index=True,
        )
        fig = px.bar(
            recs.iloc[::-1], x="Score", y="Attraction", orientation="h",
            color="MeanRating", color_continuous_scale="Viridis",
            labels={"Score": "Match score", "MeanRating": "Mean rating"},
        )
        fig.update_layout(height=max(300, 34 * len(recs)), margin=dict(l=0, r=0, t=10, b=0),
                          yaxis_title="", coloraxis_colorbar_title="Rating")
        st.plotly_chart(fig, width="stretch")

    with st.expander("Find attractions similar to a given attraction"):
        anchor = attraction_selector(attraction_table, "similar")
        similar = recommender.similar_attractions(anchor, top_n=top_n)
        st.dataframe(
            similar[["Attraction", "AttractionType", "AttractionCity", "MeanRating", "Score"]]
            .rename(columns={"AttractionType": "Type", "AttractionCity": "City",
                             "MeanRating": "Mean rating", "Score": "Similarity"}),
            width="stretch", hide_index=True,
        )


# --------------------------------------------------------------------------- #
# Module 4: Analytics Dashboard
# --------------------------------------------------------------------------- #
def analytics_dashboard(master) -> None:
    st.header("04  Tourism Analytics Dashboard")
    st.caption("Explore visitor demographics, attraction popularity and travel patterns.")

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Visits", f"{len(master):,}")
    k2.metric("Travellers", f"{master['UserId'].nunique():,}")
    k3.metric("Attractions", f"{master['AttractionId'].nunique()}")
    k4.metric("Mean rating", f"{master['Rating'].mean():.2f}")
    k5.metric("Countries", f"{master['UserCountry'].nunique()}")

    st.markdown("---")
    f1, f2 = st.columns([2, 1])
    with f1:
        continents = sorted(master["UserContinent"].unique())
        selected = st.multiselect("Filter by continent", continents, default=continents)
    with f2:
        years = sorted(master["VisitYear"].unique())
        year_range = st.slider("Year range", min(years), max(years), (min(years), max(years)))

    filtered = master[
        master["UserContinent"].isin(selected)
        & master["VisitYear"].between(year_range[0], year_range[1])
    ]
    if filtered.empty:
        st.warning("No records match the selected filters.")
        return

    c1, c2 = st.columns(2)
    with c1:
        monthly = filtered.groupby("VisitMonth").size().reindex(range(1, 13), fill_value=0)
        fig = px.line(
            x=[MONTH_NAMES[m] for m in monthly.index], y=monthly.values, markers=True,
            labels={"x": "Month", "y": "Visits"}, title="Visits by Month",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")
    with c2:
        mode = filtered["VisitModeName"].value_counts()
        fig = px.pie(
            names=mode.index, values=mode.values, title="Visit Mode Mix", hole=0.45,
        )
        fig.update_layout(margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        top = filtered["Attraction"].value_counts().head(10).sort_values()
        fig = px.bar(
            x=top.values, y=top.index, orientation="h", title="Top 10 Attractions by Visits",
            labels={"x": "Visits", "y": ""}, color=top.values, color_continuous_scale="Viridis",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
    with c4:
        by_type = (
            filtered.groupby("AttractionType")["Rating"].mean().sort_values().tail(12)
        )
        fig = px.bar(
            x=by_type.values, y=by_type.index, orientation="h",
            title="Mean Rating by Attraction Type", labels={"x": "Mean rating", "y": ""},
            color=by_type.values, color_continuous_scale="Teal",
        )
        fig.update_layout(margin=dict(l=0, r=0, t=40, b=0), coloraxis_showscale=False,
                          xaxis_range=[3.3, 5.0])
        st.plotly_chart(fig, width="stretch")

    with st.expander("Full EDA gallery (static charts)"):
        figure_files = sorted(FIGURES.glob("*.png"))
        if not figure_files:
            st.info("No figures found. Run `python -m src.eda` to generate them.")
        else:
            cols = st.columns(2)
            for i, path in enumerate(figure_files):
                with cols[i % 2]:
                    st.image(str(path), caption=path.stem.replace("_", " ").title(),
                             width="stretch")

    st.markdown("---")
    st.subheader("Model performance")
    regression = load_json("regression_metrics.json")
    classification = load_json("classification_metrics.json")
    recommendation = load_json("recommendation_metrics.json")

    c1, c2 = st.columns(2)
    with c1:
        if regression.get("holdout"):
            st.markdown("**Rating regression (hold-out)**")
            st.dataframe(
                pd.DataFrame(regression["holdout"]).round(4),
                width="stretch", hide_index=True,
            )
            st.caption(f"Best model: {regression.get('best_model', 'n/a')}")
    with c2:
        if classification.get("holdout"):
            st.markdown("**Visit-mode classification (hold-out)**")
            cols = ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]
            available = [c for c in cols if c in classification["holdout"][0]]
            st.dataframe(
                pd.DataFrame(classification["holdout"])[available].round(4),
                width="stretch", hide_index=True,
            )
            st.caption(f"Best model: {classification.get('best_model', 'n/a')}")

    if recommendation:
        ranking = recommendation.get("ranking", {})
        cf = recommendation.get("cf_rating_prediction", {})
        k = ranking.get("k", 10)
        r1, r2, r3 = st.columns(3)
        r1.metric("Recommender RMSE", f"{cf.get('RMSE', float('nan')):.3f}")
        r2.metric(f"Precision@{k}", f"{ranking.get(f'precision@{k}', 0):.3f}")
        r3.metric("MAP", f"{ranking.get('MAP', 0):.3f}")


# --------------------------------------------------------------------------- #
# Layout / entry point
# --------------------------------------------------------------------------- #
def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
            .hero {
                background: linear-gradient(120deg, #0f4c5c 0%, #2a9d8f 55%, #e9c46a 130%);
                padding: 1.6rem 2rem; border-radius: 16px; color: white; margin-bottom: 1.2rem;
            }
            .hero h1 {margin: 0; font-size: 2.1rem; letter-spacing: 0.5px;}
            .hero p {margin: 0.35rem 0 0 0; opacity: 0.92;}
            .info-card {
                background: #f6f9f8; border: 1px solid #dce7e4; border-radius: 14px;
                padding: 1rem 1.2rem; margin-bottom: 1rem;
            }
            .info-title {font-size: 1.2rem; font-weight: 700; color: #0f4c5c;}
            .info-sub {color: #526462; margin: 0.15rem 0 0.6rem 0;}
            .info-metrics {display: flex; gap: 1.6rem; color: #33403f; font-size: 0.92rem;}
            .info-metrics b {color: #0f4c5c;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()
    st.markdown(
        """
        <div class="hero">
            <h1>Tourism Intelligence</h1>
            <p>Smart travel &middot; Personalized discovery &middot; Data-driven decisions</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    master = get_master()
    attraction_table = get_attraction_table()

    st.sidebar.title("Navigation")
    module = st.sidebar.radio(
        "Choose a module",
        [
            "Rating Predictor",
            "Visit Mode Classifier",
            "Attraction Recommender",
            "Analytics Dashboard",
        ],
    )
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"{len(master):,} visits - {master['UserId'].nunique():,} travellers - "
        f"{master['AttractionId'].nunique()} attractions"
    )
    st.sidebar.caption("Models: XGBoost + LightGBM (native APIs)")

    if module == "Analytics Dashboard":
        analytics_dashboard(master)
        return

    try:
        models = load_all_models()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    if module == "Rating Predictor":
        rating_predictor(models, master, attraction_table)
    elif module == "Visit Mode Classifier":
        visit_mode_classifier(models, master, attraction_table)
    else:
        recommender_module(master, attraction_table)


if __name__ == "__main__":
    main()
