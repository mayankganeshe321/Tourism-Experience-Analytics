"""Exploratory data analysis: generate and save charts + a summary of insights.

Run with::

    python -m src.eda
"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config
from .data_pipeline import load_master

sns.set_theme(style="whitegrid", palette="viridis")
FIGS = config.FIGURES_DIR
DPI = 140


def _save(fig, name: str) -> None:
    path = FIGS / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", path.name)


def plot_demographics(master: pd.DataFrame) -> None:
    users = master.drop_duplicates("UserId")

    fig, ax = plt.subplots(figsize=(7, 4))
    counts = users["UserContinent"].value_counts()
    sns.barplot(x=counts.values, y=counts.index, ax=ax)
    ax.set_title("Users by Continent")
    ax.set_xlabel("Number of users")
    ax.set_ylabel("")
    _save(fig, "users_by_continent")

    fig, ax = plt.subplots(figsize=(8, 5))
    top = users["UserCountry"].value_counts().head(12)
    sns.barplot(x=top.values, y=top.index, ax=ax)
    ax.set_title("Top 12 User Countries")
    ax.set_xlabel("Number of users")
    ax.set_ylabel("")
    _save(fig, "top_user_countries")


def plot_visit_modes(master: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    order = master["VisitModeName"].value_counts().index
    sns.countplot(data=master, y="VisitModeName", order=order, ax=ax)
    ax.set_title("Distribution of Visit Modes")
    ax.set_xlabel("Number of visits")
    ax.set_ylabel("")
    _save(fig, "visit_mode_distribution")

    share = pd.crosstab(master["UserContinent"], master["VisitModeName"], normalize="index")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    share.plot(kind="barh", stacked=True, ax=ax, colormap="viridis")
    ax.set_title("Visit-Mode Mix by Continent")
    ax.set_xlabel("Share of visits")
    ax.set_ylabel("")
    ax.legend(title="Visit mode", bbox_to_anchor=(1.02, 1), loc="upper left")
    _save(fig, "visit_mode_by_continent")


def plot_ratings(master: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.countplot(data=master, x="Rating", ax=ax, color="#2a9d8f")
    ax.set_title("Rating Distribution")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of visits")
    _save(fig, "rating_distribution")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=master, x="VisitModeName", y="Rating", ax=ax)
    ax.set_title("Rating by Visit Mode")
    ax.set_xlabel("")
    ax.set_ylabel("Rating")
    _save(fig, "rating_by_visit_mode")

    per_attr = (
        master.groupby("Attraction")["Rating"].agg(["mean", "count"])
        .sort_values("mean")
    )
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.barplot(x=per_attr["mean"].values, y=per_attr.index, ax=ax)
    ax.set_title("Mean Rating per Attraction")
    ax.set_xlabel("Mean rating")
    ax.set_ylabel("")
    ax.axvline(master["Rating"].mean(), color="red", ls="--", label="Overall mean")
    ax.legend()
    _save(fig, "mean_rating_by_attraction")


def plot_attractions(master: pd.DataFrame) -> None:
    top = master["Attraction"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=top.values, y=top.index, ax=ax)
    ax.set_title("Top 15 Most Visited Attractions")
    ax.set_xlabel("Number of visits")
    ax.set_ylabel("")
    _save(fig, "top_attractions")

    by_type = (
        master.groupby("AttractionType")
        .agg(visits=("Rating", "size"), mean_rating=("Rating", "mean"))
        .sort_values("visits", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(x=by_type["visits"].values, y=by_type.index, ax=ax)
    ax.set_title("Visits by Attraction Type")
    ax.set_xlabel("Number of visits")
    ax.set_ylabel("")
    _save(fig, "visits_by_attraction_type")

    fig, ax = plt.subplots(figsize=(9, 6))
    ordered = by_type.sort_values("mean_rating")
    sns.barplot(x=ordered["mean_rating"].values, y=ordered.index, ax=ax, color="#e76f51")
    ax.set_title("Mean Rating by Attraction Type")
    ax.set_xlabel("Mean rating")
    ax.set_ylabel("")
    ax.axvline(master["Rating"].mean(), color="black", ls="--")
    _save(fig, "mean_rating_by_attraction_type")


def plot_temporal(master: pd.DataFrame) -> None:
    yearly = master.groupby("VisitYear").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    yearly.plot(marker="o", ax=ax, color="#264653")
    ax.set_title("Visits per Year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of visits")
    _save(fig, "visits_per_year")

    monthly = master.groupby("VisitMonth").size()
    fig, ax = plt.subplots(figsize=(8, 4))
    monthly.plot(marker="o", ax=ax, color="#2a9d8f")
    ax.set_title("Visits by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of visits")
    ax.set_xticks(range(1, 13))
    _save(fig, "visits_per_month")


def plot_correlation(master: pd.DataFrame) -> None:
    numeric = master[["VisitYear", "VisitMonth", "VisitMode", "Rating"]].copy()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation of Numeric Features")
    _save(fig, "correlation_heatmap")


def build_summary(master: pd.DataFrame) -> dict:
    users = master.drop_duplicates("UserId")
    summary = {
        "rows": int(len(master)),
        "users": int(master["UserId"].nunique()),
        "attractions": int(master["AttractionId"].nunique()),
        "attraction_types": int(master["AttractionType"].nunique()),
        "countries": int(users["UserCountry"].nunique()),
        "mean_rating": round(float(master["Rating"].mean()), 4),
        "rating_std": round(float(master["Rating"].std()), 4),
        "visit_mode_share": master["VisitModeName"].value_counts(normalize=True).round(4).to_dict(),
        "top_attractions_by_visits": master["Attraction"].value_counts().head(10).to_dict(),
        "top_countries_by_users": users["UserCountry"].value_counts().head(10).to_dict(),
        "mean_rating_by_mode": master.groupby("VisitModeName")["Rating"].mean().round(4).to_dict(),
        "visits_by_year": master.groupby("VisitYear").size().to_dict(),
    }
    with open(config.REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    return summary


def main() -> None:
    master = load_master()
    plot_demographics(master)
    plot_visit_modes(master)
    plot_ratings(master)
    plot_attractions(master)
    plot_temporal(master)
    plot_correlation(master)
    summary = build_summary(master)
    print("\nEDA summary:")
    print(json.dumps(summary, indent=2, default=float))
    print(f"\nFigures saved to {FIGS}")


if __name__ == "__main__":
    main()
