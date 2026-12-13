"""Data loading, cleaning, and consolidation.

Builds a single analytics/master table by joining the transaction, user,
attraction (item), and all geographic lookup tables.

Run directly to regenerate the processed dataset::

    python -m src.data_pipeline
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def load_raw() -> dict[str, pd.DataFrame]:
    """Load every raw Excel sheet into a dict of DataFrames."""
    return {
        name: pd.read_excel(config.RAW_DIR / fname)
        for name, fname in config.RAW_FILES.items()
    }


def _clean_city(city: pd.DataFrame) -> pd.DataFrame:
    """Clean the city lookup table.

    - The literal marker ``"-"`` and missing names are treated as "Unknown".
    - Keep the raw CountryId so it can be joined downstream.
    """
    city = city.copy()
    city["CityName"] = city["CityName"].astype("object")
    city.loc[city["CityName"].isna(), "CityName"] = "Unknown"
    city.loc[city["CityName"].astype(str).str.strip() == "-", "CityName"] = "Unknown"
    city["CityName"] = city["CityName"].astype(str).str.strip()
    return city


def build_city_geo(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return a city table enriched with country, region and continent names."""
    continent = raw["continent"].rename(columns={"Continent": "Continent"})
    region = raw["region"].rename(columns={"Region": "Region"})
    country = raw["country"].rename(columns={"Country": "Country"})
    city = _clean_city(raw["city"])

    city_geo = (
        city[["CityId", "CityName", "CountryId"]]
        .merge(country[["CountryId", "Country", "RegionId"]], on="CountryId", how="left")
        .merge(region[["RegionId", "Region", "ContinentId"]], on="RegionId", how="left")
        .merge(continent[["ContinentId", "Continent"]], on="ContinentId", how="left")
    )
    for col in ("Country", "Region", "Continent"):
        city_geo[col] = city_geo[col].fillna("Unknown")
    return city_geo


def build_user_geo(raw: dict[str, pd.DataFrame], city_geo: pd.DataFrame) -> pd.DataFrame:
    """User demographics keyed by UserId with readable geography names."""
    user = raw["user"].copy()
    user["CityId"] = user["CityId"].astype("Int64")

    lookup = city_geo.rename(
        columns={
            "CityId": "CityId",
            "CityName": "UserCity",
            "Country": "UserCountry",
            "Region": "UserRegion",
            "Continent": "UserContinent",
        }
    )[["CityId", "UserCity", "UserCountry", "UserRegion", "UserContinent"]]

    user_geo = user.merge(lookup, on="CityId", how="left")
    for col in ("UserCity", "UserCountry", "UserRegion", "UserContinent"):
        user_geo[col] = user_geo[col].fillna("Unknown")
    return user_geo[["UserId", "ContinentId", "RegionId", "CountryId", "CityId",
                     "UserCity", "UserCountry", "UserRegion", "UserContinent"]]


def build_attraction_geo(raw: dict[str, pd.DataFrame], city_geo: pd.DataFrame) -> pd.DataFrame:
    """Attraction table enriched with type and geographic names.

    The raw item table uses local attraction-city codes 1/2/3 (Bali, Malang,
    Yogyakarta) that collide with unrelated global city ids. They are remapped
    to the canonical City entries so the location join is correct.
    """
    item = raw["item"].copy()
    item["AttractionCityId"] = item["AttractionCityId"].replace(
        config.ATTRACTION_CITY_ID_FIX
    )
    typ = raw["type"].rename(columns={"AttractionType": "AttractionType"})

    lookup = city_geo.rename(
        columns={
            "CityId": "AttractionCityId",
            "CityName": "AttractionCity",
            "Country": "AttractionCountry",
            "Region": "AttractionRegion",
            "Continent": "AttractionContinent",
        }
    )[["AttractionCityId", "AttractionCity", "AttractionCountry",
       "AttractionRegion", "AttractionContinent"]]

    attr = (
        item.merge(typ, on="AttractionTypeId", how="left")
        .merge(lookup, on="AttractionCityId", how="left")
    )
    for col in ("AttractionCity", "AttractionCountry", "AttractionRegion", "AttractionContinent"):
        attr[col] = attr[col].fillna("Unknown")
    return attr


def build_master(raw: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Build the cleaned, consolidated master dataset."""
    if raw is None:
        raw = load_raw()

    city_geo = build_city_geo(raw)
    user_geo = build_user_geo(raw, city_geo)
    attr_geo = build_attraction_geo(raw, city_geo)

    mode_map = raw["mode"].set_index("VisitModeId")["VisitMode"].to_dict()

    tx = raw["transaction"].copy()

    master = (
        tx.merge(user_geo, on="UserId", how="left")
        .merge(
            attr_geo[
                [
                    "AttractionId",
                    "AttractionCityId",
                    "AttractionTypeId",
                    "Attraction",
                    "AttractionAddress",
                    "AttractionType",
                    "AttractionCity",
                    "AttractionCountry",
                    "AttractionRegion",
                    "AttractionContinent",
                ]
            ],
            on="AttractionId",
            how="left",
        )
    )

    # --- Basic cleaning / validation -------------------------------------
    master = master.drop_duplicates()
    master["Rating"] = pd.to_numeric(master["Rating"], errors="coerce")
    master = master[master["Rating"].between(1, 5)].copy()

    master["VisitModeName"] = master["VisitMode"].map(mode_map)
    master["VisitModeName"] = master["VisitModeName"].fillna("Unknown")

    # --- Derived temporal features ---------------------------------------
    master["VisitDate"] = pd.to_datetime(
        dict(year=master["VisitYear"], month=master["VisitMonth"], day=1)
    )
    master["Quarter"] = master["VisitMonth"].map(lambda m: (int(m) - 1) // 3 + 1)
    master["Season"] = master["VisitMonth"].map(config.SEASON_MAP)
    master["MonthSin"] = np.sin(2 * np.pi * master["VisitMonth"] / 12.0)
    master["MonthCos"] = np.cos(2 * np.pi * master["VisitMonth"] / 12.0)

    return master.reset_index(drop=True)


def save_master(master: pd.DataFrame) -> None:
    """Persist the processed dataset as parquet (fast) and CSV (deliverable)."""
    master.to_parquet(config.MASTER_FILE, index=False)
    master.to_csv(config.MASTER_CSV, index=False)


def load_master() -> pd.DataFrame:
    """Load the processed master table, building it if it does not exist."""
    if config.MASTER_FILE.exists():
        return pd.read_parquet(config.MASTER_FILE)
    master = build_master()
    save_master(master)
    return master


def data_quality_report(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarise shape, missing values and duplicates for each raw table."""
    rows = []
    for name, df in raw.items():
        rows.append(
            {
                "Table": name,
                "Rows": int(df.shape[0]),
                "Columns": int(df.shape[1]),
                "MissingValues": int(df.isna().sum().sum()),
                "DuplicateRows": int(df.duplicated().sum()),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raw = load_raw()
    print("Raw tables:")
    print(data_quality_report(raw).to_string(index=False))

    master = build_master(raw)
    save_master(master)
    print(f"\nMaster dataset: {master.shape[0]:,} rows x {master.shape[1]} columns")
    print(f"Saved -> {config.MASTER_FILE}")
    print(f"Saved -> {config.MASTER_CSV}")
    print("\nColumns:")
    print(list(master.columns))
