# Data Dictionary - Tourism Experience Analytics

## 1. Raw source tables (`data/raw/*.xlsx`)

| Table | Rows | Columns (dtypes) | Key notes |
|---|---:|---|---|
| `Transaction.xlsx` | 52,930 | `TransactionId`, `UserId`, `VisitYear`, `VisitMonth`, `VisitMode`, `AttractionId`, `Rating` | Fact table. `Rating` is the regression target (1-5). `VisitMode` is a code (1-5). |
| `User.xlsx` | 33,530 | `UserId`, `ContinentId`, `RegionId`, `CountryId`, `CityId` | Traveller dimension. `CityId` has 4 missing values. |
| `City.xlsx` | 9,143 | `CityId`, `CityName`, `CountryId` | Reference city -> country. |
| `Item.xlsx` | 30 | `AttractionId`, `AttractionCityId`, `AttractionTypeId`, `Attraction`, `AttractionAddress` | Attraction catalog. `AttractionCityId` is a **local 1/2/3 code**, not a global `CityId`. |
| `Type.xlsx` | 17 | `AttractionTypeId`, `AttractionType` | Attraction category. |
| `Mode.xlsx` | 6 | `VisitModeId`, `VisitMode` | Visit-mode labels (includes placeholder id 0 `-`). |
| `Region.xlsx` | 22 | `Region`, `RegionId`, `ContinentId` | Region -> continent. |
| `Country.xlsx` | 165 | `CountryId`, `Country`, `RegionId` | Country -> region. |
| `Continent.xlsx` | 6 | `ContinentId`, `Continent` | Continent labels (includes placeholder id 0 `-`). |

Placeholder rows with id `0` and label `-` exist in several dimensions and are cleaned/treated as unknown during merging.

## 2. Processed master dataset

File: `data/processed/tourism_master.parquet` (also `.csv`), **52,930 rows x 30 columns**.

### Identifiers & time
| Column | dtype | description |
|---|---|---|
| `TransactionId` | int64 | Unique visit id. |
| `UserId` | int64 | Traveller id (joins `User`). |
| `VisitYear` | int64 | Year of visit (2013-2022). |
| `VisitMonth` | int64 | Month of visit (1-12). |
| `VisitDate` | datetime64 | First day of visit month (derived). |
| `Quarter` | int64 | Calendar quarter (derived). |
| `Season` | str | Meteorological season (derived): Winter/Spring/Summer/Autumn. |
| `MonthSin`, `MonthCos` | float64 | Cyclical month encoding (derived). |

### Visit / attraction
| Column | dtype | description |
|---|---|---|
| `VisitMode` | int64 | Raw visit-mode code. |
| `VisitModeName` | str | Visit-mode label: Business, Couples, Family, Friends, Solo. **Classification target.** |
| `AttractionId` | int64 | Attraction id (joins `Item`). |
| `Rating` | int64 | Visit rating 1-5. **Regression target.** |
| `Attraction` | str | Attraction name. |
| `AttractionAddress` | str | Attraction address. |
| `AttractionTypeId` | int64 | Attraction type id. |
| `AttractionType` | str | Attraction category. |
| `AttractionCityId` | int64 | **Remapped** canonical city id (see data-quality note). |
| `AttractionCity` | str | Attraction city name (Bali, Malang, Yogyakarta). |
| `AttractionCountry` | str | Attraction country (Indonesia). |
| `AttractionRegion` | str | Attraction region (Southeast Asia). |
| `AttractionContinent` | str | Attraction continent (Asia). |

### User geography
| Column | dtype | description |
|---|---|---|
| `ContinentId`, `RegionId`, `CountryId`, `CityId` | int64/Int64 | Raw user location ids. |
| `UserCity` | str | User city name (from `City`). |
| `UserCountry` | str | User country name. |
| `UserRegion` | str | User region name. |
| `UserContinent` | str | User continent name. |

## 3. Engineered model features

Feature lists live in `src/features.py` (`REGRESSION_FEATURES`, `CLASSIFICATION_FEATURES`).

| Feature | Source |
|---|---|
| `VisitYear`, `VisitMonth`, `MonthSin`, `MonthCos` | temporal / cyclical |
| `UserContinentCode`, `UserRegionCode`, `SeasonCode` | label-encoded categorical (fit on train) |
| `UserCountryFreq`, `UserCityFreq` | frequency encoding (fit on train) |
| `AttractionId`, `AttractionTypeId`, `AttractionCityId` | direct identifiers for attraction-level effects |
| `AttractionPopularity` | number of visits per attraction (fit on train) |
| `UserVisitCount` | number of visits per user (fit on train) |
| `VisitModeCode` | label-encoded `VisitModeName` (**regression only**) |

Preprocessing is implemented from scratch (no scikit-learn) and saved with each model as `*_preprocessor.joblib`.

## 4. Data-quality notes

1. **Attraction city code collision** - `Item.AttractionCityId` values `1/2/3` do not match global `City` ids (which are African cities). Attraction addresses all point to Bali/Malang/Yogyakarta, Indonesia, so codes are remapped via `config.ATTRACTION_CITY_ID_FIX = {1: 3013, 2: 3156, 3: 3296}`.
2. **Placeholder ids (0 / `-`)** - unknown continent/region/country/mode rows exist; they are treated as unknown and encoded with a fallback code (`-1`) at transform time.
3. **Missing user city ids** - 4 users have no `CityId`; their `UserCity` resolves to the unknown placeholder.
4. **Rating skew** - ratings are concentrated at 4-5 (mean 4.16, std 0.97); this limits achievable regression R2.
5. **Class imbalance** - visit modes: Couples 40.9%, Family 28.8%, Friends 20.7%, Solo 8.6%, Business 1.2%.
