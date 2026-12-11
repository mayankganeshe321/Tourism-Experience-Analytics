"""Central configuration and paths for the Tourism Experience Analytics project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

for _path in (PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _path.mkdir(parents=True, exist_ok=True)

# Raw sheet names (one workbook per table)
RAW_FILES = {
    "transaction": "Transaction.xlsx",
    "user": "User.xlsx",
    "city": "City.xlsx",
    "item": "Item.xlsx",
    "type": "Type.xlsx",
    "mode": "Mode.xlsx",
    "region": "Region.xlsx",
    "country": "Country.xlsx",
    "continent": "Continent.xlsx",
}

MASTER_FILE = PROCESSED_DIR / "tourism_master.parquet"
MASTER_CSV = PROCESSED_DIR / "tourism_master.csv"

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Target encoding smoothing strength
SMOOTHING = 10.0

# The raw Item table stores attraction city ids as a local 1/2/3 code that does
# NOT match the global City table (ids 1-3 are African cities). The attraction
# addresses all place the venues in Bali, Malang and Yogyakarta (Indonesia), so
# we remap the local codes to the canonical City table entries.
ATTRACTION_CITY_ID_FIX = {1: 3013, 2: 3156, 3: 3296}

# Seasonal mapping (meteorological seasons by month)
SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}
