"""Project paths and scraping configuration."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

LISTINGS_PATH = DATA_PROCESSED / "listings.parquet"          # cleaned + features
SCORED_PATH = DATA_PROCESSED / "scored_listings.parquet"     # + out-of-fold fair prices
MODEL_PATH = MODELS_DIR / "price_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Cars24 listing API (found via the browser's network tab on cars24.com).
API_URL = "https://car-catalog-gateway-in.c24.tech/listing/v1/buy-used-{brand}-cars-{city}"
LISTING_URL = "https://www.cars24.com/buy-used-{slug}-cars-{city}-{appointment_id}/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36"
    ),
    "Content-Type": "application/json",
    "Origin": "https://www.cars24.com",
    "Referer": "https://www.cars24.com/",
}

# city slug (as used in cars24.com URLs) -> Cars24 cityId.
# The API resolves the id from the slug, so a new city only needs its slug;
# the scraper reads the id from the first response if it is not listed here.
CITY_IDS: dict[str, str] = {
    "hyderabad": "3686",
    "bangalore": "4709",
    "mumbai": "2378",
    "new-delhi": "2",
    "pune": "2423",
    "chennai": "5732",
}
CITY_NAMES = {
    "hyderabad": "Hyderabad", "bangalore": "Bengaluru", "mumbai": "Mumbai",
    "new-delhi": "Delhi", "pune": "Pune", "chennai": "Chennai",
}

BRANDS = [
    "maruti", "hyundai", "tata", "honda", "mahindra", "kia", "toyota",
    "volkswagen", "ford", "renault", "skoda", "mg", "nissan", "jeep",
]

# Politeness / robustness settings for the scraper.
REQUEST_DELAY_S = 1.0
REQUEST_TIMEOUT_S = 20
MAX_RETRIES = 3
MAX_PAGES_PER_BRAND = 60
PAGE_SIZE = 20
