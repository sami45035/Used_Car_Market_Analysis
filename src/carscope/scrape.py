"""Collect used-car listings from the Cars24 listing API.

Usage:
    python -m carscope.scrape --cities hyderabad bangalore
    python -m carscope.scrape --cities hyderabad --brands maruti hyundai --max-pages 5

One request per page, a delay between requests, retries with backoff, and only
public listing fields are kept (no registration numbers, no staff names or phones).
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import time
from datetime import date

import pandas as pd
import requests

from . import config

log = logging.getLogger("carscope.scrape")


def build_payload(brand: str, city_id: str | None, size: int = config.PAGE_SIZE,
                  search_after: list | None = None) -> dict:
    payload = {
        "filterVersion": 4,
        "searchFilter": [f"make:=:{brand}"],
        "size": size,
        "sort": "bestmatch",
    }
    if city_id:
        payload["cityId"] = str(city_id)
    if search_after:
        payload["searchAfter"] = search_after
    return payload


def parse_listing(car: dict, city: str, scraped_at: str) -> dict:
    """Flatten one API record into the fields the project uses."""
    relative = car.get("cdpRelativeUrl")
    base = car.get("cdpBaseUrl") or "https://www.cars24.com/"
    return {
        "appointment_id": str(car.get("appointmentId")),
        "city": config.CITY_NAMES.get(city, city.replace("-", " ").title()),
        "city_id": car.get("cityId"),
        "brand": car.get("make"),
        "model": car.get("model"),
        "variant": car.get("variant"),
        "year": car.get("year"),
        "price": car.get("listingPrice"),
        "fuel_type": car.get("fuelType"),
        "transmission": (car.get("transmissionType") or {}).get("value"),
        "km_driven": (car.get("odometer") or {}).get("value"),
        "ownership": car.get("ownership"),
        "body_type": car.get("bodyType"),
        "seats": car.get("seats"),
        "color": car.get("color"),
        "seller_type": car.get("sellerSubType"),
        "car_segment": car.get("carSegment"),
        "n_features": len(car.get("features") or []),
        "first_listed_at": car.get("firstListingTime"),
        "listing_url": f"{base}{relative}" if relative else None,
        "scraped_at": scraped_at,
    }


def _post(session: requests.Session, url: str, payload: dict) -> dict | None:
    for attempt in range(1, config.MAX_RETRIES + 1):
        try:
            resp = session.post(url, json=payload, headers=config.HEADERS,
                                timeout=config.REQUEST_TIMEOUT_S)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code in (400, 404):
                log.warning("HTTP %s for %s, skipping", resp.status_code, url)
                return None
            log.warning("HTTP %s (attempt %d) for %s", resp.status_code, attempt, url)
        except (requests.RequestException, ValueError) as exc:
            log.warning("%s (attempt %d) for %s", exc, attempt, url)
        time.sleep(config.REQUEST_DELAY_S * 2 ** attempt)
    return None


def scrape_brand(session: requests.Session, city: str, city_id: str | None, brand: str,
                 max_pages: int = config.MAX_PAGES_PER_BRAND,
                 delay: float = config.REQUEST_DELAY_S) -> tuple[list[dict], str | None]:
    """Return (raw API records, resolved city id) for one brand in one city."""
    url = config.API_URL.format(brand=brand, city=city)
    records: list[dict] = []
    search_after = None
    for _ in range(max_pages):
        data = _post(session, url, build_payload(brand, city_id, search_after=search_after))
        if not data:
            break
        city_id = city_id or (str(data["cityId"]) if data.get("cityId") else None)
        cars = data.get("content") or []
        if not cars:
            break
        records.extend(cars)
        search_after = [cars[-1]["score"], cars[-1]["appointmentId"]]
        time.sleep(delay)
    return records, city_id


def scrape_city(city: str, brands: list[str] | None = None,
                max_pages: int = config.MAX_PAGES_PER_BRAND,
                delay: float = config.REQUEST_DELAY_S) -> tuple[pd.DataFrame, list[dict]]:
    brands = brands or config.BRANDS
    city_id = config.CITY_IDS.get(city)
    scraped_at = date.today().isoformat()
    session = requests.Session()
    raw: list[dict] = []
    for brand in brands:
        records, city_id = scrape_brand(session, city, city_id, brand, max_pages, delay)
        log.info("%s / %s: %d listings", city, brand, len(records))
        raw.extend(records)
    rows = [parse_listing(car, city, scraped_at) for car in raw]
    df = pd.DataFrame(rows).drop_duplicates(subset="appointment_id")
    return df, raw


def save_snapshot(city: str, df: pd.DataFrame, raw: list[dict]) -> None:
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)
    stamp = df["scraped_at"].iloc[0] if len(df) else date.today().isoformat()
    df.to_parquet(config.DATA_RAW / f"{city}_{stamp}.parquet", index=False)
    # Keep the untouched API records too, so parsing can be redone later.
    keep = [{k: v for k, v in car.items() if k not in ("maskedRegNum",)} for car in raw]
    with gzip.open(config.DATA_RAW / f"{city}_{stamp}.jsonl.gz", "wt", encoding="utf-8") as f:
        for car in keep:
            f.write(json.dumps(car) + "\n")


def load_raw(cities: list[str] | None = None, latest_only: bool = True) -> pd.DataFrame:
    """Load parsed snapshots from data/raw (latest scrape per city by default)."""
    files = sorted(config.DATA_RAW.glob("*.parquet"))
    frames = []
    by_city: dict[str, list] = {}
    for f in files:
        city, _, stamp = f.stem.rpartition("_")
        if cities and city not in cities:
            continue
        by_city.setdefault(city, []).append(f)
    for city, paths in by_city.items():
        for p in (paths[-1:] if latest_only else paths):
            frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError(f"No snapshots in {config.DATA_RAW}. Run `python -m carscope.scrape`.")
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cities", nargs="+", default=["hyderabad"], help="city slugs, e.g. hyderabad bangalore")
    parser.add_argument("--brands", nargs="+", default=None)
    parser.add_argument("--max-pages", type=int, default=config.MAX_PAGES_PER_BRAND)
    parser.add_argument("--delay", type=float, default=config.REQUEST_DELAY_S)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    for city in args.cities:
        df, raw = scrape_city(city, args.brands, args.max_pages, args.delay)
        save_snapshot(city, df, raw)
        log.info("Saved %d listings for %s", len(df), city)


if __name__ == "__main__":
    main()
