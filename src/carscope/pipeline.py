"""Build everything the app needs from the raw snapshots.

    python -m carscope.pipeline

raw snapshots -> clean + features -> CV metrics -> out-of-fold fair prices
-> final model, scored listings and metrics.json
"""

from __future__ import annotations

import json
import logging

import joblib
import pandas as pd

from . import config
from .clean import clean_listings
from .model import (apply_margin, conformal_margin, crossfit_calibrated_coverage,
                    cross_validate, interval_coverage, oof_fair_prices, train_final)
from .scrape import load_raw

log = logging.getLogger("carscope.pipeline")


def build(cities: list[str] | None = None) -> dict:
    raw = load_raw(cities)
    listings, clean_report = clean_listings(raw)
    log.info("Clean: %s", clean_report)

    log.info("Cross-validating (random 5-fold and grouped by car model)...")
    metrics = {
        "rows": len(listings),
        "cities": sorted(listings["city"].unique().tolist()),
        "data_as_of": str(listings["scraped_at"].max()),
        "cleaning": clean_report,
        "cv_random": cross_validate(listings),
        "cv_unseen_model": cross_validate(listings, group_col="model"),
    }

    log.info("Out-of-fold fair prices...")
    fair = oof_fair_prices(listings)
    metrics["p10_p90_coverage_raw_pct"] = interval_coverage(listings, fair)

    log.info("Conformal calibration of P10-P90...")
    margin = conformal_margin(listings["price"], fair)
    metrics["conformal_margin_log"] = margin
    metrics["p10_p90_coverage_pct"] = crossfit_calibrated_coverage(listings["price"], fair)
    fair = apply_margin(fair, margin)
    scored = pd.concat([listings, fair], axis=1)

    model = train_final(listings, metrics=metrics, margin=margin)

    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    listings.to_parquet(config.LISTINGS_PATH, index=False)
    scored.to_parquet(config.SCORED_PATH, index=False)
    joblib.dump(model, config.MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    metrics = build()
    print(json.dumps({k: metrics[k] for k in
                      ("rows", "cities", "cv_random", "cv_unseen_model", "p10_p90_coverage_raw_pct",
                       "conformal_margin_log", "p10_p90_coverage_pct")},
                     indent=2))


if __name__ == "__main__":
    main()
