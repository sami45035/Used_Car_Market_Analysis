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
from .model import (Calibration, crossfit_calibration_report, cross_validate, interval_coverage,
                    model_counts, oof_fair_prices, train_final)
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

    log.info("Conformal calibration of P10-P90 (per group, each side separately)...")
    report = crossfit_calibration_report(listings, fair)
    metrics["calibration"] = report
    metrics["p10_p90_coverage_pct"] = report["overall"]["inside_pct"]
    cal = Calibration.fit(listings, fair, model_counts(listings))
    metrics["calibration_margins_log"] = {g: list(m) for g, m in cal.margins.items()}
    fair = cal.apply(listings, fair)
    scored = pd.concat([listings, fair], axis=1)

    model = train_final(listings, metrics=metrics, calibration=cal)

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
                       "calibration")},
                     indent=2))


if __name__ == "__main__":
    main()
