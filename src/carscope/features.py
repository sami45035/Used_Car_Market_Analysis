"""Derived features shared by the EDA notebook, the model and the app."""

from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_BINS = [0, 300_000, 700_000, 1_500_000, np.inf]
PRICE_LABELS = ["Budget", "Mid-Range", "Premium", "Luxury"]


def reference_year(df: pd.DataFrame) -> int:
    """Year the listings were observed: the scrape date, not a hardcoded constant."""
    if "scraped_at" in df.columns and df["scraped_at"].notna().any():
        return int(pd.to_datetime(df["scraped_at"]).dt.year.max())
    return pd.Timestamp.today().year


def add_features(df: pd.DataFrame, ref_year: int | None = None) -> pd.DataFrame:
    out = df.copy()
    ref_year = reference_year(out) if ref_year is None else ref_year

    out["car_age"] = (ref_year - out["year"]).clip(lower=0).astype(int)
    # A car registered this year has been driven for <1 year; treat as 1 to avoid /0.
    years_used = out["car_age"].clip(lower=1)
    out["km_per_year"] = (out["km_driven"] / years_used).round().astype(int)
    out["is_first_owner"] = (out["ownership"] == 1).astype(int)
    # Price per year of age: a rough "value retained per year" indicator.
    out["price_per_year"] = (out["price"] / years_used).round().astype(int)
    out["price_segment"] = pd.cut(out["price"], bins=PRICE_BINS, labels=PRICE_LABELS)
    return out
