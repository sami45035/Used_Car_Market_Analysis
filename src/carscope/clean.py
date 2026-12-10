"""Cleaning rules. Remove records that are implausible, never ones that are merely expensive."""

from __future__ import annotations

import pandas as pd

from .features import add_features

MIN_PRICE = 50_000          # below this the listing is almost certainly a data error
MAX_KM = 400_000            # odometer readings above this are almost certainly typos
MAX_KM_PER_YEAR = 60_000    # ~165 km every day for the car's whole life

REQUIRED = ["brand", "model", "year", "price", "fuel_type", "transmission",
            "km_driven", "ownership", "body_type"]

BRAND_NAMES = {"KIA": "Kia", "MG": "MG", "MARUTI": "Maruti"}


def _normalise_text(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["brand", "model", "variant", "fuel_type", "transmission", "body_type"]:
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()
    out["brand"] = out["brand"].map(lambda b: BRAND_NAMES.get(str(b).upper(), str(b).title()))
    out["model"] = out["model"].str.upper()
    return out


def clean_listings(df: pd.DataFrame, ref_year: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Return (clean dataframe with features, report of how many rows each rule removed)."""
    report: dict[str, int] = {"input_rows": len(df)}
    out = _normalise_text(df)

    before = len(out)
    out = out.dropna(subset=REQUIRED)
    report["missing_required"] = before - len(out)

    before = len(out)
    key = ["appointment_id"] if "appointment_id" in out.columns else None
    out = out.drop_duplicates(subset=key)
    report["duplicates"] = before - len(out)

    for col in ["year", "price", "km_driven", "ownership"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["year", "price", "km_driven", "ownership"])
    out = out.astype({"year": int, "price": int, "km_driven": int, "ownership": int})

    out = add_features(out, ref_year=ref_year)

    rules = {
        "price_below_min": out["price"] < MIN_PRICE,
        "km_above_max": out["km_driven"] > MAX_KM,
        "km_per_year_above_max": out["km_per_year"] > MAX_KM_PER_YEAR,
    }
    for name, mask in rules.items():
        report[name] = int(mask.sum())
    out = out[~pd.concat(rules, axis=1).any(axis=1)].reset_index(drop=True)
    report["output_rows"] = len(out)
    return out, report


RELIST_KEY = ["brand", "model", "variant", "year", "fuel_type", "transmission", "ownership", "color"]


def possible_relists(df: pd.DataFrame, km_tol: float = 0.02) -> pd.DataFrame:
    """Pairs of listings that may be the same car under two listing ids: identical
    spec and colour, odometer within `km_tol` (a relisted car may have been driven a
    little). Within one snapshot this is a leakage check; across snapshots it stops a
    relisted car being read as "sold" plus a new arrival in time-on-market analysis.
    Returns one row per pair (id_a < id_b), closest odometers first."""
    cols = RELIST_KEY + ["appointment_id", "km_driven", "price"]
    d = df[cols].dropna(subset=["appointment_id", "km_driven"])
    m = d.merge(d, on=RELIST_KEY, suffixes=("_a", "_b"))
    m = m[m["appointment_id_a"] < m["appointment_id_b"]]
    km_max = m[["km_driven_a", "km_driven_b"]].max(axis=1).clip(lower=1)
    m = m.assign(km_diff_pct=(m["km_driven_a"] - m["km_driven_b"]).abs() / km_max * 100)
    return m[m["km_diff_pct"] <= km_tol * 100].sort_values("km_diff_pct").reset_index(drop=True)
