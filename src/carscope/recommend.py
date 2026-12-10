"""Filter listings to a buyer's preferences and rank them by value for money."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Preferences:
    city: str | None = None
    budget_min: int = 0
    budget_max: int = 10**9
    body_types: list[str] | None = None
    fuel_types: list[str] | None = None
    transmissions: list[str] | None = None
    brands: list[str] | None = None
    max_age: int | None = None
    max_km: int | None = None
    max_owners: int | None = None


# How much each signal counts towards the value score. The app lets users change these.
DEFAULT_WEIGHTS = {"deal": 0.50, "mileage": 0.20, "age": 0.15, "owners": 0.15}

# A listing priced 20% under its fair value gets the full deal score; 20% over gets zero.
DEAL_SCALE = 0.20


def filter_listings(df: pd.DataFrame, p: Preferences) -> pd.DataFrame:
    m = df["price"].between(p.budget_min, p.budget_max)
    if p.city:
        m &= df["city"] == p.city
    for col, wanted in [("body_type", p.body_types), ("fuel_type", p.fuel_types),
                        ("transmission", p.transmissions), ("brand", p.brands)]:
        if wanted:
            m &= df[col].isin(wanted)
    if p.max_age is not None:
        m &= df["car_age"] <= p.max_age
    if p.max_km is not None:
        m &= df["km_driven"] <= p.max_km
    if p.max_owners is not None:
        m &= df["ownership"] <= p.max_owners
    return df[m].copy()


def deal_flag(price: pd.Series, fair: pd.DataFrame) -> pd.Series:
    return pd.Series(
        np.select(
            [price < fair["fair_p10"], price < fair["fair_p50"], price <= fair["fair_p90"]],
            ["Great deal", "Good price", "Fair price"],
            default="Overpriced",
        ),
        index=price.index,
    )


def _better_than_peers(s: pd.Series, lower_is_better: bool = True) -> pd.Series:
    """Share of the other cars in the set that this one beats (ties count half), 0-1."""
    n = len(s)
    if n <= 1:
        return pd.Series(1.0, index=s.index)
    # Rank 1 = best car, so it scores (n - 1) / (n - 1) = 1.
    ranks = s.rank(method="average", ascending=lower_is_better)
    return (n - ranks) / (n - 1)


def score_listings(df: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    """Add deal and condition scores and a 0-100 value score, best first.

    Expects fair_p10/fair_p50/fair_p90 columns. Condition scores compare each car
    with the other cars that passed the same filters, so they answer the user's
    question "how does it compare within my segment?".
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    out = df.copy()
    if out.empty:
        return out.assign(deal_pct=[], deal_flag=[], value_score=[], rank=[])

    out["deal_inr"] = out["fair_p50"] - out["price"]
    out["deal_pct"] = out["deal_inr"] / out["fair_p50"]
    out["deal_flag"] = deal_flag(out["price"], out)

    out["score_deal"] = ((out["deal_pct"] + DEAL_SCALE) / (2 * DEAL_SCALE)).clip(0, 1)
    out["score_mileage"] = _better_than_peers(out["km_per_year"])
    out["score_age"] = _better_than_peers(out["car_age"])
    out["score_owners"] = _better_than_peers(out["ownership"])

    total = sum(w.values()) or 1.0
    out["value_score"] = 100 * sum(w[k] * out[f"score_{k}"] for k in w) / total
    out["value_score"] = out["value_score"].round(1)
    out = out.sort_values(["value_score", "deal_pct"], ascending=False)
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def recommend(df: pd.DataFrame, prefs: Preferences, weights: dict | None = None,
              top_n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (top_n ranked picks, all scored cars that matched the filters)."""
    scored = score_listings(filter_listings(df, prefs), weights)
    return scored.head(top_n), scored
