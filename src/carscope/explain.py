"""Explanations: why a car's fair price is what it is, and how it compares with its peers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .model import FEATURES, PriceModel

FEATURE_LABELS = {
    "brand": "Brand", "model": "Model", "variant": "Variant", "fuel_type": "Fuel",
    "transmission": "Transmission", "body_type": "Body type", "city": "City",
    "seller_type": "Seller", "car_age": "Age", "km_driven": "Km driven",
    "km_per_year": "Km per year", "ownership": "Owners", "n_features": "Listed features",
    "seats": "Seats",
}
SELLER_LABELS = {"c2c": "Private seller", "CARS24_OWNED": "Cars24-owned"}


def _shown(feature: str, value) -> str:
    if pd.isna(value):
        return "unknown"
    if feature in ("km_driven", "km_per_year"):
        return f"{int(value):,} km"
    if feature == "car_age":
        return f"{int(value)} yrs"
    if feature in ("n_features", "seats", "ownership"):
        return f"{int(value)}"
    if feature == "seller_type":
        return SELLER_LABELS.get(str(value), str(value))
    return str(value)


def inr(x: float) -> str:
    """Format rupees the Indian way: ₹6.21 L, ₹48k."""
    x = float(x)
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 100_000:
        return f"{sign}₹{x / 100_000:.2f} L"
    if x >= 1_000:
        return f"{sign}₹{x / 1_000:.0f}k"
    return f"{sign}₹{x:.0f}"


def price_drivers(model: PriceModel, car: pd.DataFrame) -> pd.DataFrame:
    """What drives one car's fair price, as % effects vs an average listing, biggest first."""
    contrib = model.explain(car).iloc[0]
    rows = []
    for f in FEATURES:
        rows.append({
            "feature": FEATURE_LABELS[f],
            "value": _shown(f, car.iloc[0][f]),
            "effect_pct": (np.exp(contrib[f]) - 1) * 100,
        })
    out = pd.DataFrame(rows)
    out["abs"] = out["effect_pct"].abs()
    return out.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)


COMPARE = [
    # column, label, lower_is_better
    ("price", "Asking price", True),
    ("deal_pct", "Below fair price", False),
    ("car_age", "Age (years)", True),
    ("km_driven", "Km driven", True),
    ("km_per_year", "Km per year", True),
    ("ownership", "Owners", True),
]


def peer_comparison(car: pd.Series, peers: pd.DataFrame) -> pd.DataFrame:
    """This car vs the median of the other cars that matched the same filters."""
    others = peers[peers.index != car.name]
    rows = []
    for col, label, lower_better in COMPARE:
        if others.empty:
            beats = np.nan
        else:
            worse = (others[col] > car[col]) if lower_better else (others[col] < car[col])
            ties = others[col] == car[col]
            beats = (worse.sum() + 0.5 * ties.sum()) / len(others) * 100
        rows.append({
            "metric": label,
            "this_car": car[col],
            "segment_median": others[col].median() if not others.empty else np.nan,
            "better_than_pct": beats,
        })
    return pd.DataFrame(rows)


def why_this_car(car: pd.Series, peers: pd.DataFrame) -> list[str]:
    """Plain-language reasons, strongest first."""
    reasons = []
    gap = car["fair_p50"] - car["price"]
    fair_range = f"{inr(car['fair_p10'])} – {inr(car['fair_p90'])}"
    if gap > 0:
        reasons.append(f"Priced {inr(gap)} ({gap / car['fair_p50']:.0%}) below its estimated "
                       f"fair price of {inr(car['fair_p50'])} (range {fair_range}).")
    else:
        reasons.append(f"Priced {inr(-gap)} ({-gap / car['fair_p50']:.0%}) above its estimated "
                       f"fair price of {inr(car['fair_p50'])} (range {fair_range}).")

    comp = peer_comparison(car, peers).set_index("metric")
    n = len(peers) - 1
    if n >= 1:
        for metric, text in [("Km per year", "is driven less per year than"),
                             ("Age (years)", "is newer than"),
                             ("Owners", "has fewer owners than")]:
            pct = comp.loc[metric, "better_than_pct"]
            if pct >= 60:
                reasons.append(f"It {text} {pct:.0f}% of the {n} other matching cars.")
    if car["ownership"] == 1:
        reasons.append("First owner.")
    return reasons
