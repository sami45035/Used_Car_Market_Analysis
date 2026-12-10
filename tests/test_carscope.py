import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from carscope.clean import clean_listings
from carscope.explain import inr, peer_comparison, why_this_car
from carscope.features import add_features
from carscope.recommend import Preferences, filter_listings, score_listings
from carscope.scrape import build_payload, parse_listing

FIXTURE = Path(__file__).parent / "fixtures" / "listing_page.json"


def make_listings(n=40, seed=0):
    rng = np.random.default_rng(seed)
    year = rng.integers(2012, 2025, n)
    df = pd.DataFrame({
        "appointment_id": [str(i) for i in range(n)],
        "city": rng.choice(["Hyderabad", "Pune"], n),
        "brand": rng.choice(["Maruti", "Hyundai"], n),
        "model": rng.choice(["SWIFT", "CRETA"], n),
        "variant": "VXI",
        "year": year,
        "price": rng.integers(300_000, 1_200_000, n),
        "fuel_type": rng.choice(["Petrol", "Diesel"], n),
        "transmission": rng.choice(["Manual", "Automatic"], n),
        "km_driven": rng.integers(5_000, 120_000, n),
        "ownership": rng.integers(1, 4, n),
        "body_type": rng.choice(["Hatchback", "SUV"], n),
        "scraped_at": "2026-12-10",
    })
    return add_features(df)


def with_fair(df, fair=600_000):
    return df.assign(fair_p10=fair * 0.85, fair_p50=float(fair), fair_p90=fair * 1.15)


# ------------------------------------------------------------------ scraping
def test_parse_listing_from_fixture():
    page = json.loads(FIXTURE.read_text())
    row = parse_listing(page["content"][0], "hyderabad", "2026-12-10")
    assert row["city"] == "Hyderabad"
    assert row["brand"] == "Maruti" and row["model"] == "Baleno"
    assert isinstance(row["price"], int) and row["price"] > 0
    assert row["transmission"] in {"Manual", "Automatic"}
    assert row["listing_url"].startswith("https://www.cars24.com/buy-used-")
    assert "maskedRegNum" not in row


def test_build_payload_pagination():
    p = build_payload("tata", "3686", search_after=[1.0, "abc"])
    assert p["searchFilter"] == ["make:=:tata"]
    assert p["cityId"] == "3686" and p["searchAfter"] == [1.0, "abc"]
    assert "cityId" not in build_payload("tata", None)


# ------------------------------------------------------------------ features / cleaning
def test_features_use_scrape_year_and_avoid_divide_by_zero():
    df = pd.DataFrame({"year": [2026, 2020], "km_driven": [5_000, 60_000], "ownership": [1, 2],
                       "price": [900_000, 500_000], "scraped_at": ["2026-12-10"] * 2})
    out = add_features(df)
    assert out["car_age"].tolist() == [0, 6]
    assert out["km_per_year"].tolist() == [5_000, 10_000]
    assert out["is_first_owner"].tolist() == [1, 0]


def test_luxury_segment_is_kept_and_bad_odometer_removed():
    df = make_listings(10).drop(columns=["car_age", "km_per_year", "is_first_owner",
                                         "price_per_year", "price_segment"])
    df.loc[0, "price"] = 2_500_000            # expensive but legitimate
    df.loc[1, "km_driven"] = 1_081_000        # the typo seen in the original data
    out, report = clean_listings(df)
    assert "0" in out["appointment_id"].values
    assert "Luxury" in out["price_segment"].astype(str).values
    assert "1" not in out["appointment_id"].values
    assert report["km_above_max"] == 1


# ------------------------------------------------------------------ recommender
def test_filters_respect_preferences():
    df = make_listings(200)
    prefs = Preferences(city="Pune", budget_min=400_000, budget_max=800_000,
                        body_types=["SUV"], transmissions=["Automatic"], max_owners=2)
    out = filter_listings(df, prefs)
    assert len(out) > 0
    assert (out["city"] == "Pune").all() and out["price"].between(400_000, 800_000).all()
    assert (out["body_type"] == "SUV").all() and (out["transmission"] == "Automatic").all()
    assert (out["ownership"] <= 2).all()


def test_cheaper_identical_car_scores_higher():
    df = with_fair(make_listings(2))
    df.iloc[1] = df.iloc[0]
    df["appointment_id"] = ["a", "b"]
    df["price"] = [520_000, 580_000]
    scored = score_listings(df).set_index("appointment_id")
    assert scored.loc["a", "value_score"] > scored.loc["b", "value_score"]
    assert scored.loc["a", "rank"] == 1


def test_deal_flags_follow_fair_range():
    df = with_fair(make_listings(4))
    df["price"] = [500_000, 580_000, 650_000, 700_000]   # P10=510k, P50=600k, P90=690k
    flags = score_listings(df).set_index("price")["deal_flag"]
    assert flags[500_000] == "Great deal" and flags[580_000] == "Good price"
    assert flags[650_000] == "Fair price" and flags[700_000] == "Overpriced"


def test_weights_change_the_ranking():
    df = with_fair(make_listings(30, seed=3))
    df["price"] = np.linspace(450_000, 750_000, 30).astype(int)
    by_deal = score_listings(df, {"deal": 1, "mileage": 0, "age": 0, "owners": 0})
    by_age = score_listings(df, {"deal": 0, "mileage": 0, "age": 1, "owners": 0})
    assert by_deal.iloc[0]["price"] == df["price"].min()
    assert by_age.iloc[0]["car_age"] == df["car_age"].min()


def test_empty_selection_does_not_crash():
    df = with_fair(make_listings(5))
    assert score_listings(df.iloc[0:0]).empty


# ------------------------------------------------------------------ explanations
def test_peer_comparison_and_reasons():
    df = score_listings(with_fair(make_listings(20)))
    best = df.iloc[0]
    comp = peer_comparison(best, df)
    assert comp["better_than_pct"].between(0, 100).all()
    reasons = why_this_car(best, df)
    assert reasons and "fair price" in reasons[0]


@pytest.mark.parametrize("value,expected", [(621456, "₹6.21 L"), (48_000, "₹48k"), (-48_000, "-₹48k")])
def test_inr(value, expected):
    assert inr(value) == expected


def test_conformal_margin_brings_coverage_to_target():
    from carscope.model import apply_margin, conformal_margin, interval_coverage

    rng = np.random.default_rng(7)
    n = 2_000
    p50 = rng.uniform(300_000, 1_500_000, n)
    # Bands far too narrow for the real noise: only a small share of prices fall inside.
    fair = pd.DataFrame({"fair_p10": p50 * 0.97, "fair_p50": p50, "fair_p90": p50 * 1.03})
    price = pd.Series(p50 * np.exp(rng.normal(0, 0.15, n)))

    assert interval_coverage(pd.DataFrame({"price": price}), fair) < 30
    margin = conformal_margin(price, fair)
    assert margin > 0
    widened = apply_margin(fair, margin)
    cov = interval_coverage(pd.DataFrame({"price": price}), widened)
    assert 78 <= cov <= 83
    assert (widened["fair_p10"] <= widened["fair_p50"]).all()
    assert (widened["fair_p50"] <= widened["fair_p90"]).all()


def _fake_post(pages):
    """Stand-in for scrape._post that serves the given pages in order."""
    it = iter(pages)
    return lambda session, url, payload: next(it)


def _page(start, n):
    return {"cityId": "3686", "content": [{"score": 1.0, "appointmentId": start + i} for i in range(n)]}


def test_scrape_brand_status(monkeypatch):
    from carscope import scrape
    monkeypatch.setattr(scrape.time, "sleep", lambda s: None)

    monkeypatch.setattr(scrape, "_post", _fake_post([_page(0, 20), _page(20, 5), {"content": []}]))
    recs, city_id, status = scrape.scrape_brand(None, "hyderabad", None, "maruti", max_pages=10)
    assert (len(recs), city_id, status) == (25, "3686", scrape.COMPLETE)

    # A failed request part-way must not be reported as complete.
    monkeypatch.setattr(scrape, "_post", _fake_post([_page(0, 20), None]))
    recs, _, status = scrape.scrape_brand(None, "hyderabad", "3686", "maruti", max_pages=10)
    assert (len(recs), status) == (20, scrape.ERROR)

    monkeypatch.setattr(scrape, "_post", _fake_post([_page(0, 20), _page(20, 20)]))
    _, _, status = scrape.scrape_brand(None, "hyderabad", "3686", "maruti", max_pages=2)
    assert status == scrape.TRUNCATED


def test_empty_snapshot_is_not_saved(tmp_path):
    from carscope.scrape import save_snapshot
    with pytest.raises(ValueError):
        save_snapshot("hyderabad", pd.DataFrame(), [], {"scraped_at": "2026-12-11"}, tmp_path)
    assert not list(tmp_path.iterdir())
