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


def test_groupwise_calibration_fixes_lopsided_ranges():
    from carscope.model import Calibration, interval_coverage

    rng = np.random.default_rng(7)
    n = 3_000
    p50 = rng.choice([200_000.0, 1_000_000.0], n)          # Budget and Premium tiers
    # Model pulled toward the average: budget cars really cheaper, premium dearer.
    bias = np.where(p50 < 500_000, -0.10, 0.10)
    price = pd.Series(p50 * np.exp(bias + rng.normal(0, 0.10, n)))
    fair = pd.DataFrame({"fair_p10": p50 * 0.9, "fair_p50": p50, "fair_p90": p50 * 1.1})
    df = pd.DataFrame({"price": price, "model": "SWIFT"})

    cal = Calibration.fit(df, fair, {"SWIFT": n})
    out = cal.apply(df, fair)
    assert 78 <= interval_coverage(df, out) <= 83
    for tier in (200_000.0, 1_000_000.0):
        m = p50 == tier
        below = (price[m] < out["fair_p10"][m]).mean() * 100
        above = (price[m] > out["fair_p90"][m]).mean() * 100
        assert 8 <= below <= 12 and 8 <= above <= 12, (tier, below, above)
    assert (out["fair_p10"] <= out["fair_p50"]).all() and (out["fair_p50"] <= out["fair_p90"]).all()


def test_rare_models_get_their_own_group():
    from carscope.model import calibration_groups
    df = pd.DataFrame({"model": ["SWIFT", "ODDBALL", "NEVERSEEN"]})
    g = calibration_groups(df, pd.Series([500_000.0, 500_000.0, 2_000_000.0]), {"SWIFT": 50, "ODDBALL": 2})
    assert g.tolist() == ["Mid-Range", "Rare model", "Rare model"]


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


# ------------------------------------------------------------------ fair-price model
def model_listings(n=300, seed=1):
    """Listings whose price follows a known rule, with every field the model reads."""
    rng = np.random.default_rng(seed)
    df = make_listings(n, seed)
    df["variant"] = rng.choice(["VXI", "ZXI PLUS", "VXI AMT", "SX (O) 1.5"], n)
    df["seller_type"] = rng.choice(["c2c", "CARS24_OWNED"], n)
    df["n_features"] = rng.integers(5, 40, n)
    df["seats"] = rng.choice([5.0, 7.0, np.nan], n)
    log_price = (13.4 + 0.4 * (df["model"] == "CRETA") - 0.08 * df["car_age"]
                 + 0.01 * df["n_features"] + rng.normal(0, 0.05, n))
    df["price"] = np.exp(log_price).round(-3).astype(int)
    return df


def test_fair_price_model_ranges_and_exact_explanations():
    from carscope.model import FEATURES, train_final

    df = model_listings()
    pm = train_final(df.iloc[:250])
    test = df.iloc[250:]
    fair = pm.predict(test)
    assert (fair["fair_p10"] <= fair["fair_p50"]).all() and (fair["fair_p50"] <= fair["fair_p90"]).all()
    # learned the rule: well under 10% error on clean synthetic data
    assert (np.abs(fair["fair_p50"] / test["price"] - 1)).mean() < 0.10

    contrib = pm.explain(test)
    assert list(contrib.columns) == FEATURES + ["base"]
    mid_log = pm.estimator.component_logs(test)["blend"]
    np.testing.assert_allclose(contrib.sum(axis=1), mid_log, atol=1e-6)
    # newer cars should be credited a higher price through age
    young, old = test["car_age"].idxmin(), test["car_age"].idxmax()
    assert contrib.loc[young, "car_age"] > contrib.loc[old, "car_age"]


def test_unseen_categories_do_not_crash():
    from carscope.explain import price_drivers
    from carscope.model import train_final

    df = model_listings()
    pm = train_final(df)
    new = df.iloc[:2].assign(model="BRAND NEW MODEL", variant="XYZ 9.9", brand="Tesla")
    assert pm.predict(new)["fair_p50"].gt(0).all()
    drivers = price_drivers(pm, new.iloc[[0]])
    assert len(drivers) > 0 and drivers["effect_pct"].notna().all()


def test_possible_relists_pairs_same_car_only():
    from carscope.clean import possible_relists
    base = dict(brand="Maruti", model="SWIFT", variant="VXI", year=2021, fuel_type="Petrol",
                transmission="Manual", ownership=1, color="White", price=550_000)
    df = pd.DataFrame([
        {**base, "appointment_id": "1", "km_driven": 52_086},
        {**base, "appointment_id": "2", "km_driven": 51_245},   # same car, relisted
        {**base, "appointment_id": "3", "km_driven": 80_000},   # same spec, different car
        {**base, "appointment_id": "4", "km_driven": 52_000, "color": "Red"},
    ])
    pairs = possible_relists(df)
    assert pairs[["appointment_id_a", "appointment_id_b"]].values.tolist() == [["1", "2"]]
