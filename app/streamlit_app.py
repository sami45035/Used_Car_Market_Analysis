"""CarScope: find the best-value used cars for your needs, and see why.

Run:  streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from carscope import config  # noqa: E402
from carscope.explain import inr, peer_comparison, price_drivers, why_this_car  # noqa: E402
from carscope.recommend import DEFAULT_WEIGHTS, Preferences, recommend  # noqa: E402

st.set_page_config(page_title="CarScope · Best-value used cars", page_icon="🚗", layout="wide")

FLAG_COLORS = {"Great deal": "#1a7f37", "Good price": "#4c9a5b",
               "Fair price": "#8a8f98", "Overpriced": "#c0392b"}


@st.cache_data
def load_listings() -> pd.DataFrame:
    df = pd.read_parquet(config.SCORED_PATH)
    df["car"] = df["year"].astype(str) + " " + df["brand"] + " " + df["model"].str.title()
    return df


@st.cache_resource
def load_model():
    return joblib.load(config.MODEL_PATH)


if not config.SCORED_PATH.exists() or not config.MODEL_PATH.exists():
    st.error("No data yet. Run `python -m carscope.scrape --cities hyderabad` "
             "and then `python -m carscope.pipeline`.")
    st.stop()

df = load_listings()
model = load_model()

# ---------------------------------------------------------------- sidebar: preferences
st.sidebar.header("What are you looking for?")
cities = sorted(df["city"].unique())
city = st.sidebar.selectbox("City", cities, index=cities.index("Hyderabad") if "Hyderabad" in cities else 0)
city_df = df[df["city"] == city]

lo, hi = int(city_df["price"].min() // 100_000), int(city_df["price"].max() // 100_000 + 1)
budget = st.sidebar.slider("Budget (₹ lakh)", lo, hi, (max(lo, 3), min(hi, 8)))


def multiselect(label, col):
    return st.sidebar.multiselect(label, sorted(city_df[col].dropna().unique()), placeholder="Any")


body = multiselect("Body type", "body_type")
fuel = multiselect("Fuel", "fuel_type")
trans = multiselect("Transmission", "transmission")
brands = multiselect("Brands", "brand")
max_age = st.sidebar.slider("Max age (years)", 1, int(city_df["car_age"].max()), int(city_df["car_age"].max()))
max_km = st.sidebar.slider("Max km driven (thousand)", 10, 200, 200, step=10) * 1000
max_owners = st.sidebar.selectbox("Max owners", [1, 2, 3, 4], index=3)

with st.sidebar.expander("What matters most to you?"):
    st.caption("Weights for the value score. Value for money matters most by default.")
    weights = {
        "deal": st.slider("Price below fair value", 0, 100, int(DEFAULT_WEIGHTS["deal"] * 100)),
        "mileage": st.slider("Low km per year", 0, 100, int(DEFAULT_WEIGHTS["mileage"] * 100)),
        "age": st.slider("Newer car", 0, 100, int(DEFAULT_WEIGHTS["age"] * 100)),
        "owners": st.slider("Fewer owners", 0, 100, int(DEFAULT_WEIGHTS["owners"] * 100)),
    }
top_n = st.sidebar.slider("How many picks", 3, 25, 10)

prefs = Preferences(
    city=city, budget_min=budget[0] * 100_000, budget_max=budget[1] * 100_000,
    body_types=body or None, fuel_types=fuel or None, transmissions=trans or None,
    brands=brands or None, max_age=max_age, max_km=max_km, max_owners=max_owners,
)
picks, segment = recommend(df, prefs, weights, top_n=top_n)

# ---------------------------------------------------------------- header
st.title("🚗 CarScope")
st.markdown("**Best-value used cars for your needs, and why each one beats the rest of your segment.**")
cv = model.metrics.get("cv_random", {}).get("blend", {})
st.caption(
    f"{len(df):,} Cars24 listings across {len(cities)} cities · data as of {model.data_as_of} · "
    f"fair-price model error ≈ {cv.get('mape_pct', float('nan')):.1f}% (5-fold CV)"
)

if segment.empty:
    st.warning("No cars match these filters. Try a wider budget or fewer filters.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Matching cars", f"{len(segment):,}")
c2.metric("Median asking price", inr(segment["price"].median()))
c3.metric("Priced below fair value", f"{(segment['deal_pct'] > 0).mean():.0%}")
c4.metric("Great deals (below P10)", int((segment["deal_flag"] == "Great deal").sum()))

tab_picks, tab_detail, tab_market, tab_how = st.tabs(
    ["🏆 Top picks", "🔍 Why this car?", "📈 Market context", "ℹ️ How it works"])

# ---------------------------------------------------------------- top picks
with tab_picks:
    table = picks.assign(
        fair_range=picks["fair_p10"].map(inr) + " – " + picks["fair_p90"].map(inr),
        asking=picks["price"].map(inr),
        vs_fair=picks["deal_pct"].map(lambda x: f"{x:+.0%}".replace("+", "▼ ").replace("-", "▲ ")),
        km=picks["km_driven"].map(lambda x: f"{x:,}"),
    )[["rank", "car", "variant", "asking", "fair_range", "vs_fair", "deal_flag",
       "value_score", "car_age", "km", "ownership", "fuel_type", "transmission", "listing_url"]]
    st.dataframe(
        table, hide_index=True, use_container_width=True,
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small"),
            "car": "Car", "variant": "Variant", "asking": "Asking",
            "fair_range": "Fair price range", "vs_fair": st.column_config.TextColumn(
                "vs fair", help="▼ below fair price (good), ▲ above"),
            "deal_flag": "Verdict",
            "value_score": st.column_config.ProgressColumn("Value score", min_value=0, max_value=100, format="%.0f"),
            "car_age": "Age", "km": "Km", "ownership": "Owners", "fuel_type": "Fuel",
            "transmission": "Gearbox",
            "listing_url": st.column_config.LinkColumn("Listing", display_text="Open ↗"),
        },
    )
    st.caption("Value score = how far below its fair price the car is listed, plus how its km/year, "
               "age and owner count compare with the other matching cars. Change the weights in the sidebar.")

# ---------------------------------------------------------------- detail
with tab_detail:
    # r["rank"], not r.rank: attribute access hits pandas' Series.rank method.
    labels = {f"#{r['rank']} · {r['car']} {r['variant']} · {inr(r['price'])}": idx
              for idx, r in picks.iterrows()}
    choice = st.selectbox("Pick a car", list(labels))
    car = picks.loc[labels[choice]]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Asking price", inr(car["price"]))
    m2.metric("Estimated fair price", inr(car["fair_p50"]),
              delta=f"{inr(abs(car['deal_inr']))} {'below' if car['deal_inr'] > 0 else 'above'}",
              delta_color="normal" if car["deal_inr"] > 0 else "inverse")
    m3.metric("Verdict", car["deal_flag"])
    m4.metric("Value score", f"{car['value_score']:.0f} / 100", help=f"Rank {car['rank']} of {len(segment)}")

    st.subheader("Why this car")
    for reason in why_this_car(car, segment):
        st.markdown(f"- {reason}")
    if pd.notna(car.get("listing_url")):
        st.markdown(f"[Open the listing on Cars24 ↗]({car['listing_url']})")

    left, right = st.columns(2)
    with left:
        st.markdown("**What sets its fair price** (vs an average listing)")
        drivers = price_drivers(model, segment.loc[[car.name]]).head(7)
        drivers["label"] = drivers["feature"] + ": " + drivers["value"]
        fig = go.Figure(go.Bar(
            x=drivers["effect_pct"], y=drivers["label"], orientation="h",
            marker_color=["#1a7f37" if v > 0 else "#c0392b" for v in drivers["effect_pct"]],
            text=[f"{v:+.0f}%" for v in drivers["effect_pct"]], textposition="outside",
            cliponaxis=False))
        # Pad the axis so "outside" labels fit on both sides instead of being clipped.
        lo, hi = min(drivers["effect_pct"].min(), 0), max(drivers["effect_pct"].max(), 0)
        pad = 0.25 * (hi - lo or 1)
        fig.update_layout(height=340, margin=dict(l=0, r=40, t=10, b=0),
                          yaxis=dict(autorange="reversed"), xaxis_title="Effect on fair price (%)",
                          xaxis_range=[lo - pad if lo < 0 else 0, hi + pad])
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown(f"**Against the {len(segment) - 1} other matching cars**")
        comp = peer_comparison(car, segment)

        def fmt(metric, v):
            if pd.isna(v):
                return "–"
            if metric == "Asking price":
                return inr(v)
            if metric == "Below fair price":
                return f"{v:+.0%}"
            return f"{v:,.0f}"

        comp_view = pd.DataFrame({
            "": comp["metric"],
            "This car": [fmt(m, v) for m, v in zip(comp["metric"], comp["this_car"])],
            "Segment median": [fmt(m, v) for m, v in zip(comp["metric"], comp["segment_median"])],
            "Better than": comp["better_than_pct"],
        })
        st.dataframe(comp_view, hide_index=True, use_container_width=True, column_config={
            "Better than": st.column_config.ProgressColumn(
                "Better than % of peers", min_value=0, max_value=100, format="%.0f%%")})

        breakdown = pd.DataFrame({
            "part": ["Deal", "Low km/yr", "Newer", "Fewer owners"],
            "score": [car["score_deal"], car["score_mileage"], car["score_age"], car["score_owners"]],
        })
        st.plotly_chart(px.bar(breakdown, x="score", y="part", orientation="h", range_x=[0, 1],
                               height=200, title="Value score parts (0–1)")
                        .update_layout(margin=dict(l=0, r=0, t=30, b=0), yaxis_title=None),
                        use_container_width=True)

    same = df[(df["model"] == car["model"]) & (df["city"] == city)]
    if len(same) >= 5:
        st.markdown(f"**Where it sits on the {car['brand']} {car['model'].title()} price curve in {city}**")
        fig = px.scatter(same, x="car_age", y="price", opacity=0.45, hover_data=["variant", "km_driven"],
                         labels={"car_age": "Age (years)", "price": "Asking price (₹)"})
        med = same.groupby("car_age")["price"].median().reset_index()
        fig.add_trace(go.Scatter(x=med["car_age"], y=med["price"], mode="lines", name="Median",
                                 line=dict(color="#555")))
        fig.add_trace(go.Scatter(x=[car["car_age"]], y=[car["price"]], mode="markers", name="This car",
                                 marker=dict(size=16, color="#e67e22", symbol="star")))
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------- market context
with tab_market:
    st.markdown("**Every matching car: asking price vs age, coloured by verdict**")
    fig = px.scatter(segment, x="car_age", y="price", color="deal_flag", color_discrete_map=FLAG_COLORS,
                     hover_data=["car", "variant", "km_driven", "ownership"],
                     labels={"car_age": "Age (years)", "price": "Asking price (₹)", "deal_flag": "Verdict"})
    st.plotly_chart(fig.update_layout(height=420), use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.markdown(f"**Median price by brand and body type in {city}**")
        g = city_df.groupby(["brand", "body_type"])["price"].median().reset_index()
        st.plotly_chart(px.bar(g, x="brand", y="price", color="body_type", barmode="group",
                               labels={"price": "Median price (₹)", "brand": "", "body_type": "Body"})
                        .update_layout(height=380), use_container_width=True)
    with b:
        st.markdown(f"**How prices fall with age in {city}**")
        dep = city_df.groupby(["car_age", "body_type"])["price"].median().reset_index()
        st.plotly_chart(px.line(dep, x="car_age", y="price", color="body_type", markers=True,
                                labels={"car_age": "Age (years)", "price": "Median price (₹)", "body_type": "Body"})
                        .update_layout(height=380), use_container_width=True)

# ---------------------------------------------------------------- method
with tab_how:
    m = model.metrics
    st.markdown(f"""
**1. Fair price.** Two models learn what a listing *should* cost from brand, model, variant, fuel,
transmission, body type, seller, age, km driven, km per year, owner count, seats and number of listed
features, and their predictions are averaged: a ridge regression, which lets a rare trim borrow from
every car sharing its variant words ("VXI", "AMT", "1.2"...), and LightGBM, which captures non-linear
depreciation. Both are trained on log(price). Each car gets three numbers: a low (P10), middle (P50)
and high (P90) fair price. The range width comes from LightGBM quantile models and is then calibrated
(conformal prediction) separately for each price tier and for rare car models, so that in every group
about 10% of asking prices fall below P10 and 10% above P90. Without this, the model's pull toward the
average price labelled cheap cars "Great deal" and expensive ones "Overpriced" far too often.

**2. No car prices itself.** Each listing's fair price comes from a model trained on the *other*
listings (5-fold out-of-fold predictions), so a car's own asking price never leaks into its estimate.

**3. Value score.** {DEFAULT_WEIGHTS['deal']:.0%} deal (how far below P50 it is listed; 20% below = full marks),
plus mileage, age and owners compared with the other cars that match your filters. You can reweight these.

**Model quality** (data as of {m.get('data_as_of')}, {m.get('rows', 0):,} listings):
""")
    rows = []
    for split, name in [("cv_random", "Random 5-fold"), ("cv_unseen_model", "Unseen car models")]:
        for algo, r in m.get(split, {}).items():
            rows.append({"Validation": name, "Model": algo, "MAE": inr(r["mae_inr"]),
                         "Median error": inr(r["median_ae_inr"]), "MAPE": f"{r['mape_pct']:.1f}%"})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.markdown(f"""
P10–P90 range contains the asking price for **{m.get('p10_p90_coverage_pct', float('nan')):.0f}%** of listings
(ideal ≈ 80%), checked on listings the calibration did not see:
""")
    cal = m.get("calibration", {}).get("by_group", {})
    if cal:
        st.dataframe(pd.DataFrame([
            {"Group": g, "Listings": r["n"], "Inside P10–P90": f"{r['inside_pct']:.0f}%",
             "Below P10 (target 10%)": f"{r['below_p10_pct']:.0f}%",
             "Above P90 (target 10%)": f"{r['above_p90_pct']:.0f}%"}
            for g, r in cal.items()]), hide_index=True)
    st.markdown("""

**Limitations.** These are asking prices, not sale prices. Each snapshot only shows cars listed that day.
Only Cars24 stock is covered. The model can't see condition, accident history or service records,
so a big "deal" can also mean something the photos don't show. Always inspect the car.
""")
