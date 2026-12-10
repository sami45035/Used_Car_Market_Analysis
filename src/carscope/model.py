"""Fair-price model: what *should* this listing cost, given what it is?

Target is log(price). The fair price (P50) is a 50/50 blend of two models that
make different kinds of mistakes:
  * Ridge on one-hot categories, scaled numbers and *variant words*
    ("VXI PLUS 1.2 AMT" -> VXI, PLUS, 1.2, AMT), so a rare trim borrows from
    every other car sharing those words.
  * LightGBM on the same inputs, which picks up non-linear depreciation.
LightGBM quantile models (P10/P90) set how wide each car's range is; the range
is centred on the blend and then conformally calibrated per group (see `Calibration`).

Why this design: see `python -m carscope.ablation` (reports/ablation.md). The old
LightGBM-only model did not beat the simple ridge baseline; the added inputs and
the blend cut random-split MAPE from 12.2% to 9.4% and unseen-car-model MAPE from
22.8% to 18.3%, winning on every fold. Hierarchical target encoding was tried and
dropped: it hurt on unseen car models.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Inputs as they appear in the listings table.
CAT_FEATURES = ["brand", "model", "fuel_type", "transmission", "body_type", "city", "seller_type"]
NUM_FEATURES = ["car_age", "km_driven", "km_per_year", "ownership", "n_features", "seats"]
TEXT_FEATURE = "variant"
# What explanations report on: every model input is credited to one of these.
FEATURES = CAT_FEATURES + NUM_FEATURES + [TEXT_FEATURE]

# Derived model inputs and the listing field each one is credited to.
DERIVED_NUM = ["age_sq", "log_km"]
DERIVED_FROM = {"age_sq": "car_age", "log_km": "km_driven", "variant_tokens": TEXT_FEATURE}
MODEL_NUM = NUM_FEATURES + DERIVED_NUM

# The original, smaller feature set: kept as the baseline every change must beat.
BASELINE_CAT = ["brand", "model", "fuel_type", "transmission", "body_type", "city"]
BASELINE_NUM = ["car_age", "km_driven", "km_per_year", "ownership"]

QUANTILES = {"fair_p10": 0.10, "fair_p50": 0.50, "fair_p90": 0.90}
BLEND_WEIGHT = 0.5  # ridge share of the blend; fixed, not tuned on the test folds
TOKEN_PATTERN = r"[A-Z0-9.]+"

LGB_PARAMS = dict(
    n_estimators=700, learning_rate=0.03, num_leaves=15, min_child_samples=10,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    cat_smooth=10, min_data_per_group=5, verbose=-1,
)


# ------------------------------------------------------------------ inputs

def variant_tokens(s: pd.Series) -> pd.Series:
    """'VXI PLUS 1.2 AMT (O)' -> 'VXI PLUS 1.2 AMT O': trim words shared across models."""
    return s.fillna("").astype(str).str.upper().map(lambda v: " ".join(re.findall(TOKEN_PATTERN, v)))


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived model inputs. Safe to call more than once."""
    out = df.copy()
    out["age_sq"] = out["car_age"].astype(float) ** 2
    out["log_km"] = np.log1p(out["km_driven"].astype(float))
    out["variant_tokens"] = variant_tokens(out[TEXT_FEATURE])
    return out


def as_category(values: pd.Series, cats: list) -> pd.Categorical:
    """Categorical pinned to the training categories; unseen values become missing.
    (Passing unseen values straight to pd.Categorical is deprecated and will raise.)"""
    v = values.astype(str)
    return pd.Categorical(v.where(v.isin(cats)), categories=cats)


def _vectorizer(min_df: int) -> CountVectorizer:
    return CountVectorizer(binary=True, min_df=min_df, token_pattern=TOKEN_PATTERN, lowercase=False)


def ridge_columns(cat: list[str], num: list[str], tokens: bool) -> list[str]:
    return cat + num + (["variant_tokens"] if tokens else [])


def make_ridge(cat: list[str] = CAT_FEATURES, num: list[str] = MODEL_NUM, tokens: bool = True,
               alpha: float = 1.0) -> Pipeline:
    parts = [
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=3), cat),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ]
    if tokens:
        parts.append(("tok", _vectorizer(min_df=3), "variant_tokens"))
    return make_pipeline(ColumnTransformer(parts), Ridge(alpha=alpha))


class LgbFeaturizer:
    """LightGBM input matrix: native categoricals pinned to the training categories,
    numbers as float (NaN allowed) and, optionally, one 0/1 column per common variant
    word. Trees need enough rows per split, so words are kept only if in >= min_df rows."""

    def __init__(self, cat: list[str] = CAT_FEATURES, num: list[str] = MODEL_NUM,
                 tokens: bool = True, min_df: int = 10):
        self.cat, self.num, self.tokens, self.min_df = cat, num, tokens, min_df

    def fit(self, df: pd.DataFrame) -> "LgbFeaturizer":
        self.categories_ = {c: sorted(df[c].astype(str).unique()) for c in self.cat}
        self.vec_ = _vectorizer(self.min_df).fit(df["variant_tokens"]) if self.tokens else None
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.cat + self.num].copy()
        for c in self.cat:
            X[c] = as_category(X[c], self.categories_[c])
        for c in self.num:
            X[c] = X[c].astype(float)
        if self.vec_ is not None:
            words = self.vec_.transform(df["variant_tokens"]).toarray().astype(float)
            cols = [f"tok_{w}" for w in self.vec_.get_feature_names_out()]
            X = pd.concat([X, pd.DataFrame(words, index=df.index, columns=cols)], axis=1)
        return X


def make_lgbm(alpha: float | None = None, seed: int = 42) -> lgb.LGBMRegressor:
    if alpha is None:
        return lgb.LGBMRegressor(objective="regression", random_state=seed, **LGB_PARAMS)
    return lgb.LGBMRegressor(objective="quantile", alpha=alpha, random_state=seed, **LGB_PARAMS)


def _source_feature(name: str) -> str:
    """Model input column -> the listing field it is credited to in explanations."""
    if name.startswith("tok_"):
        return TEXT_FEATURE
    return DERIVED_FROM.get(name, name)


# ------------------------------------------------------------------ the model

class FairPriceModel:
    """Blend of ridge and LightGBM on log price, plus LightGBM quantile models
    that set each car's range width."""

    def __init__(self, seed: int = 42, weight: float = BLEND_WEIGHT, quantiles: bool = True):
        self.seed, self.weight, self.quantiles = seed, weight, quantiles

    def fit(self, df: pd.DataFrame) -> "FairPriceModel":
        d = prepare(df)
        y = np.log(d["price"].to_numpy(dtype=float))
        cols = ridge_columns(CAT_FEATURES, MODEL_NUM, tokens=True)
        self.ridge_ = make_ridge().fit(d[cols], y)
        Xt = self.ridge_[:-1].transform(d[cols])
        self.ridge_mean_ = np.asarray(Xt.mean(axis=0)).ravel()
        self.feat_ = LgbFeaturizer().fit(d)
        X = self.feat_.transform(d)
        self.lgb_ = make_lgbm(seed=self.seed).fit(X, y)
        self.q_ = ({n: make_lgbm(alpha=QUANTILES[n], seed=self.seed).fit(X, y)
                    for n in ("fair_p10", "fair_p90")} if self.quantiles else {})
        return self

    def component_logs(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Log-price predictions of each part: ridge, lightgbm and their blend."""
        d = prepare(df)
        r = self.ridge_.predict(d[ridge_columns(CAT_FEATURES, MODEL_NUM, tokens=True)])
        g = self.lgb_.predict(self.feat_.transform(d))
        return {"ridge": r, "lightgbm": g, "blend": self.weight * r + (1 - self.weight) * g}

    def predict(self, df: pd.DataFrame, margin: float = 0.0) -> pd.DataFrame:
        """Uncalibrated P10/P50/P90 fair prices in rupees (see `Calibration`).
        `margin` (log-price) widens both ends; P50 is left alone."""
        d = prepare(df)
        X = self.feat_.transform(d)
        parts = self.component_logs(d)
        mid, gbm = parts["blend"], parts["lightgbm"]
        # Range width comes from the quantile models, measured from LightGBM's own
        # centre, then re-centred on the blend. Clip so P10 <= P50 <= P90.
        lo = mid - np.maximum(gbm - self.q_["fair_p10"].predict(X), 0) - margin
        hi = mid + np.maximum(self.q_["fair_p90"].predict(X) - gbm, 0) + margin
        lo, hi = np.minimum(lo, mid), np.maximum(hi, mid)
        logp = np.column_stack([lo, mid, hi])
        return pd.DataFrame(np.exp(logp).round(-3), columns=list(QUANTILES), index=df.index)

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Exact additive explanation of the blended log fair price.

        Ridge is linear, so its part is coef * (x - training mean) per input column;
        LightGBM's part is TreeSHAP. Both are summed per listing field and blended
        with the same weight as the prediction, so per row
        base + sum(features) == log(P50) (before rounding)."""
        d = prepare(df)
        cols = ridge_columns(CAT_FEATURES, MODEL_NUM, tokens=True)
        pre, ridge = self.ridge_[:-1], self.ridge_[-1]
        Xt = pre.transform(d[cols])
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        r_contrib = (Xt - self.ridge_mean_) * ridge.coef_
        r_base = ridge.intercept_ + float(self.ridge_mean_ @ ridge.coef_)
        r = pd.DataFrame(0.0, index=df.index, columns=FEATURES)
        for j, name in enumerate(pre.get_feature_names_out()):
            r[self._ridge_source(name)] += r_contrib[:, j]

        X = self.feat_.transform(d)
        shap = self.lgb_.predict(X, pred_contrib=True)
        g = pd.DataFrame(0.0, index=df.index, columns=FEATURES)
        for j, name in enumerate(X.columns):
            g[_source_feature(name)] += shap[:, j]

        w = self.weight
        out = w * r + (1 - w) * g
        out["base"] = w * r_base + (1 - w) * shap[:, -1]
        return out

    @staticmethod
    def _ridge_source(name: str) -> str:
        block, _, col = name.partition("__")
        if block == "tok":
            return TEXT_FEATURE
        if block == "num":
            return DERIVED_FROM.get(col, col)
        # one-hot names are "<column>_<value>"; pick the longest matching column
        return max((c for c in CAT_FEATURES if col.startswith(c + "_")), key=len)


# ------------------------------------------------------------- validation

def _metrics(y_true_price: np.ndarray, y_pred_price: np.ndarray) -> dict:
    err = np.abs(y_true_price - y_pred_price)
    return {
        "mae_inr": float(err.mean()),
        "median_ae_inr": float(np.median(err)),
        "mape_pct": float((err / y_true_price).mean() * 100),
    }


def cross_validate(df: pd.DataFrame, n_splits: int = 5, group_col: str | None = None,
                   seed: int = 42) -> dict:
    """CV metrics in rupees for the original ridge baseline, each part of the blend
    and the blend itself (the app's fair price).

    group_col="model" keeps every listing of a car model in the same fold, which
    measures how well the model prices a car model it has never seen.
    """
    d = prepare(df).reset_index(drop=True)
    y = np.log(d["price"].to_numpy(dtype=float))
    splitter = (GroupKFold(n_splits=n_splits) if group_col
                else KFold(n_splits=n_splits, shuffle=True, random_state=seed))
    groups = d[group_col] if group_col else None
    names = ["baseline ridge", "ridge", "lightgbm", "blend"]
    preds = {n: np.zeros(len(d)) for n in names}
    base_cols = ridge_columns(BASELINE_CAT, BASELINE_NUM, tokens=False)
    for tr, te in splitter.split(d, y, groups):
        train, test = d.iloc[tr], d.iloc[te]
        base = make_ridge(BASELINE_CAT, BASELINE_NUM, tokens=False).fit(train[base_cols], y[tr])
        preds["baseline ridge"][te] = base.predict(test[base_cols])
        parts = FairPriceModel(seed=seed, quantiles=False).fit(train).component_logs(test)
        for n in ("ridge", "lightgbm", "blend"):
            preds[n][te] = parts[n]
    price = d["price"].to_numpy(dtype=float)
    return {n: _metrics(price, np.exp(p)) for n, p in preds.items()}


TARGET_COVERAGE = 0.80  # P10-P90 should hold 80% of prices: 10% below, 10% above
RARE_MODEL_MAX = 4      # car models with this many training listings or fewer are "rare"
MIN_GROUP = 30          # smaller calibration groups fall back to the overall margins


def calibration_groups(df: pd.DataFrame, fair_p50: pd.Series, model_counts: dict) -> pd.Series:
    """Mondrian calibration group per listing, from things known *before* its price:
    "rare model" if its car model had <= RARE_MODEL_MAX training listings, otherwise
    the price tier of its *predicted* fair price. (Grouping by the actual price would
    condition on the answer.)"""
    from .features import PRICE_BINS, PRICE_LABELS
    tier = pd.cut(fair_p50, bins=PRICE_BINS, labels=PRICE_LABELS).astype(str)
    n = df["model"].map(model_counts).fillna(0)
    return tier.where(n > RARE_MODEL_MAX, "Rare model")


def _side_scores(price: pd.Series, fair: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """How far (log-price) each price sits below P10 and above P90; negative = inside."""
    logy = np.log(price.to_numpy(dtype=float))
    lo = np.log(fair["fair_p10"].to_numpy(dtype=float))
    hi = np.log(fair["fair_p90"].to_numpy(dtype=float))
    return lo - logy, logy - hi


def _quantile_of_scores(scores: np.ndarray, level: float) -> float:
    n = len(scores)
    q = min(1.0, np.ceil((n + 1) * level) / n)  # finite-sample correction
    return float(np.quantile(scores, q, method="higher"))


@dataclass
class Calibration:
    """Asymmetric, group-wise (Mondrian) conformal margins in log-price.

    For each group, P10 is moved so that 10% of out-of-fold prices fall below it and
    P90 so that 10% fall above it. Calibrating each side separately also fixes the
    model's pull toward the average price, which otherwise labels cheap cars
    "Great deal" and expensive ones "Overpriced" far too often."""
    margins: dict                     # group -> (lower, upper)
    overall: tuple[float, float]
    model_counts: dict
    coverage: float = TARGET_COVERAGE

    @classmethod
    def fit(cls, df: pd.DataFrame, fair: pd.DataFrame, model_counts: dict,
            coverage: float = TARGET_COVERAGE) -> "Calibration":
        tail = 1 - (1 - coverage) / 2      # 0.9: each side holds 10%
        below, above = _side_scores(df["price"], fair)
        groups = calibration_groups(df, fair["fair_p50"], model_counts).to_numpy()
        overall = (_quantile_of_scores(below, tail), _quantile_of_scores(above, tail))
        margins = {}
        for g in np.unique(groups):
            m = groups == g
            if m.sum() >= MIN_GROUP:
                margins[g] = (_quantile_of_scores(below[m], tail), _quantile_of_scores(above[m], tail))
        return cls(margins, overall, model_counts, coverage)

    def apply(self, df: pd.DataFrame, fair: pd.DataFrame) -> pd.DataFrame:
        groups = calibration_groups(df, fair["fair_p50"], self.model_counts)
        lo_m = groups.map(lambda g: self.margins.get(g, self.overall)[0]).to_numpy(dtype=float)
        hi_m = groups.map(lambda g: self.margins.get(g, self.overall)[1]).to_numpy(dtype=float)
        out = fair.copy()
        out["fair_p10"] = np.minimum((fair["fair_p10"] * np.exp(-lo_m)).round(-3), fair["fair_p50"])
        out["fair_p90"] = np.maximum((fair["fair_p90"] * np.exp(hi_m)).round(-3), fair["fair_p50"])
        return out


def model_counts(df: pd.DataFrame) -> dict:
    return df["model"].value_counts().to_dict()


def crossfit_calibration_report(df: pd.DataFrame, fair: pd.DataFrame, n_splits: int = 5,
                                seed: int = 42) -> dict:
    """Honest check of the calibrated ranges: each fold is calibrated on the other
    folds' out-of-fold predictions only. Returns overall and per-group shares of
    prices inside P10-P90, below P10 and above P90 (targets 80 / 10 / 10)."""
    counts = model_counts(df)
    calibrated = fair.copy()
    for tr, te in KFold(n_splits=n_splits, shuffle=True, random_state=seed + 1).split(df):
        cal = Calibration.fit(df.iloc[tr], fair.iloc[tr], counts)
        calibrated.iloc[te] = cal.apply(df.iloc[te], fair.iloc[te]).to_numpy()
    groups = calibration_groups(df, fair["fair_p50"], counts)
    below = df["price"] < calibrated["fair_p10"]
    above = df["price"] > calibrated["fair_p90"]

    def summary(mask):
        return {"n": int(mask.sum()),
                "inside_pct": float((~below[mask] & ~above[mask]).mean() * 100),
                "below_p10_pct": float(below[mask].mean() * 100),
                "above_p90_pct": float(above[mask].mean() * 100)}
    report = {"overall": summary(pd.Series(True, index=df.index))}
    report["by_group"] = {g: summary(groups == g) for g in sorted(groups.unique())}
    return report


def oof_fair_prices(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Out-of-fold fair-price ranges: no listing is priced by a model that saw its price."""
    out = pd.DataFrame(index=df.index, columns=list(QUANTILES), dtype=float)
    for tr, te in KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(df):
        est = FairPriceModel(seed=seed).fit(df.iloc[tr])
        out.iloc[te] = est.predict(df.iloc[te]).to_numpy()
    return out


def interval_coverage(df: pd.DataFrame, fair: pd.DataFrame) -> float:
    """Share of listings whose price falls inside P10-P90 (ideal is about 80%)."""
    inside = (df["price"] >= fair["fair_p10"]) & (df["price"] <= fair["fair_p90"])
    return float(inside.mean() * 100)


@dataclass
class PriceModel:
    """What the app loads: the fitted model plus its calibration and metrics."""
    estimator: FairPriceModel
    metrics: dict = field(default_factory=dict)
    n_train: int = 0
    data_as_of: str | None = None
    calibration: Calibration | None = None  # conformal correction of P10/P90

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        fair = self.estimator.predict(df)
        return self.calibration.apply(df, fair) if self.calibration else fair

    def explain(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-feature contributions to the log fair price (columns FEATURES + "base").
        exp(contribution) - 1 is the % effect of that feature on the fair price
        relative to the average listing."""
        return self.estimator.contributions(df)


def train_final(df: pd.DataFrame, seed: int = 42, metrics: dict | None = None,
                calibration: Calibration | None = None) -> PriceModel:
    as_of = str(df["scraped_at"].max()) if "scraped_at" in df else None
    return PriceModel(estimator=FairPriceModel(seed=seed).fit(df), metrics=metrics or {},
                      n_train=len(df), data_as_of=as_of, calibration=calibration)
