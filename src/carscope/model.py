"""Fair-price model: what *should* this listing cost, given what it is?

Target is log(price). The main model is LightGBM with native categoricals; Ridge on
one-hot features is the baseline it has to beat. Three quantile models (P10/P50/P90)
give a fair-price *range* rather than a single number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT_FEATURES = ["brand", "model", "fuel_type", "transmission", "body_type", "city"]
NUM_FEATURES = ["car_age", "km_driven", "km_per_year", "ownership"]
FEATURES = CAT_FEATURES + NUM_FEATURES
QUANTILES = {"fair_p10": 0.10, "fair_p50": 0.50, "fair_p90": 0.90}

LGB_PARAMS = dict(
    n_estimators=700, learning_rate=0.03, num_leaves=15, min_child_samples=10,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    cat_smooth=10, min_data_per_group=5, verbose=-1,
)


def make_X(df: pd.DataFrame, categories: dict[str, list] | None = None) -> pd.DataFrame:
    """Feature matrix with categoricals pinned to the training categories."""
    X = df[FEATURES].copy()
    for col in CAT_FEATURES:
        cats = categories[col] if categories else sorted(X[col].astype(str).unique())
        X[col] = pd.Categorical(X[col].astype(str), categories=cats)
    for col in NUM_FEATURES:
        X[col] = X[col].astype(float)
    return X


def make_lgbm(alpha: float | None = None, seed: int = 42) -> lgb.LGBMRegressor:
    if alpha is None:
        return lgb.LGBMRegressor(objective="regression", random_state=seed, **LGB_PARAMS)
    return lgb.LGBMRegressor(objective="quantile", alpha=alpha, random_state=seed, **LGB_PARAMS)


def make_ridge():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=3), CAT_FEATURES),
        ("num", StandardScaler(), NUM_FEATURES),
    ])
    return make_pipeline(pre, Ridge(alpha=1.0))


def _metrics(y_true_price: np.ndarray, y_pred_price: np.ndarray) -> dict:
    err = np.abs(y_true_price - y_pred_price)
    return {
        "mae_inr": float(err.mean()),
        "median_ae_inr": float(np.median(err)),
        "mape_pct": float((err / y_true_price).mean() * 100),
    }


def cross_validate(df: pd.DataFrame, n_splits: int = 5, group_col: str | None = None,
                   seed: int = 42) -> dict:
    """CV metrics in rupees for Ridge vs LightGBM.

    group_col="model" keeps every listing of a car model in the same fold, which
    measures how well the model prices a car model it has never seen.
    """
    y = np.log(df["price"].to_numpy())
    splitter = (GroupKFold(n_splits=n_splits) if group_col
                else KFold(n_splits=n_splits, shuffle=True, random_state=seed))
    groups = df[group_col] if group_col else None
    preds = {"ridge": np.zeros(len(df)), "lightgbm": np.zeros(len(df))}
    for tr, te in splitter.split(df, y, groups):
        train, test = df.iloc[tr], df.iloc[te]
        ridge = make_ridge().fit(train[FEATURES], y[tr])
        preds["ridge"][te] = ridge.predict(test[FEATURES])
        cats = {c: sorted(train[c].astype(str).unique()) for c in CAT_FEATURES}
        gbm = make_lgbm(seed=seed).fit(make_X(train, cats), y[tr])
        preds["lightgbm"][te] = gbm.predict(make_X(test, cats))
    price = df["price"].to_numpy()
    return {name: _metrics(price, np.exp(p)) for name, p in preds.items()}


def _fit_quantiles(train: pd.DataFrame, seed: int) -> tuple[dict, dict]:
    y = np.log(train["price"].to_numpy())
    cats = {c: sorted(train[c].astype(str).unique()) for c in CAT_FEATURES}
    X = make_X(train, cats)
    models = {name: make_lgbm(alpha=a, seed=seed).fit(X, y) for name, a in QUANTILES.items()}
    return models, cats


def _predict_quantiles(models: dict, cats: dict, df: pd.DataFrame,
                       margin: float = 0.0) -> pd.DataFrame:
    """P10/P50/P90 fair prices. `margin` (log-price) widens P10 and P90 by the
    conformal correction from `conformal_margin`; P50 is left alone."""
    X = make_X(df, cats)
    logp = np.column_stack([models[n].predict(X) for n in QUANTILES])
    logp.sort(axis=1)  # quantile models are fit separately; stop P10 > P50 crossings
    logp[:, 0] -= margin
    logp[:, 2] += margin
    logp.sort(axis=1)  # a negative margin must not push P10 above P50
    return pd.DataFrame(np.exp(logp).round(-3), columns=list(QUANTILES), index=df.index)


TARGET_COVERAGE = 0.80  # P10-P90 should hold 80% of prices


def _conformity_scores(price: pd.Series, fair: pd.DataFrame) -> np.ndarray:
    """How far (log-price) each price sits outside its P10-P90 band; negative = inside."""
    logy = np.log(price.to_numpy(dtype=float))
    lo = np.log(fair["fair_p10"].to_numpy(dtype=float))
    hi = np.log(fair["fair_p90"].to_numpy(dtype=float))
    return np.maximum(lo - logy, logy - hi)


def _quantile_of_scores(scores: np.ndarray, coverage: float = TARGET_COVERAGE) -> float:
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)  # finite-sample correction
    return float(np.quantile(scores, level, method="higher"))


def conformal_margin(price: pd.Series, fair: pd.DataFrame,
                     coverage: float = TARGET_COVERAGE) -> float:
    """Conformalized quantile regression: the log-price amount to widen (or narrow)
    out-of-fold P10-P90 bands by so that `coverage` of prices fall inside them."""
    return _quantile_of_scores(_conformity_scores(price, fair), coverage)


def apply_margin(fair: pd.DataFrame, margin: float) -> pd.DataFrame:
    out = fair.copy()
    out["fair_p10"] = (out["fair_p10"] * np.exp(-margin)).round(-3)
    out["fair_p90"] = (out["fair_p90"] * np.exp(margin)).round(-3)
    out["fair_p10"] = np.minimum(out["fair_p10"], out["fair_p50"])
    out["fair_p90"] = np.maximum(out["fair_p90"], out["fair_p50"])
    return out


def crossfit_calibrated_coverage(price: pd.Series, fair: pd.DataFrame, n_splits: int = 5,
                                 seed: int = 42) -> float:
    """Honest coverage of the calibrated bands: each fold's margin is learned on the
    other folds' out-of-fold predictions, never on its own."""
    scores = _conformity_scores(price, fair)
    inside = np.zeros(len(scores), dtype=bool)
    for tr, te in KFold(n_splits=n_splits, shuffle=True, random_state=seed + 1).split(scores):
        inside[te] = scores[te] <= _quantile_of_scores(scores[tr])
    return float(inside.mean() * 100)


def oof_fair_prices(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Out-of-fold fair-price ranges: no listing is priced by a model that saw its price."""
    out = pd.DataFrame(index=df.index, columns=list(QUANTILES), dtype=float)
    for tr, te in KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(df):
        models, cats = _fit_quantiles(df.iloc[tr], seed)
        out.iloc[te] = _predict_quantiles(models, cats, df.iloc[te]).to_numpy()
    return out


def interval_coverage(df: pd.DataFrame, fair: pd.DataFrame) -> float:
    """Share of listings whose price falls inside P10-P90 (ideal is about 80%)."""
    inside = (df["price"] >= fair["fair_p10"]) & (df["price"] <= fair["fair_p90"])
    return float(inside.mean() * 100)


@dataclass
class PriceModel:
    models: dict
    categories: dict
    metrics: dict = field(default_factory=dict)
    n_train: int = 0
    data_as_of: str | None = None
    margin: float = 0.0  # conformal widening of P10/P90 in log-price

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return _predict_quantiles(self.models, self.categories, df, getattr(self, "margin", 0.0))

    def explain(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-feature SHAP contributions (TreeSHAP, log-price space) from the P50 model.

        Columns: one per feature plus "base". exp(contribution) - 1 is the % effect
        of that feature on the fair price relative to the average listing.
        """
        X = make_X(df, self.categories)
        contrib = self.models["fair_p50"].predict(X, pred_contrib=True)
        return pd.DataFrame(contrib, columns=FEATURES + ["base"], index=df.index)


def train_final(df: pd.DataFrame, seed: int = 42, metrics: dict | None = None,
                margin: float = 0.0) -> PriceModel:
    models, cats = _fit_quantiles(df, seed)
    as_of = str(df["scraped_at"].max()) if "scraped_at" in df else None
    return PriceModel(models=models, categories=cats, metrics=metrics or {},
                      n_train=len(df), data_as_of=as_of, margin=margin)
