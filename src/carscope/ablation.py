"""Which features and model actually earn their place? Reproducible ablation.

    python -m carscope.ablation            # writes reports/ablation.md and .json

Every configuration is scored on the *same* folds:
  * random:  5-fold KFold, repeated 3 times with different shuffles
  * unseen:  5-fold GroupKFold by car model (can it price a model it never saw?)
Errors are reported per fold, so a gain can be compared with fold-to-fold noise
and with a paired difference against the baseline on the same folds.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from . import config
from .model import (BASELINE_CAT, BASELINE_NUM, CAT_FEATURES, MODEL_NUM, LgbFeaturizer,
                    make_lgbm, make_ridge, prepare, ridge_columns)

log = logging.getLogger("carscope.ablation")

# ------------------------------------------------ hierarchical target encoding

def _shrunk_means(keys: pd.Series, y: np.ndarray, prior: pd.Series | float, k: float) -> pd.Series:
    """Per-key mean of y shrunk toward `prior` (per-row prior or a scalar):
    (sum + k*prior) / (n + k). Small groups stay close to their parent level."""
    g = pd.DataFrame({"key": keys.to_numpy(), "y": y,
                      "prior": prior if np.isscalar(prior) else prior.to_numpy()})
    agg = g.groupby("key").agg(s=("y", "sum"), n=("y", "size"), prior=("prior", "first"))
    return (agg["s"] + k * agg["prior"]) / (agg["n"] + k)


LEVELS = [["brand"], ["brand", "model"], ["brand", "model", "variant"]]


class HierarchicalEncoder:
    """brand -> brand|model -> brand|model|variant mean log price, each level shrunk
    toward its parent (empirical-Bayes style). An unseen variant falls back to its
    model, an unseen model to its brand, an unseen brand to the global mean."""

    def __init__(self, k: float = 5.0):
        self.k = k

    @staticmethod
    def _key(df: pd.DataFrame, cols: list[str]) -> pd.Series:
        return df[cols].astype(str).agg("|".join, axis=1)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> "HierarchicalEncoder":
        self.global_ = float(y.mean())
        self.tables_ = []
        prior = pd.Series(self.global_, index=df.index)
        for cols in LEVELS:
            key = self._key(df, cols)
            table = _shrunk_means(key, y, prior, self.k)
            self.tables_.append(table)
            prior = key.map(table)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        prev = pd.Series(self.global_, index=df.index)
        for cols, table in zip(LEVELS, self.tables_):
            enc = self._key(df, cols).map(table).astype(float).fillna(prev)
            out["te_" + "_".join(cols[-1:])] = enc
            prev = enc
        return out

    def fit_transform_oof(self, df: pd.DataFrame, y: np.ndarray, n_splits: int = 5,
                          seed: int = 0) -> pd.DataFrame:
        """Encodings for the training rows themselves, each computed without that row
        (inner K-fold), so the downstream model never sees its own target leak in."""
        out = pd.DataFrame(index=df.index, columns=["te_brand", "te_model", "te_variant"], dtype=float)
        for tr, te in KFold(n_splits, shuffle=True, random_state=seed).split(df):
            enc = HierarchicalEncoder(self.k).fit(df.iloc[tr], y[tr]).transform(df.iloc[te])
            out.iloc[te] = enc.to_numpy()
        self.fit(df, y)
        return out


# ------------------------------------------------------------------- models

@dataclass
class Config:
    name: str
    fit_predict: Callable[[pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray]
    note: str = ""


def ridge_cfg(name, cat, num, tokens=False, note=""):
    cols = ridge_columns(cat, num, tokens)

    def fp(train, y, test):
        return make_ridge(cat, num, tokens).fit(train[cols], y).predict(test[cols])
    return Config(name, fp, note)


def lgb_cfg(name, cat, num, te=False, tokens=False, note="", seed=42):
    def fp(train, y, test):
        feat = LgbFeaturizer(cat, num, tokens).fit(train)
        X_tr, X_te = feat.transform(train), feat.transform(test)
        if te:
            enc = HierarchicalEncoder()
            X_tr = pd.concat([X_tr, enc.fit_transform_oof(train, y, seed=seed)], axis=1)
            X_te = pd.concat([X_te, enc.transform(test)], axis=1)
        return make_lgbm(seed=seed).fit(X_tr, y).predict(X_te)
    return Config(name, fp, note)


def blend_cfg(name, a: Config, b: Config, w: float = 0.5, note=""):
    def fp(train, y, test):
        return w * a.fit_predict(train, y, test) + (1 - w) * b.fit_predict(train, y, test)
    return Config(name, fp, note)


ALL_CAT = CAT_FEATURES    # baseline + seller_type
ALL_NUM = MODEL_NUM       # baseline + n_features, seats, age², log km


def configs() -> list[Config]:
    ridge_best = ridge_cfg("ridge + extra + variant words", ALL_CAT, ALL_NUM, tokens=True)
    lgb_te = lgb_cfg("lightgbm + extra + hierarchical TE", ALL_CAT, ALL_NUM, te=True)
    lgb_extra = lgb_cfg("lightgbm + extra", ALL_CAT, ALL_NUM)
    lgb_words = lgb_cfg("lightgbm + extra + variant words", ALL_CAT, ALL_NUM, tokens=True)
    return [
        ridge_cfg("ridge (original baseline)", BASELINE_CAT, BASELINE_NUM, note="the bar every change must clear"),
        lgb_cfg("lightgbm (original app model)", BASELINE_CAT, BASELINE_NUM),
        ridge_cfg("ridge + extra", ALL_CAT, ALL_NUM, note="+ n_features, seller_type, seats, age², log km"),
        ridge_best,
        lgb_extra,
        lgb_te,
        lgb_words,
        blend_cfg("blend: ridge words + lightgbm TE", ridge_best, lgb_te),
        blend_cfg("blend: ridge words + lightgbm extra", ridge_best, lgb_extra,
                  note="50/50 average of log-price predictions; weight fixed, not tuned"),
        blend_cfg("blend: ridge words + lightgbm words", ridge_best, lgb_words,
                  note="chosen: the app's fair price (carscope.model.FairPriceModel)"),
    ]


# ------------------------------------------------------------------ scoring

def _fold_metrics(price: np.ndarray, pred_log: np.ndarray) -> dict:
    pred = np.exp(pred_log)
    ape = np.abs(price - pred) / price
    return {"mape_pct": float(ape.mean() * 100),
            "median_ape_pct": float(np.median(ape) * 100),
            "mae_inr": float(np.abs(price - pred).mean()),
            "rmse_log": float(np.sqrt(np.mean((np.log(price) - pred_log) ** 2)))}


def splits(df: pd.DataFrame, scheme: str, n_splits: int = 5, repeats: int = 3, seed: int = 42):
    if scheme == "random":
        for r in range(repeats):
            yield from KFold(n_splits, shuffle=True, random_state=seed + r).split(df)
    elif scheme == "unseen_model":
        yield from GroupKFold(n_splits).split(df, groups=df["model"])
    else:
        raise ValueError(scheme)


def run(df: pd.DataFrame, cfgs: list[Config] | None = None) -> dict:
    df = prepare(df).reset_index(drop=True)
    cfgs = cfgs or configs()
    y = np.log(df["price"].to_numpy(dtype=float))
    price = df["price"].to_numpy(dtype=float)
    results: dict = {}
    for scheme in ["random", "unseen_model"]:
        folds = list(splits(df, scheme))
        results[scheme] = {}
        for cfg in cfgs:
            log.info("%s | %s", scheme, cfg.name)
            per_fold = []
            for tr, te in folds:
                pred = cfg.fit_predict(df.iloc[tr], y[tr], df.iloc[te])
                per_fold.append(_fold_metrics(price[te], pred))
            results[scheme][cfg.name] = {"note": cfg.note, "folds": per_fold}
    return summarise(results, baseline=cfgs[0].name)


def summarise(results: dict, baseline: str) -> dict:
    for scheme, by_cfg in results.items():
        base = np.array([f["mape_pct"] for f in by_cfg[baseline]["folds"]])
        for name, r in by_cfg.items():
            m = np.array([f["mape_pct"] for f in r["folds"]])
            diff = m - base
            r["mape_pct_mean"] = float(m.mean())
            r["mape_pct_sd"] = float(m.std(ddof=1))
            r["median_ape_pct_mean"] = float(np.mean([f["median_ape_pct"] for f in r["folds"]]))
            r["mae_inr_mean"] = float(np.mean([f["mae_inr"] for f in r["folds"]]))
            # Paired: same folds for every config, so compare fold by fold.
            r["vs_baseline_pp"] = float(diff.mean())
            r["vs_baseline_se"] = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else 0.0
            r["wins_vs_baseline"] = f"{int((diff < 0).sum())}/{len(diff)}"
    return results


def to_markdown(results: dict, rows: int) -> str:
    titles = {"random": "Random split (5-fold × 3 repeats = 15 folds)",
              "unseen_model": "Unseen car model (5-fold grouped by model)"}
    lines = ["# Fair-price model ablation", "",
             f"{rows:,} listings. Lower is better. *vs baseline* is the paired mean change in "
             "MAPE against the original ridge baseline on the same folds (± 1 standard error); "
             "*wins* counts folds where the configuration beat it.", ""]
    for scheme, by_cfg in results.items():
        lines += [f"## {titles[scheme]}", "",
                  "| Configuration | MAPE % (± sd) | Median APE % | MAE ₹ | vs baseline (pp) | Wins |",
                  "|---|---|---|---|---|---|"]
        for name, r in by_cfg.items():
            lines.append(f"| {name} | {r['mape_pct_mean']:.2f} ± {r['mape_pct_sd']:.2f} | "
                         f"{r['median_ape_pct_mean']:.2f} | {r['mae_inr_mean']:,.0f} | "
                         f"{r['vs_baseline_pp']:+.2f} ± {r['vs_baseline_se']:.2f} | {r['wins_vs_baseline']} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = pd.read_parquet(config.LISTINGS_PATH)
    results = run(df)
    out = config.ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "ablation.json").write_text(json.dumps(results, indent=2))
    md = to_markdown(results, len(df))
    (out / "ablation.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
