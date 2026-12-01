"""Baseline model families: a return regressor plus a direction classifier.

Every family trains on matured labels inside the array it receives (truncated at the
fit cutoff) and predicts from the array truncated at the origin. Each family pairs a
return model with the classification twin of the same learner for prob_up, trained
on the same rows with label int(return > 0). Risk is shared by all families:
the stock's 20-session volatility at the origin times sqrt(horizon).
"""

import math
from dataclasses import dataclass

import numpy as np

from forecast_agents.baselines import features as F

SEED = 0
FAMILIES = ("zero", "mean", "ridge", "ar", "hgb", "rf", "lgbm")


@dataclass(frozen=True)
class Config:
    family: str
    params: tuple = ()  # sorted (name, value) pairs, so configs are hashable and comparable

    @classmethod
    def make(cls, family, **params):
        if family not in FAMILIES:
            raise ValueError(f"Unknown baseline family {family!r}")
        return cls(family, tuple(sorted(params.items())))

    @property
    def name(self):
        inside = ",".join(f"{key}={value:g}" if isinstance(value, float) else f"{key}={value}"
                          for key, value in self.params)
        return f"{self.family}({inside})"

    def get(self, key):
        return dict(self.params)[key]


def _rows(x, y):
    """Flatten (T, S, ...) arrays and keep rows with a matured label and complete features."""
    x2 = x.reshape(-1, x.shape[-1])
    y2 = y.reshape(-1)
    keep = np.isfinite(y2) & np.isfinite(x2).all(axis=1)
    return x2[keep], y2[keep]


def _constant_probability(y):
    up = float((y > 0).sum())
    return (up + 1) / (len(y) + 2)  # Laplace smoothing


class _Standardizer:
    def __init__(self, x):
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale == 0] = 1.0

    def __call__(self, x):
        return (x - self.mean) / self.scale


def _ridge(x, y, alpha):
    """Closed-form ridge with an unpenalized intercept, on already-standardized x."""
    y_mean = y.mean()
    weights = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ (y - y_mean))
    return weights, y_mean


def _learners(config):
    """Regressor and classifier factories for the scikit-learn/LightGBM families."""
    family = config.family
    if family == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        common = dict(max_iter=config.get("max_iter"), learning_rate=config.get("learning_rate"),
                      max_depth=config.get("max_depth"), min_samples_leaf=200,
                      early_stopping=False, random_state=SEED)
        return HistGradientBoostingRegressor(**common), HistGradientBoostingClassifier(**common)
    if family == "rf":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        common = dict(n_estimators=config.get("n_estimators"), max_depth=config.get("max_depth"),
                      min_samples_leaf=config.get("min_samples_leaf"), max_samples=0.5,
                      n_jobs=1, random_state=SEED)  # parallel averaging is not bit-reproducible
        return RandomForestRegressor(**common), RandomForestClassifier(**common)
    if family == "lgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        common = dict(n_estimators=config.get("n_estimators"), learning_rate=config.get("learning_rate"),
                      num_leaves=config.get("num_leaves"), min_child_samples=200,
                      random_state=SEED, n_jobs=1, verbose=-1)
        return LGBMRegressor(**common), LGBMClassifier(**common)
    raise ValueError(family)


def fit(closes, horizons, config):
    """Fit one model per horizon on closes truncated at the fit cutoff."""
    family = config.family
    state = {"config": config, "fits": 0, "models": {}}
    pooled = F.feature_matrix(closes) if family in {"ridge", "hgb", "rf", "lgbm"} else None
    lagged = F.lag_matrix(closes, config.get("lags")) if family == "ar" else None
    for h in horizons:
        y = F.labels(closes, h)
        if family == "zero":
            model = None
        elif family == "mean":
            window = config.get("window")
            recent = y[np.isfinite(y).all(axis=1)]
            recent = recent[-window:] if window else recent
            model = {"mean": recent.mean(axis=0),
                     "prob": np.array([_constant_probability(recent[:, s]) for s in range(recent.shape[1])])}
        elif family == "ridge":
            x, target = _rows(pooled, y)
            scaler = _Standardizer(x)
            weights, intercept = _ridge(scaler(x), target, config.get("alpha"))
            from sklearn.linear_model import LogisticRegression
            classifier = LogisticRegression(C=1.0 / config.get("alpha"), max_iter=1000)
            classifier.fit(scaler(x), target > 0)
            model = {"scaler": scaler, "weights": weights, "intercept": intercept,
                     "classifier": classifier, "fill": x.mean(axis=0)}
            state["fits"] += 2
        elif family == "ar":
            # Per-stock direct regression of the h-session return on recent daily returns.
            from sklearn.linear_model import LogisticRegression
            per_stock = []
            for s in range(closes.shape[1]):
                x, target = _rows(lagged[:, s:s + 1], y[:, s:s + 1])
                scaler = _Standardizer(x)
                weights, intercept = _ridge(scaler(x), target, config.get("alpha"))
                up = target > 0
                if up.all() or not up.any():
                    classifier = _constant_probability(target)
                else:
                    classifier = LogisticRegression(C=1.0 / config.get("alpha"), max_iter=1000)
                    classifier.fit(scaler(x), up)
                per_stock.append({"scaler": scaler, "weights": weights, "intercept": intercept,
                                  "classifier": classifier})
                state["fits"] += 2
            model = per_stock
        else:
            x, target = _rows(pooled, y) if family == "rf" else (
                pooled.reshape(-1, pooled.shape[-1])[np.isfinite(y.reshape(-1))],
                y.reshape(-1)[np.isfinite(y.reshape(-1))])  # boosting handles missing features
            regressor, classifier = _learners(config)
            regressor.fit(x, target)
            classifier.fit(x, target > 0)
            fill = np.nanmean(x, axis=0)
            model = {"regressor": regressor, "classifier": classifier, "fill": fill}
            state["fits"] += 2
        state["models"][h] = model
    return state


def _probability_up(classifier, x):
    if isinstance(classifier, float):
        return np.full(len(x), classifier)
    column = list(classifier.classes_).index(True)
    return classifier.predict_proba(x)[:, column]


def predict(closes, state, horizons):
    """Return {h: (prediction, prob_up, risk)} arrays over stocks, from closes ending at the origin."""
    config = state["config"]
    family = config.family
    volatility = F.volatility(closes)[-1]
    volatility = np.where(np.isfinite(volatility), volatility, np.nanmedian(volatility))
    last = None
    if family in {"ridge", "hgb", "rf", "lgbm"}:
        last = F.feature_matrix(closes)[-1]
    elif family == "ar":
        last = F.lag_matrix(closes, config.get("lags"))[-1]
    out = {}
    for h in horizons:
        model = state["models"][h]
        stocks = closes.shape[1]
        if family == "zero":
            prediction, prob = np.zeros(stocks), np.full(stocks, 0.5)
        elif family == "mean":
            prediction, prob = model["mean"], model["prob"]
        elif family == "ar":
            prediction, prob = np.empty(stocks), np.empty(stocks)
            for s, stock_model in enumerate(model):
                x = stock_model["scaler"](np.nan_to_num(last[s:s + 1]))
                prediction[s] = (x @ stock_model["weights"])[0] + stock_model["intercept"]
                prob[s] = _probability_up(stock_model["classifier"], x)[0]
        else:
            x = np.where(np.isfinite(last), last, model["fill"])
            if family == "ridge":
                scaled = model["scaler"](x)
                prediction = scaled @ model["weights"] + model["intercept"]
                prob = _probability_up(model["classifier"], scaled)
            else:
                prediction = model["regressor"].predict(x)
                prob = _probability_up(model["classifier"], x)
        risk = volatility * math.sqrt(h)
        out[h] = (np.asarray(prediction, float), np.clip(np.asarray(prob, float), 0.0, 1.0), risk)
    return out
