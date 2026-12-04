"""Walk-forward return / direction pipeline.

Model: per-horizon pooled ridge regression on a small causal feature set
plus a logistic-style direction probability obtained by calibrating the
ridge score with a sigmoid fitted on matured historical labels.

State is JSON-serializable with string keys throughout.
"""
import math

import numpy as np

try:  # local helper, absolute import in worker
    from features import features_at, feature_names
except ImportError:  # pragma: no cover
    from .features import features_at, feature_names

FEATURES = feature_names()
RIDGE_LAMBDA = 20.0
MIN_ROWS = 400
TRAIN_LOOKBACK_DAYS = 1000  # cap training history length (sessions)
CLIP_RET = 0.25


def _sigmoid(z):
    if z > 40.0:
        return 1.0 - 1e-15
    if z < -40.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def _design(rows):
    return np.asarray(rows, dtype=float)


def _calibrate(scores, labels):
    """Fit sigmoid p = sigmoid(a*score + b) by simple grid + Newton polish."""
    x = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    a, b = 1.0, 0.0
    # improve conditioning: scale scores
    sd = float(np.std(x))
    if not np.isfinite(sd) or sd <= 1e-12:
        return 0.0, 0.0, 0.0
    xs = (x - float(np.mean(x))) / sd
    mu, sigma = float(np.mean(x)), sd
    a, b = 0.0, 0.0
    for _ in range(25):
        z = a * xs + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
        w = np.maximum(p * (1.0 - p), 1e-8)
        r = y - p
        g0 = float(np.sum(r * xs)) - 1e-3 * a
        g1 = float(np.sum(r)) - 1e-3 * b
        h00 = float(np.sum(w * xs * xs)) + 1e-3
        h01 = float(np.sum(w * xs))
        h11 = float(np.sum(w)) + 1e-3
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        a += da
        b += db
        if abs(da) < 1e-8 and abs(db) < 1e-8:
            break
    return a, b, (mu, sigma)


def _fit_horizon(samples, labels, h):
    """samples: list of feature vectors (may contain None -> replaced by 0)."""
    n = len(samples)
    if n < MIN_ROWS:
        return None
    X = np.asarray(samples, dtype=float)
    y = np.asarray(labels, dtype=float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((n, 1))])
    k = Z.shape[1]
    A = Z.T @ Z + RIDGE_LAMBDA * np.eye(k)
    A[-1, -1] -= RIDGE_LAMBDA  # do not penalize intercept
    beta = np.linalg.solve(A, Z.T @ y)
    scores = Z[:, :-1] @ beta[:-1]
    a, b, (cs_mu, cs_sd) = _calibrate(scores, (y > 0).astype(float))
    return {
        "beta": beta.tolist(),
        "mu": mu.tolist(),
        "sd": sd.tolist(),
        "cal": [a, b, cs_mu, cs_sd],
        "n": int(n),
    }


def _compact(history):
    """history rows -> {sym: [(date, close)]} sorted by date."""
    by_sym = {}
    for r in history:
        s = r["symbol"]
        e = by_sym.get(s)
        if e is None:
            e = by_sym[s] = []
        e.append((r["date"], float(r["close"])))
    for s in by_sym:
        by_sym[s].sort(key=lambda t: t[0])
    return by_sym


def fit(history, horizons):
    by_sym = _compact(history)
    if by_sym:
        last_dates = sorted({d for v in by_sym.values() for d, _ in v[-TRAIN_LOOKBACK_DAYS:]})
        start_date = last_dates[0] if last_dates else None
    else:
        start_date = None

    models = {}
    calib = {}
    rows_by_h = {}
    for h in horizons:
        rows_by_h[str(int(h))] = ([], [])

    if start_date is not None:
        for sym, series in by_sym.items():
            dates = [d for d, _ in series]
            closes = [c for _, c in series]
            n = len(series)
            for i in range(n):
                d = dates[i]
                if d < start_date:
                    continue
                for h in horizons:
                    hk = str(int(h))
                    j = i + h
                    if j >= n:
                        continue
                    ret = closes[j] / closes[i] - 1.0
                    if not math.isfinite(ret) or abs(ret) > CLIP_RET:
                        continue
                    sub = list(zip(dates[: i + 1], closes[: i + 1]))
                    feats = features_at(_as_rows(sym, sub), d).get(sym)
                    if feats is None:
                        continue
                    vec = [feats.get(f) for f in FEATURES]
                    if vec[0] is None:
                        continue
                    vec = [0.0 if v is None else float(v) for v in vec]
                    rows_by_h[hk][0].append(vec)
                    rows_by_h[hk][1].append(ret)

    for h in horizons:
        hk = str(int(h))
        samples, labels = rows_by_h[hk]
        m = _fit_horizon(samples, labels, h)
        if m is not None:
            models[hk] = m
            calib[hk] = m["cal"]

    return {
        "models": models,
        "calib": calib,
        "features": FEATURES,
        "horizons": [str(int(h)) for h in horizons],
    }


def _as_rows(sym, sub):
    return [{"symbol": sym, "date": d, "close": c} for d, c in sub]


def _predict_vec(model, vec):
    x = np.asarray([0.0 if v is None else float(v) for v in vec], dtype=float)
    mu = np.asarray(model["mu"])
    sd = np.asarray(model["sd"])
    beta = np.asarray(model["beta"])
    z = (x - mu) / sd
    pred = float(z @ beta[:-1] + beta[-1])
    a, b, cs_mu, cs_sd = model["cal"]
    score = float(x @ beta[:-1]) if False else float(z @ beta[:-1])
    p = _sigmoid(a * ((score - cs_mu) / cs_sd) + b) if a != 0.0 else 0.5
    return pred, p


def _risk(model, vec):
    x = np.asarray([0.0 if v is None else float(v) for v in vec], dtype=float)
    mu = np.asarray(model["mu"])
    sd = np.asarray(model["sd"])
    z = (x - mu) / sd
    return float(np.sqrt(np.mean(z * z)))


def predict(history, state, horizons):
    by_sym = _compact(history)
    out = []
    if not by_sym:
        return out
    last_date = max(d for v in by_sym.values() for d, _ in v)
    # features computed once per symbol using full causal prefix
    feats_by_sym = {}
    for sym, series in by_sym.items():
        sub = _as_rows(sym, series)
        f = features_at(sub, last_date).get(sym)
        feats_by_sym[sym] = f
    models = state.get("models") or {}
    for sym in sorted(by_sym):
        f = feats_by_sym.get(sym) or {}
        vec = [f.get(nm) for nm in FEATURES]
        for h in horizons:
            hk = str(int(h))
            model = models.get(hk)
            if model is None or vec[0] is None:
                out.append({
                    "symbol": sym, "horizon": int(h), "prediction": 0.0,
                    "risk": 0.0, "abstain": False, "fallback": True,
                    "prob_up": 0.5,
                })
                continue
            pred, p = _predict_vec(model, vec)
            if not math.isfinite(pred):
                pred = 0.0
                p = 0.5
            pred = max(-CLIP_RET, min(CLIP_RET, pred))
            p = min(max(p, 1e-6), 1.0 - 1e-6)
            out.append({
                "symbol": sym, "horizon": int(h), "prediction": float(pred),
                "risk": _risk(model, vec), "abstain": False,
                "fallback": False, "prob_up": float(p),
            })
    return out
