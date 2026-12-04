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
MIN_ROWS = 200
TRAIN_LOOKBACK_DAYS = 1000  # cap training history length (sessions)
CLIP_RET = 0.25


def _sigmoid(z):
    if z > 40.0:
        return 1.0 - 1e-15
    if z < -40.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def _calibrate(scores, labels):
    """Fit sigmoid p = sigmoid(a*xs + b) where xs is standardized score."""
    x = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    sd = float(np.std(x))
    if not np.isfinite(sd) or sd <= 1e-12:
        return 0.0, 0.0, 0.0, 1.0
    mu = float(np.mean(x))
    xs = (x - mu) / sd
    a, b = 0.0, 0.0
    for _ in range(25):
        z = np.clip(a * xs + b, -40, 40)
        p = 1.0 / (1.0 + np.exp(-z))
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
        if abs(da) < 1e-9 and abs(db) < 1e-9:
            break
    return float(a), float(b), mu, sd


def _fit_horizon(X, y):
    n = X.shape[0]
    if n < MIN_ROWS:
        return None
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z = (X - mu) / sd
    Z1 = np.hstack([Z, np.ones((n, 1))])
    k = Z1.shape[1]
    A = Z1.T @ Z1 + RIDGE_LAMBDA * np.eye(k)
    A[-1, -1] -= RIDGE_LAMBDA  # do not penalize intercept
    try:
        beta = np.linalg.solve(A, Z1.T @ y)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(A, Z1.T @ y, rcond=None)[0]
    beta = np.where(np.isfinite(beta), beta, 0.0)
    train_scores = Z @ beta[:-1]
    a, b, cs_mu, cs_sd = _calibrate(train_scores, (y > 0).astype(float))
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


def _as_rows(sym, sub):
    return [{"symbol": sym, "date": d, "close": c} for d, c in sub]


def _all_dates(by_sym):
    return sorted({d for v in by_sym.values() for d, _ in v})


def fit(history, horizons):
    by_sym = _compact(history)
    dates_all = _all_dates(by_sym)
    hs = [int(h) for h in horizons]
    if dates_all:
        start_idx = max(0, len(dates_all) - TRAIN_LOOKBACK_DAYS)
        start_date = dates_all[start_idx]
    else:
        start_date = None

    rows_by_h = {str(h): ([], []) for h in hs}

    if start_date is not None:
        for sym, series in by_sym.items():
            dates = [d for d, _ in series]
            closes = [c for _, c in series]
            n = len(series)
            for i in range(n):
                d = dates[i]
                if d < start_date:
                    continue
                feats = features_at(_as_rows(sym, series[: i + 1]), d).get(sym)
                if not feats:
                    continue
                vec = [feats.get(f) for f in FEATURES]
                if vec[0] is None:
                    continue
                vec = [0.0 if v is None else float(v) for v in vec]
                if not all(math.isfinite(v) for v in vec):
                    vec = [v if math.isfinite(v) else 0.0 for v in vec]
                for h in hs:
                    j = i + h
                    if j >= n:
                        continue
                    ret = closes[j] / closes[i] - 1.0
                    if not math.isfinite(ret) or abs(ret) > CLIP_RET:
                        continue
                    rows_by_h[str(h)][0].append(vec)
                    rows_by_h[str(h)][1].append(ret)

    models = {}
    for h in hs:
        hk = str(h)
        samples, labels = rows_by_h[hk]
        if not samples:
            continue
        X = np.asarray(samples, dtype=float)
        y = np.asarray(labels, dtype=float)
        if X.shape[0] > 0 and not np.all(np.isfinite(X)):
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        m = _fit_horizon(X, y)
        if m is not None:
            models[hk] = m

    return {
        "models": models,
        "features": FEATURES,
        "horizons": [str(h) for h in hs],
    }


def _predict_vec(model, vec):
    x = np.asarray([0.0 if v is None else float(v) for v in vec], dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    beta = np.asarray(model["beta"], dtype=float)
    z = (x - mu) / sd
    score = float(z @ beta[:-1])
    pred = float(score + beta[-1])
    a, b, cs_mu, cs_sd = model["cal"]
    if a != 0.0 and cs_sd > 1e-12:
        p = _sigmoid(a * ((score - cs_mu) / cs_sd) + b)
    else:
        p = 0.5
    return pred, p


def _risk(model, vec):
    x = np.asarray([0.0 if v is None else float(v) for v in vec], dtype=float)
    x = np.where(np.isfinite(x), x, 0.0)
    mu = np.asarray(model["mu"], dtype=float)
    sd = np.asarray(model["sd"], dtype=float)
    z = (x - mu) / sd
    return float(np.sqrt(np.mean(z * z)))


def predict(history, state, horizons):
    by_sym = _compact(history)
    out = []
    if not by_sym:
        return out
    last_date = max(d for v in by_sym.values() for d, _ in v)
    feats_by_sym = {}
    for sym, series in by_sym.items():
        f = features_at(_as_rows(sym, series), last_date).get(sym)
        feats_by_sym[sym] = f or {}

    models = state.get("models") or {}
    for sym in sorted(by_sym):
        f = feats_by_sym.get(sym) or {}
        vec = [f.get(nm) for nm in FEATURES]
        for h in [int(x) for x in horizons]:
            hk = str(h)
            model = models.get(hk)
            if model is None or vec[0] is None:
                out.append({
                    "symbol": sym, "horizon": h, "prediction": 0.0,
                    "risk": 0.0, "abstain": False, "fallback": True,
                    "prob_up": 0.5,
                })
                continue
            pred, p = _predict_vec(model, vec)
            if not math.isfinite(pred):
                pred = 0.0
            if not math.isfinite(p):
                p = 0.5
            pred = max(-CLIP_RET, min(CLIP_RET, pred))
            p = min(max(p, 1e-6), 1.0 - 1e-6)
            r = _risk(model, vec)
            if not math.isfinite(r) or r < 0:
                r = 0.0
            out.append({
                "symbol": sym, "horizon": h, "prediction": float(pred),
                "risk": float(r), "abstain": False,
                "fallback": False, "prob_up": float(p),
            })
    return out
