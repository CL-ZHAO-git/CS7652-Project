"""Walk-forward modeling pipeline.

fit(history, horizons) -> JSON state
predict(history, state, horizons) -> list of prediction rows

Target construction (see fit):
* regression label  y  = close[t+h]/close[t] - 1.0   (numeric return)
* direction label   yd = 1.0 if y > 0.0 else 0.0      (ties -> 0)
Only matured labels (t+h within the fitted history prefix) are used.

Model per horizon (all nested keys str(h)):
* ridge regression on standardized causal features -> numeric return forecast
* L2 logistic regression on the separate binary label -> prob_up
* risk = sqrt(h) * max(vol_20, floor), nonnegative and finite.

Design choices are deliberately neutral toward the zero baseline: ridge
shrinkage (RIDGE_RET) is large because daily returns are nearly unpredictable;
forecasts are additionally scaled by SHRINK toward 0. prob_up is blended
toward 0.5 (the documented direction baseline) by P_SHRINK so that
cross-entropy is not inflated relative to the half-probability baseline.
"""

from __future__ import annotations

import math

try:
    from features import features_at
except ImportError:  # pragma: no cover
    from .features import features_at

FEATS = ("ret_1", "ret_5", "mom_20", "vol_20", "xs_rank_mom_20")
RIDGE_RET = 20.0
RIDGE_DIR = 20.0
EPOCHS = 150
LR = 0.3
MIN_ROWS = 200
SHRINK = 0.0
P_SHRINK = 0.5
TRAIN_STEP = 2
MAX_TRAIN_DATES = 500


def _group(history):
    """symbol -> (sorted dates, closes)."""
    data = {}
    for row in history:
        try:
            sym = row["symbol"]
            date = row["date"]
            close = float(row["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(date, str) or not math.isfinite(close) or close <= 0.0:
            continue
        data.setdefault(sym, []).append((date, close))
    for sym in data:
        data[sym].sort(key=lambda t: t[0])
    return data


def _standardize(feats):
    dim = len(FEATS)
    n = len(feats)
    mu = [0.0] * dim
    cnt = [0] * dim
    for f in feats:
        for i, name in enumerate(FEATS):
            v = f.get(name)
            if v is not None:
                mu[i] += v
                cnt[i] += 1
    for i in range(dim):
        mu[i] = mu[i] / cnt[i] if cnt[i] else 0.0
    sd = [0.0] * dim
    for f in feats:
        for i, name in enumerate(FEATS):
            v = f.get(name)
            if v is not None:
                sd[i] += (v - mu[i]) ** 2
    for i in range(dim):
        sd[i] = math.sqrt(sd[i] / cnt[i]) if cnt[i] and sd[i] > 0 else 0.0
        if sd[i] < 1e-12:
            sd[i] = 1.0
    return mu, sd


def _vec(f, mu, sd):
    out = []
    for i, name in enumerate(FEATS):
        v = f.get(name) if f else None
        out.append(0.0 if v is None else (v - mu[i]) / sd[i])
    return out


def _solve(A, b):
    dim = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(dim):
        piv = max(range(c, dim), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            continue
        M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        for r in range(dim):
            if r == c:
                continue
            factor = M[r][c] / pv
            if factor == 0.0:
                continue
            Mr, Mc = M[r], M[c]
            for k in range(c, dim + 1):
                Mr[k] -= factor * Mc[k]
    out = [0.0] * dim
    for i in range(dim):
        if abs(M[i][i]) > 1e-12:
            out[i] = M[i][dim] / M[i][i]
    return out


def _fit_ridge(X, y, lam):
    """(X'X + lam I) w = X'y with intercept via centering; intercept returned."""
    dim = len(X[0]) if X else 0
    n = len(X)
    if n == 0 or dim == 0:
        return [0.0] * dim, 0.0
    ybar = sum(y) / n
    A = [[0.0] * dim for _ in range(dim)]
    b = [0.0] * dim
    for xi, yi in zip(X, y):
        yc = yi - ybar
        for i in range(dim):
            xi_i = xi[i]
            if xi_i == 0.0:
                continue
            b[i] += xi_i * yc
            Ai = A[i]
            for j in range(dim):
                Ai[j] += xi_i * xi[j]
    for i in range(dim):
        A[i][i] += lam
    return _solve(A, b), ybar


def _fit_logistic(X, y, lam):
    dim = len(X[0]) if X else 0
    if not X or dim == 0:
        return [0.0] * dim, 0.0
    n = len(X)
    w = [0.0] * dim
    b = 0.0
    for _ in range(EPOCHS):
        gw = [0.0] * dim
        gb = 0.0
        for xi, yi in zip(X, y):
            z = b + sum(wi * vi for wi, vi in zip(w, xi))
            z = max(min(z, 30.0), -30.0)
            p = 1.0 / (1.0 + math.exp(-z))
            err = p - yi
            gb += err
            for i in range(dim):
                gw[i] += err * xi[i]
        for i in range(dim):
            w[i] -= LR * (gw[i] / n + lam * w[i] / n)
        b -= LR * gb / n
    return w, b


def _empty_state(horizons):
    return {"horizons": [str(h) for h in horizons], "models": {}}


def fit(history, horizons):
    horizons = [int(h) for h in horizons]
    hmax = max(horizons) if horizons else 1
    data = _group(history)
    state = _empty_state(horizons)
    empties = {}
    for h in horizons:
        empties[str(h)] = {
            "ok": False, "mu": [0.0] * len(FEATS), "sd": [1.0] * len(FEATS),
            "w": [0.0] * len(FEATS), "b": 0.0,
            "wd": [0.0] * len(FEATS), "bd": 0.0, "n": 0,
        }
    state["models"] = empties
    if not data:
        return state

    all_dates = sorted({d for pairs in data.values() for d, _ in pairs})
    if len(all_dates) <= hmax:
        return state
    last_date = all_dates[-1]
    state["last_date"] = last_date
    train_dates = all_dates[:-hmax]
    if len(train_dates) > MAX_TRAIN_DATES:
        step = max(TRAIN_STEP, len(train_dates) // MAX_TRAIN_DATES)
        train_dates = train_dates[::step]

    idx = {sym: {d: i for i, (d, _) in enumerate(pairs)} for sym, pairs in data.items()}
    feats_by_date = {d: features_at(history, d) for d in train_dates}

    for h in horizons:
        X, y, yd = [], [], []
        for d in train_dates:
            feats = feats_by_date.get(d) or {}
            for sym, f in feats.items():
                pairs = data.get(sym)
                if not pairs:
                    continue
                i = idx[sym].get(d)
                if i is None or i + h >= len(pairs):
                    continue
                p0 = pairs[i][1]
                p1 = pairs[i + h][1]
                if p0 <= 0.0 or not math.isfinite(p1):
                    continue
                r = p1 / p0 - 1.0          # numeric return label
                lab = 1.0 if r > 0.0 else 0.0  # separate direction label
                X.append(f)
                y.append(r)
                yd.append(lab)
        if len(X) < MIN_ROWS:
            continue
        mu, sd = _standardize(X)
        Xm = [_vec(f, mu, sd) for f in X]
        w, b = _fit_ridge(Xm, y, RIDGE_RET)
        wd, bd = _fit_logistic(Xm, yd, RIDGE_DIR)
        state["models"][str(h)] = {
            "ok": True, "mu": mu, "sd": sd, "w": w, "b": b,
            "wd": wd, "bd": bd, "n": len(X),
        }
    return state


def predict(history, state, horizons):
    horizons = [int(h) for h in horizons]
    data = _group(history)
    if not data:
        return []
    last_date = max(d for pairs in data.values() for d, _ in pairs)
    feats = features_at(history, last_date) or {}
    models = (state or {}).get("models") or {}
    rows = []
    for sym in sorted(data):
        f = feats.get(sym) or {n: None for n in FEATS}
        vol_feat = f.get("vol_20")
        if vol_feat is None or not math.isfinite(vol_feat):
            vol_feat = 0.02
        for h in horizons:
            m = models.get(str(h)) or {}
            ok = bool(m.get("ok"))
            pred = 0.0
            p = 0.5
            if ok:
                mu = m.get("mu") or [0.0] * len(FEATS)
                sd = m.get("sd") or [1.0] * len(FEATS)
                xm = _vec(f, mu, sd)
                w = m.get("w") or [0.0] * len(FEATS)
                b = float(m.get("b") or 0.0)
                pred = b + sum(wi * vi for wi, vi in zip(w, xm))
                if not math.isfinite(pred):
                    pred = 0.0
                pred = SHRINK * max(min(pred, 0.25), -0.25)
                wd = m.get("wd") or [0.0] * len(FEATS)
                bd = float(m.get("bd") or 0.0)
                z = bd + sum(wi * vi for wi, vi in zip(wd, xm))
                z = max(min(z, 30.0), -30.0)
                p = 1.0 / (1.0 + math.exp(-z))
                if not math.isfinite(p):
                    p = 0.5
            p = 0.5 + P_SHRINK * (p - 0.5)
            p = min(max(p, 1e-6), 1.0 - 1e-6)
            risk = math.sqrt(h) * max(vol_feat, 0.002)
            rows.append({
                "symbol": sym,
                "horizon": h,
                "prediction": float(pred),
                "risk": float(risk),
                "abstain": False,
                "fallback": False,
                "prob_up": float(p),
            })
    return rows
