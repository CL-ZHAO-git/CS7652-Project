"""Minimal causal walk-forward pipeline (stdlib only).

Regression: per-horizon pooled ridge on causal cross-sectional momentum/vol
features pooled across symbols. Direction: per-horizon logistic model on the
same features. All dictionary keys are strings; state is JSON-safe.
"""

import json
import math

try:
    from features import features_at
except ImportError:  # package-relative
    from .features import features_at

FEATS = ["ret_1", "ret_3", "ret_5", "ret_10", "ret_20", "vol_10", "vol_20",
         "close_over_ma20"]
MAX_ORIGINS = 420          # bounded training history for features
RIDGE_LAMBDA = 10.0
LOGIT_LAMBDA = 10.0
LOGIT_ITERS = 200
LOGIT_LR = 0.5
SEED = 12345


def _panel(history):
    """{symbol: (sorted_dates, closes)} from all rows."""
    raw = {}
    for r in history:
        raw.setdefault(r["symbol"], {})[r["date"]] = float(r["close"])
    out = {}
    for s, dmap in raw.items():
        dates = sorted(dmap)
        out[s] = (dates, [dmap[d] for d in dates])
    return out


def _rows_at(panel, origin):
    """Feature rows at origin for every symbol observed through origin (causal)."""
    closes = {}
    for s, (dates, cs) in panel.items():
        # dates sorted; find last index with date <= origin
        lo, hi = 0, len(dates)
        while lo < hi:
            mid = (lo + hi) // 2
            if dates[mid] <= origin:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            continue
        closes[s] = (dates[:lo], cs[:lo])
    # local recompute to avoid rescanning the full history per origin
    res = {}
    for s, (dates, cs) in closes.items():
        res[s] = _feat_from_series(cs)
    return res


def _feat_from_series(cs):
    from features import _features_for_closes
    return _features_for_closes(cs)


def _vec(fmap, sym):
    row = fmap.get(sym) or {}
    v = []
    for name in FEATS:
        x = row.get(name)
        v.append(float(x) if x is not None and math.isfinite(x) else None)
    return v


def _dot(w, x):
    return sum(a * b for a, b in zip(w, x))


def _fit_ridge(X, y, lam):
    """Normal-equation ridge via Gaussian elimination (small p)."""
    p = len(X[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for x, t in zip(X, y):
        for i in range(p):
            b[i] += x[i] * t
            for j in range(p):
                A[i][j] += x[i] * x[j]
    for i in range(p):
        A[i][i] += lam
    return _solve(A, b)


def _solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            M[piv][c] = 1e-12
        if piv != c:
            M[c], M[piv] = M[piv], M[c]
        pv = M[c][c]
        for j in range(c, n + 1):
            M[c][j] /= pv
        for r in range(n):
            if r == c:
                continue
            f = M[r][c]
            if f != 0.0:
                for j in range(c, n + 1):
                    M[r][j] -= f * M[c][j]
    return [M[i][n] for i in range(n)]


def _logistic(X, y, lam):
    """Batch gradient descent logistic regression (deterministic, stdlib)."""
    p = len(X[0])
    w = [0.0] * p
    b = 0.0
    n = max(1, len(X))
    for _ in range(LOGIT_ITERS):
        gw = [0.0] * p
        gb = 0.0
        for x, t in zip(X, y):
            z = b + _dot(w, x)
            z = max(-35.0, min(35.0, z))
            pr = 1.0 / (1.0 + math.exp(-z))
            e = pr - t
            gb += e
            for i in range(p):
                gw[i] += e * x[i]
        lr = LOGIT_LR / math.sqrt(n)
        for i in range(p):
            w[i] -= lr * (gw[i] / n + lam * w[i] / n)
        b -= lr * gb / n
    return w, b


def fit(history, horizons):
    panel = _panel(history)
    all_dates = sorted({d for (dates, _cs) in panel.values() for d in dates})
    if not all_dates:
        return {"horizons": [str(h) for h in horizons], "models": {}}
    last = all_dates[-1]
    origins = all_dates[max(0, len(all_dates) - MAX_ORIGINS):]
    models = {}
    for h in horizons:
        hs = str(int(h))
        X, Y = [], []
        Xc_mu = None
        for oi in origins:
            fmap = _rows_at(panel, oi)
            for s in fmap:
                cf = fmap[s]
                n = len(cf.get("_n", []))  # placeholder never used
                break
            # need forward label: find close at oi and at index+h
            for s, (dates, cs) in panel.items():
                idx = _index_le(dates, oi)
                if idx < 0 or idx + h >= len(dates):
                    continue
                c0, c1 = cs[idx], cs[idx + h]
                if c0 <= 0:
                    continue
                r = c1 / c0 - 1.0
                if not math.isfinite(r):
                    continue
                v = _vec(fmap, s)
                if any(x is None for x in v):
                    continue
                X.append(v)
                Y.append(r)
        if len(X) < 60:
            models[hs] = None
            continue
        mu, sd = _standardize_stats(X)
        Xs = [_apply_std(x, mu, sd) for x in X]
        w = _fit_ridge(Xs, Y, RIDGE_LAMBDA)
        xs = [_apply_std(x, mu, sd) for x in Xs]
        yb = [1.0 if y > 0.0 else 0.0 for y in Y]
        wl, bl = _logistic(xs, yb, LOGIT_LAMBDA)
        models[hs] = {"mu": mu, "sd": sd, "w": w, "wl": wl, "bl": bl,
                      "n": len(X)}
    return {"horizons": [str(int(h)) for h in horizons], "models": models}


def _index_le(dates, origin):
    lo, hi = 0, len(dates)
    while lo < hi:
        mid = (lo + hi) // 2
        if dates[mid] <= origin:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


def _standardize_stats(X):
    p = len(X[0])
    n = len(X)
    mu = [sum(x[i] for x in X) / n for i in range(p)]
    sd = []
    for i in range(p):
        v = sum((x[i] - mu[i]) ** 2 for x in X) / max(1, n - 1)
        s = v ** 0.5
        sd.append(s if s > 1e-12 else 1.0)
    return mu, sd


def _apply_std(x, mu, sd):
    return [(x[i] - mu[i]) / sd[i] for i in range(len(x))]


def predict(history, state, horizons):
    panel = _panel(history) if history else {}
    all_dates = sorted({d for (dates, _cs) in panel.values() for d in dates})
    origin = all_dates[-1] if all_dates else None
    fmap = _rows_at(panel, origin) if origin is not None else {}
    models = state.get("models", {}) if isinstance(state, dict) else {}
    rows = []
    for s in sorted(fmap):
        v = _vec(fmap, s)
        vol = v[6] if v[6] is not None else 0.02
        for h in horizons:
            m = models.get(str(int(h)))
            pred = 0.0
            p = 0.5
            risk = float(vol) * math.sqrt(max(1.0, h))
            if m is not None and all(x is not None for x in v):
                xs = _apply_std(v, m["mu"], m["sd"])
                pred = _dot(m["w"], xs)
                z = m["bl"] + _dot(m["wl"], xs)
                z = max(-35.0, min(35.0, z))
                p = 1.0 / (1.0 + math.exp(-z))
            if not math.isfinite(pred):
                pred = 0.0
            if not math.isfinite(p):
                p = 0.5
            p = min(1.0 - 1e-12, max(1e-12, p))
            if not math.isfinite(risk) or risk < 0:
                risk = 0.0
            abstain = not (m is not None)
            fallback = not abstain and pred == 0.0 and p == 0.5
            rows.append({
                "symbol": s,
                "horizon": int(h),
                "prediction": float(pred),
                "risk": float(risk),
                "abstain": bool(abstain),
                "fallback": bool(fallback),
                "prob_up": float(p),
            })
    return rows
