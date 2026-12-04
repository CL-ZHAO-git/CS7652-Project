"""Walk-forward modeling pipeline.

fit(history, horizons) -> JSON state
predict(history, state, horizons) -> list of prediction rows

Model per horizon (keys are str(h)):
* ridge regression on standardized causal features -> numeric return forecast
* logistic-style (ridge on sign) classifier -> probability the return is > 0
* risk = scale * (predicted vol) with a floor, nonnegative and finite

Labels are always built as close[t+h]/close[t]-1; direction labels are separate
(1 iff that return > 0, else 0). Only matured labels (t+h <= last history date)
are used for training.
"""

from __future__ import annotations

import math

try:
    from features import features_at, FEATURE_NAMES
except ImportError:  # pragma: no cover
    from .features import features_at, FEATURE_NAMES

FEATS = ("ret_1", "ret_5", "mom_20", "vol_20", "xs_rank_mom_20")
RIDGE_RET = 3.0
RIDGE_DIR = 1.0
EPOCHS = 200
LR = 0.25
MIN_ROWS = 200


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


def _feature_matrix(history, dates):
    """Dense feature matrix over `dates` (sorted ISO strings), row = date-major."""
    rows = []
    for origin in dates:
        feats = features_at(history, origin)
        if not feats:
            rows.append({})
            continue
        ranked = feats
        for sym, f in ranked.items():
            rows.append(f)
    return rows


def _standardize(feats):
    n = len(feats)
    dim = len(FEATS)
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
        v = f.get(name)
        out.append(0.0 if v is None else (v - mu[i]) / sd[i])
    return out


def _fit_ridge(X, y, lam):
    """Solve (X'X + lam I) w = X'y with intercept handled by centering y."""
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
    w = _solve(A, b)
    return w, ybar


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
            z = b
            for i in range(dim):
                if xi[i]:
                    z += w[i] * xi[i]
            z = max(min(z, 30.0), -30.0)
            p = 1.0 / (1.0 + math.exp(-z))
            e = p - yi
            gb += e
            for i in range(dim):
                if xi[i]:
                    gw[i] += e * xi[i]
        for i in range(dim):
            w[i] -= LR * (gw[i] / n + lam * w[i] / n)
        b -= LR * gb / n
    return w, b


def fit(history, horizons):
    horizons = [int(h) for h in horizons]
    hmax = max(horizons) if horizons else 1
    data = _group(history)
    if not data:
        return {"horizons": [str(h) for h in horizons], "models": {}, "dates": []}

    all_dates = sorted({d for sym in data for d, _ in sym and data[sym]})
    # training origins: dates where a hmax-label can mature
    if not all_dates:
        return {"horizons": [str(h) for h in horizons], "models": {}, "dates": []}
    last_date = all_dates[-1]
    train_dates = all_dates[:-hmax] if hmax < len(all_dates) else []
    if len(train_dates) > 900:
        train_dates = train_dates[::2]

    # label table per symbol: date -> index
    idx = {sym: {d: i for i, (d, _) in enumerate(pairs)} for sym, pairs in data.items()}
    feats_by_date = {d: features_at(history, d) for d in train_dates}

    models = {}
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
                if p0 <= 0.0:
                    continue
                r = p1 / p0 - 1.0
                lab = 1.0 if r > 0.0 else 0.0
                X.append(f)
                y.append(r)
                yd.append(lab)
        if len(X) < MIN_ROWS:
            models[str(h)] = {"ok": False, "mu": [0.0] * len(FEATS),
                              "sd": [1.0] * len(FEATS), "w": [0.0] * len(FEATS),
                              "b": 0.0, "wd": [0.0] * len(FEATS), "bd": 0.0,
                              "vol": 0.02, "n": len(X)}
            continue
        mu, sd = _standardize(X)
        Xm = [_vec(f, mu, sd) for f in X]
        w, b = _fit_ridge(Xm, y, RIDGE_RET)
        wd, bd = _fit_logistic(Xm, yd, RIDGE_DIR)
        # residual dispersion for risk scaling
        resid = []
        for xi, yi in zip(Xm, y):
            pred = b + sum(wi * vi for wi, vi in zip(w, xi))
            resid.append((yi - pred) ** 2)
        vols = [f["vol_20"] for f in X if f.get("vol_20") is not None]
        base_vol = sorted(vols)[len(vols) // 2] if vols else 0.02
        mse = math.sqrt(sum(resid) / len(resid))
        models[str(h)] = {
            "ok": True, "mu": mu, "sd": sd, "w": w, "b": b,
            "wd": wd, "bd": bd, "vol": base_vol, "mse": mse, "n": len(X),
        }
    return {"horizons": [str(h) for h in horizons], "models": models,
            "last_date": last_date}


def predict(history, state, horizons):
    horizons = [int(h) for h in horizons]
    data = _group(history)
    if not data:
        return []
    last_date = max(d for sym in data for d, _ in data[sym])
    feats = features_at(history, last_date)
    models = state.get("models") or {}
    mu_dummy = [0.0] * len(FEATS)
    sd_dummy = [1.0] * len(FEATS)
    rows = []
    for sym in sorted(data):
        f = feats.get(sym) or {n: None for n in FEATS}
        vol_feat = f.get("vol_20")
        for h in horizons:
            m = models.get(str(h)) or {}
            ok = bool(m.get("ok"))
            mu = m.get("mu") or mu_dummy
            sd = m.get("sd") or sd_dummy
            w = m.get("w") or [0.0] * len(FEATS)
            b = float(m.get("b") or 0.0)
            wd = m.get("wd") or [0.0] * len(FEATS)
            bd = float(m.get("bd") or 0.0)
            xm = _vec(f, mu, sd) if ok else [0.0] * len(FEATS)
            pred = b + sum(wi * vi for wi, vi in zip(w, xm))
            if not math.isfinite(pred):
                pred = 0.0
            # keep forecasts bounded to plausible range
            pred = max(min(pred, 0.25), -0.25)
            z = bd + sum(wi * vi for wi, vi in zip(wd, xm))
            z = max(min(z, 30.0), -30.0)
            p = 1.0 / (1.0 + math.exp(-z))
            if not math.isfinite(p):
                p = 0.5
            p = min(max(p, 1e-6), 1.0 - 1e-6)
            if not ok:
                p = 0.5
            hv = vol_feat if (vol_feat is not None and math.isfinite(vol_feat)) else 0.02
            risk = math.sqrt(h) * max(hv, 0.002)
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
