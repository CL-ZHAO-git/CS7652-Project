"""Walk-forward ridge pipeline: numeric return regression + direction classifier.

Design
------
* Panel of close levels (total-return index) per symbol, sorted per symbol.
* fit(history, horizons) builds matured labels only (no peek past cutoff):
      y_reg = close[i+h] / close[i] - 1     (numeric return)
      y_dir = 1.0 if y_reg > 0 else 0.0     (separate direction target)
  Ridge least squares for the return, logistic regression for direction,
  both on standardized features from solution/features.py.  Rows with any
  unavailable (None) feature are dropped instead of imputed.
* Feature snapshots are computed once for an evenly spaced subset of
  past origins (capped) and shared across horizons to keep fit fast.
* predict emits one row per symbol/horizon: prediction, risk, abstain,
  fallback, prob_up (from the separate direction classifier).
"""

from __future__ import annotations

import math

try:  # absolute import in the worker, relative when imported as a package
    from features import FEATURE_NAMES, features_at
except ImportError:  # pragma: no cover
    from .features import FEATURE_NAMES, features_at

RIDGE_LAMBDA = 1.0
PRED_CLIP = 0.25
PROB_CLIP = 1e-6
MAX_ORIGINS = 400          # cap fit origins (subsample for longer histories)
MIN_FIT_ROWS = 40
RISK_FLOOR = 1e-4


def _to_date_str(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()[:10]
    return str(value)[:10]


def _panel(history):
    """Return {symbol: [(date, close), ...]} sorted by date."""
    per = {}
    for row in history:
        try:
            sym = row["symbol"]
            d = _to_date_str(row["date"])
            c = float(row["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(c) or c <= 0.0:
            continue
        per.setdefault(sym, []).append((d, c))
    for sym in per:
        per[sym].sort(key=lambda kv: kv[0])
    return per


def _row_vector(snapshot, sym):
    feats = snapshot.get(sym) or {}
    return [feats.get(name) for name in FEATURE_NAMES]


def _standardizer(rows):
    dim = len(FEATURE_NAMES)
    n, sums, sqs = 0, [0.0] * dim, [0.0] * dim
    for r in rows:
        if any(v is None for v in r):
            continue
        n += 1
        for j, v in enumerate(r):
            sums[j] += v
            sqs[j] += v * v
    if n < 3:
        return None
    means = [s / n for s in sums]
    stds = []
    for j in range(dim):
        var = sqs[j] / n - means[j] * means[j]
        stds.append(math.sqrt(var) if var > 1e-18 else 1.0)
    return means, stds


def _design(rows, means, stds):
    X, idx = [], []
    for k, r in enumerate(rows):
        if any(v is None for v in r):
            continue
        X.append([(v - m) / s for v, m, s in zip(r, means, stds)])
        idx.append(k)
    return X, idx


def _solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for r in range(col + 1, n):
            f = M[r][col] / pv
            if f == 0.0:
                continue
            for c in range(col, n + 1):
                M[r][c] -= f * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def _ridge(X, y, lam):
    """Coefficients [bias, w1..wd] for intercept + ridge penalty on weights."""
    if not X:
        return None
    d = len(X[0]) + 1
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for row, t in zip(X, y):
        z = [1.0] + row
        for i in range(d):
            zi = z[i]
            if zi == 0.0:
                continue
            b[i] += zi * t
            Ai = A[i]
            for j in range(i, d):
                Ai[j] += zi * z[j]
    for i in range(d):
        for j in range(i):
            A[i][j] = A[j][i]
    for i in range(1, d):
        A[i][i] += lam
    return _solve(A, b)


def _linear(coef, row, means, stds):
    if coef is None or row is None or any(v is None for v in row):
        return None
    s = coef[0]
    for j, (v, m, sd) in enumerate(zip(row, means, stds)):
        s += coef[j + 1] * ((v - m) / sd)
    return s


def _logistic_fit(X, y, lam=1.0, iters=30, lr=0.5):
    if not X:
        return None
    d = len(X[0]) + 1
    w = [0.0] * d
    n = float(len(X))
    for _ in range(iters):
        g = [0.0] * d
        for row, t in zip(X, y):
            s = sum(wi * zi for wi, zi in zip(w, [1.0] + row))
            s = max(min(s, 30.0), -30.0)
            p = 1.0 / (1.0 + math.exp(-s))
            e = p - t
            g[0] += e
            for i, zi in enumerate(row):
                g[i + 1] += e * zi
        for i in range(d):
            reg = lam * w[i] if i > 0 else 0.0
            w[i] -= lr * (g[i] / n + reg / n)
    return w


def _prob(w, row, means, stds):
    s = _linear(w, row, means, stds)
    if s is None:
        return 0.5
    s = max(min(s, 30.0), -30.0)
    p = 1.0 / (1.0 + math.exp(-s))
    if not math.isfinite(p):
        return 0.5
    return min(max(p, PROB_CLIP), 1.0 - PROB_CLIP)


def _realized_vol(closes, lookback=20):
    if len(closes) < lookback + 1:
        return None
    rets = [closes[i] / closes[i - 1] - 1.0 for i in range(len(closes) - lookback, len(closes))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    if not math.isfinite(var):
        return None
    return math.sqrt(max(var, 0.0))


# ------------------------------------------------------------------- fit
def fit(history, horizons):
    horizons = [int(h) for h in horizons]
    per = _panel(history)
    state = {"horizons": [str(h) for h in horizons], "models": {}}
    if not per or not horizons:
        return state

    symbols = sorted(per)
    max_h = max(horizons)
    # Candidate origins: any session, capped by even subsampling.
    all_dates = sorted({d for items in per.values() for d, _ in items})
    n_orig = len(all_dates) - max_h  # need h forward sessions available
    if n_orig <= 0:
        return state
    pool = all_dates[:n_orig]
    step = max(1, int(math.ceil(len(pool) / float(MAX_ORIGINS))))
    eval_origins = pool[max(0, step - 1):] if False else pool[step - 1::step] or pool[-1:]
    rows_compact = [{"symbol": s, "date": d, "close": c}
                    for s in symbols for d, c in per[s]]

    # Index position of each date within each symbol's own series.
    pos = {s: {d: i for i, (d, _) in enumerate(per[s])} for s in symbols}
    closes = {s: [c for _, c in per[s]] for s in symbols}

    # Snapshot features once per fit origin; reuse across horizons.
    snaps = []
    for d in eval_origins:
        snap = features_at(rows_compact, d)
        snaps.append((d, {s: _row_vector(snap, s) for s in symbols}))

    for h in horizons:
        X_rows, y_reg, y_dir = [], [], []
        for d, vecs in snaps:
            for s in symbols:
                i = pos[s].get(d)
                if i is None or i + h >= len(closes[s]):
                    continue
                c0, c1 = closes[s][i], closes[s][i + h]
                r = c1 / c0 - 1.0
                if not math.isfinite(r):
                    continue
                X_rows.append(vecs[s])
                y_reg.append(r)
                y_dir.append(1.0 if r > 0 else 0.0)
        entry = {"n_rows": len(X_rows), "mean": None, "std": None,
                 "coef": None, "w": None, "mean_reg": 0.0}
        stats = _standardizer(X_rows)
        if stats is not None:
            means, stds = stats
            X, idx = _design(X_rows, means, stds)
            if len(X) >= MIN_FIT_ROWS:
                yr = [y_reg[k] for k in idx]
                entry["mean_reg"] = sum(yr) / len(yr)
                entry["mean"] = means
                entry["std"] = stds
                entry["coef"] = _ridge(X, yr, RIDGE_LAMBDA)
                entry["w"] = _logistic_fit(X, [y_dir[k] for k in idx])
        state["models"][str(h)] = entry
    return state


# --------------------------------------------------------------- predict
def predict(history, state, horizons):
    per = _panel(history)
    symbols = sorted(per)
    out = []
    models = {}
    if isinstance(state, dict) and isinstance(state.get("models"), dict):
        models = state["models"]
    if not symbols:
        return out
    origin = max(d for items in per.values() for d, _ in items)
    snap = features_at([{"symbol": s, "date": d, "close": c}
                        for s in symbols for d, c in per[s]], origin)
    for h in horizons:
        h = int(h)
        entry = models.get(str(h)) or {}
        means, stds = entry.get("mean"), entry.get("std")
        coef, w = entry.get("coef"), entry.get("w")
        fallback = means is None or coef is None
        mean_reg = entry.get("mean_reg") or 0.0
        for s in symbols:
            row = _row_vector(snap, s)
            pred, prob = 0.0, 0.5
            if not fallback:
                lin = _linear(coef, row, means, stds)
                if lin is None or not math.isfinite(lin):
                    pred = float(mean_reg)  # unavailable features: train mean
                else:
                    pred = max(min(lin, PRED_CLIP), -PRED_CLIP)
                prob = _prob(w, row, means, stds)
            vol = _realized_vol([c for _, c in per[s]])
            daily = vol if vol is not None else 0.02
            risk = max(daily * math.sqrt(h), RISK_FLOOR)
            out.append({
                "symbol": s,
                "horizon": h,
                "prediction": float(pred) if math.isfinite(pred) else 0.0,
                "risk": float(risk) if math.isfinite(risk) else RISK_FLOOR,
                "abstain": False,
                "fallback": bool(fallback),
                "prob_up": float(prob),
            })
    return out
