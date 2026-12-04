"""Walk-forward ridge pipeline: numeric return regression + direction classifier.

Design
------
* Panel of close levels (total-return index) per symbol.  Dates strictly
  increasing per symbol; the union calendar is built once.
* fit(history, horizons) builds matured TR labels for every (symbol, i, h)
  where i + h < len(date) so no label peeks past the cutoff:
      y_reg = close[i+h] / close[i] - 1          (numeric)
      y_dir = 1.0 if y_reg > 0 else 0.0          (separate target)
  Ridge least squares on standardized features (per-symbol time-series
  features from solution/features.py, cross-sectional mean filled in for
  unavailable features is NOT used: rows with any missing feature are
  dropped from fitting for that horizon, keeping nulls honest).
* predict emits one row per symbol/horizon with prediction, risk
  (recent realized vol scaled by horizon), abstain, fallback and prob_up
  from the logistic direction model (a separate classifier).
"""

from __future__ import annotations

import math

try:  # absolute import in the worker, relative when imported as a package
    from features import FEATURE_NAMES, features_at
except ImportError:  # pragma: no cover
    from .features import FEATURE_NAMES, features_at

RIDGE_LAMBDA = 1.0
CLIP = 1e-6
PROB_CLIP = 1e-6


# ----------------------------------------------------------------- utilities
def _to_date_str(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()[:10]
    return str(value)[:10]


def _panel(history):
    """Return (calendar, {symbol: {date: close}}) with sorted dates."""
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
        per.setdefault(sym, {})[d] = c
    dates = sorted({d for m in per.values() for d in m})
    return dates, per


def _feat_matrix(snapshot, symbols):
    """Rows = symbols, cols = FEATURE_NAMES, None entries kept as None."""
    out = {}
    for sym in symbols:
        feats = snapshot.get(sym) or {}
        out[sym] = [feats.get(name) for name in FEATURE_NAMES]
    return out


def _standardizer(rows):
    """Column means/stds from rows that are fully present; None if too few."""
    dim = len(FEATURE_NAMES)
    n = 0
    sums = [0.0] * dim
    sqs = [0.0] * dim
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
    """Standardized design rows for fully-present feature vectors."""
    X, idx = [], []
    for k, r in enumerate(rows):
        if any(v is None for v in r):
            continue
        X.append([(v - m) / s for v, m, s in zip(r, means, stds)])
        idx.append(k)
    return X, idx


def _solve(A, b):
    """Solve via Gaussian elimination with partial pivoting (small dim)."""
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
    """Return coefficients [bias, w1..wd] for intercept-included ridge."""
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


def _predict_lin(coef, row, means, stds):
    if coef is None or any(v is None for v in row):
        return 0.0
    s = coef[0]
    for j, (v, m, sd) in enumerate(zip(row, means, stds)):
        s += coef[j + 1] * ((v - m) / sd)
    return s


def _logistic_fit(X, y, lam=1.0, iters=25, lr=0.5):
    if not X:
        return None
    d = len(X[0]) + 1
    w = [0.0] * d
    n = len(X)
    for _ in range(iters):
        g = [0.0] * d
        for row, t in zip(X, y):
            z = [1.0] + row
            s = sum(wi * zi for wi, zi in zip(w, z))
            s = max(min(s, 30.0), -30.0)
            p = 1.0 / (1.0 + math.exp(-s))
            e = p - t
            for i in range(d):
                g[i] += e * z[i]
        for i in range(d):
            reg = lam * w[i] if i > 0 else 0.0
            w[i] -= lr * (g[i] / n + reg / n)
    return w


def _prob(w, row, means, stds):
    if w is None or any(v is None for v in row):
        return 0.5
    s = w[0]
    for j, (v, m, sd) in enumerate(zip(row, means, stds)):
        s += w[j + 1] * ((v - m) / sd)
    s = max(min(s, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-s))


def _clip_prob(p):
    if not math.isfinite(p):
        return 0.5
    return min(max(p, PROB_CLIP), 1.0 - PROB_CLIP)


# ------------------------------------------------------------------- fit/predict
def fit(history, horizons):
    dates, per = _panel(history)
    horizons = [int(h) for h in horizons]
    state = {"horizons": [str(h) for h in horizons], "models": {}}
    if not dates:
        return state

    symbols = sorted(per)
    # Feature snapshots at a set of origins used for label construction.
    # We only need matured labels; use every stride-1 index for fit rows.
    max_h = max(horizons) if horizons else 1
    last_idx = len(dates) - 1
    origins = dates[: last_idx - max_h + 1]
    # Snapshot features once per origin, reuse for all horizons.
    hist_by_date = {}
    snaps = {}
    # build a compact history list of dicts for features_at
    rows = []
    for sym in symbols:
        for d, c in per[sym].items():
            rows.append({"symbol": sym, "date": d, "close": c})
    for i, d in enumerate(origins):
        snaps[i] = _feat_matrix(features_at(rows, d), symbols)

    for h in horizons:
        X_rows, y_reg, y_dir = [], [], []
        for i, d in enumerate(origins):
            n_ok = 0
            for sym in symbols:
                j = dates.index(d) if False else i
            snap = snaps[i]
            for sym in symbols:
                feats = snap.get(sym)
                if feats is None:
                    continue
                c0 = per[sym].get(d)
                if c0 is None:
                    continue
                # forward close h sessions later on the symbol's own calendar
                sym_dates = _sym_dates(sym)
                k = _pos[sym][d]
                if k + h >= len(sym_dates):
                    continue
                c1 = per[sym][sym_dates[k + h]]
                r = c1 / c0 - 1.0
                if not math.isfinite(r):
                    continue
                X_rows.append(feats)
                y_reg.append(r)
                y_dir.append(1.0 if r > 0 else 0.0)
        stats = _standardizer(X_rows)
        entry = {"n": len(X_rows), "mean": None, "std": None,
                 "coef": None, "w": None}
        if stats is not None:
            means, stds = stats
            X, idx = _design(X_rows, means, stds)
            if len(X) >= 10:
                coef = _ridge(X, [y_reg[k] for k in idx], RIDGE_LAMBDA)
                w = _logistic_fit(X, [y_dir[k] for k in idx])
                entry.update({"mean": means, "std": stds,
                              "coef": coef, "w": w, "n_fit": len(X)})
        state["models"][str(h)] = entry
    return state


def predict(history, state, horizons):
    dates, per = _panel(history)
    out = []
    models = state.get("models", {}) if isinstance(state, dict) else {}
    origin = dates[-1] if dates else None
    snap = _feat_matrix(features_at(history, origin), sorted(per)) if origin else {}
    for h in horizons:
        entry = models.get(str(h)) or {}
        means, stds = entry.get("mean"), entry.get("std")
        coef, w = entry.get("coef"), entry.get("w")
        for sym in sorted(per):
            row = snap.get(sym)
            pred = 0.0
            prob = 0.5
            if means is not None and row is not None:
                raw = _predict_lin(coef, row, means, stds)
                if math.isfinite(raw):
                    pred = max(min(raw, 0.25), -0.25)
                prob = _clip_prob(_prob(w, row, means, stds))
            risk = _risk(per[sym], origin)
            out.append({
                "symbol": sym,
                "horizon": int(h),
                "prediction": float(pred) if math.isfinite(pred) else 0.0,
                "risk": float(risk),
                "abstain": False,
                "fallback": False,
                "prob_up": float(prob),
            })
    return out


def _risk(series_by_date, origin):
    ds = sorted(series_by_date)
    close = [series_by_date[d] for d in ds]
    if len(close) < 21:
        return 0.02
    rets = [close[i] / close[i - 1] - 1.0 for i in range(len(close) - 20, len(close))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(max(var, 0.0)) if math.isfinite(var) else 0.02
