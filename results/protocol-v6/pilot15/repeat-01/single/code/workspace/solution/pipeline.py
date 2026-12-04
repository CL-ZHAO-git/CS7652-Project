"""Walk-forward ridge-return + logistic-direction pipeline (stdlib only)."""
import json
import math

try:
    from features import features_at
except Exception:  # pragma: no cover
    from .features import features_at

FEATURES = ["ret_1", "ret_3", "ret_5", "ret_10", "ret_20", "ret_60",
            "vol_20", "ma_gap_20", "hi_gap_60"]
MIN_HISTORY = 60          # sessions needed before any label/feature is usable
MAX_LOOKBACK = 400        # cap training history depth (sessions)


def _by_symbol(history):
    d = {}
    for row in history:
        d.setdefault(row["symbol"], []).append((row["date"], float(row["close"])))
    for v in d.values():
        v.sort(key=lambda r: r[0])
    return d


def _vec(f):
    return [f.get(k) for k in FEATURES]


def _solve(a, b):
    """Gaussian elimination with partial pivoting; returns None if singular."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            return None
        m[c], m[p] = m[p], m[c]
        pv = m[c][c]
        for r in range(n):
            if r != c and m[r][c] != 0.0:
                fac = m[r][c] / pv
                for k in range(c, n + 1):
                    m[r][k] -= fac * m[c][k]
    return [m[i][n] / m[i][i] for i in range(n)]


def _ridge_fit(xs, ys, lam=1.0):
    k = len(FEATURES)
    a = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    for x, y in zip(xs, ys):
        for i in range(k):
            if x[i] == 0.0:
                continue
            b[i] += x[i] * y
            for j in range(k):
                a[i][j] += x[i] * x[j]
    for i in range(k):
        a[i][i] += lam
    w = _solve(a, b)
    return w


def _logistic_fit(xs, ys, lam=1.0, iters=200, lr=None):
    k = len(FEATURES)
    w = [0.0] * k
    n = len(xs)
    if n == 0:
        return w
    step = lr if lr else 0.5
    for _ in range(iters):
        g = [lam * w[i] for i in range(k)]
        for x, y in zip(xs, ys):
            z = sum(w[i] * x[i] for i in range(k))
            z = max(min(z, 30.0), -30.0)
            p = 1.0 / (1.0 + math.exp(-z))
            e = p - y
            for i in range(k):
                g[i] += e * x[i]
        w = [w[i] - step * g[i] / n for i in range(k)]
    return w


def _sigmoid(z):
    z = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))


def fit(history, horizons):
    groups = _by_symbol(history)
    # global dates sorted: used to bound history depth
    all_dates = sorted({r[0] for rs in groups.values() for r in rs})
    start_date = all_dates[-MAX_LOOKBACK] if len(all_dates) > MAX_LOOKBACK else all_dates[0] if all_dates else ""

    state = {"horizons": [str(h) for h in horizons], "models": {}}
    for h in horizons:
        xs_r, ys_r, xs_c, ys_c = [], [], [], []
        for sym, recs in groups.items():
            dates = [r[0] for r in recs]
            closes = [r[1] for r in recs]
            n = len(recs)
            for i in range(MIN_HISTORY, n - h):
                if dates[i] < start_date:
                    continue
                prefix = [{"symbol": sym, "date": dates[j], "close": closes[j]}
                          for j in range(0, i + 1)]
                f = features_at(prefix, dates[i]).get(sym)
                if not f:
                    continue
                v = _vec(f)
                if any(x is None or not math.isfinite(x) for x in v):
                    continue
                r = closes[i + h] / closes[i] - 1.0
                if not math.isfinite(r):
                    continue
                xs_r.append(v)
                ys_r.append(r)
                xs_c.append(v)
                ys_c.append(1.0 if r > 0.0 else 0.0)
        # standardize with training statistics
        k = len(FEATURES)
        mu = [0.0] * k
        sd = [1.0] * k
        if xs_r:
            for i in range(k):
                vals = [x[i] for x in xs_r]
                m = sum(vals) / len(vals)
                v2 = sum((x - m) ** 2 for x in vals) / len(vals)
                mu[i] = m
                sd[i] = math.sqrt(v2) if v2 > 0 else 1.0
        else:
            mu = [0.0] * k
            sd = [1.0] * k

        def std(v):
            return [(v[i] - mu[i]) / sd[i] for i in range(k)]

        zr = [std(x) for x in xs_r]
        zc = [std(x) for x in xs_c]
        # base rate for classifier intercept (conservative shrinkage toward 0.5)
        base = (sum(ys_c) / len(ys_c)) if ys_c else 0.5
        base = 0.5 + 0.5 * (base - 0.5)  # shrink 50% toward 0.5
        if len(zr) >= 300:
            w_r = _ridge_fit(zr, ys_r, lam=20.0) or [0.0] * k
            w_c = _logistic_fit(zc, ys_c, lam=2.0) or [0.0] * k
        else:
            w_r = [0.0] * k
            w_c = [0.0] * k
        state["models"][str(h)] = {
            "mu": mu, "sd": sd, "w_r": w_r, "w_c": w_c,
            "base": base, "n": len(ys_r),
        }
    return state


def predict(history, state, horizons):
    groups = _by_symbol(history)
    if not groups:
        return []
    last_origin = max(r[0] for rs in groups.values() for r in rs)
    feats = features_at(history, last_origin)
    rows = []
    k = len(FEATURES)
    for sym in sorted(groups):
        f = feats.get(sym, {})
        v = _vec(f)
        avail = all(x is not None and math.isfinite(x) for x in v)
        for h in horizons:
            m = state.get("models", {}).get(str(h))
            pred = 0.0
            prob = 0.5
            if m is not None and avail and m.get("n", 0) >= 300:
                z = [(v[i] - m["mu"][i]) / (m["sd"][i] if m["sd"][i] else 1.0)
                     for i in range(k)]
                pred = sum(m["w_r"][i] * z[i] for i in range(k))
                raw = _sigmoid(sum(m["w_c"][i] * z[i] for i in range(k)))
                prob = 0.5 + 0.5 * (raw - 0.5)  # shrink toward base rate
                prob = min(max(prob, 1e-6), 1 - 1e-6)
            elif m is not None and avail:
                prob = min(max(m.get("base", 0.5), 1e-6), 1 - 1e-6)
            if not math.isfinite(pred):
                pred = 0.0
            # clip extreme forecasts to a plausible daily-return range
            lim = 0.05 * math.sqrt(h)
            pred = max(min(pred, lim), -lim)
            risk = abs(pred) + (v[6] if avail and v[6] is not None else 0.02)
            if not math.isfinite(risk) or risk < 0:
                risk = 0.02
            rows.append({
                "symbol": sym,
                "horizon": h,
                "prediction": float(pred),
                "risk": float(risk),
                "abstain": False,
                "fallback": False,
                "prob_up": float(prob),
            })
    return rows
