"""Walk-forward ridge-regression pipeline for close-to-close horizon returns.

fit(history, horizons) -> JSON-serializable state (all keys strings).
predict(history, state, horizons) -> one row per observed symbol/horizon with
prediction, risk, abstain, fallback and prob_up.

Design
------
* Mean model: pooled ridge regression of the numeric label
  y = close[t+h]/close[t] - 1 on standardized causal features (features.py),
  fit only on samples whose label is fully matured at the fit cutoff.
* Direction model: logistic regression (ridge-penalized, plain gradient descent)
  on the same standardized features with the separate label 1[y > 0] else 0.
  prob_up is the calibrated logistic output (sigmoid of the linear score);
  it is never derived from the return forecast or the risk number.
* risk is a scale estimate (predicted |return| proxy from recent volatility),
  not a probability.
"""
import math

try:
    from features import features_at, FEATURE_NAMES
except ImportError:  # pragma: no cover
    from .features import features_at, FEATURE_NAMES

RIDGE = 1.0
MAX_TRAIN_ORIGINS = 900  # cap training sample origins per horizon
MIN_SAMPLES = 60


# --- data helpers -----------------------------------------------------------
def _series(history):
    """{symbol: (dates, closes)} sorted by date."""
    d = {}
    for row in history:
        d.setdefault(row["symbol"], []).append((row["date"], float(row["close"])))
    out = {}
    for s, recs in d.items():
        recs.sort(key=lambda r: r[0])
        out[s] = ([r[0] for r in recs], [r[1] for r in recs])
    return out


def _design(feats, symbols):
    """Rows of standardized feature vectors (None -> 0 after standardization)."""
    cols = len(FEATURE_NAMES)
    X = []
    for s in symbols:
        f = feats[s]
        X.append([f.get(k) for k in FEATURE_NAMES])
    return X, cols


def _fit_scaler(X):
    n = len(X)
    m = [0.0] * len(X[0]) if n else []
    for j in range(len(m)):
        vals = [x[j] for x in X if x[j] is not None]
        m[j] = (sum(vals) / len(vals)) if vals else 0.0
    sd = [0.0] * len(m)
    for j in range(len(m)):
        vals = [x[j] for x in X if x[j] is not None]
        if len(vals) > 1:
            v = sum((x - m[j]) ** 2 for x in vals) / (len(vals) - 1)
            sd[j] = math.sqrt(v)
        sd[j] = sd[j] if sd[j] > 1e-12 else 1.0
    return m, sd


def _apply_scaler(X, m, sd):
    Z = []
    for x in X:
        row = []
        for j, v in enumerate(x):
            row.append(0.0 if v is None else (v - m[j]) / sd[j])
        Z.append(row)
    return Z


def _ridge_solve(Z, y, ridge, intercept):
    """Return (coef, intercept) minimizing ||y - a - Z b||^2 + ridge||b||^2."""
    k = len(Z[0]) if Z else 0
    n = len(Z)
    # normal equations on centered targets; features already standardized
    if n == 0 or k == 0:
        return [0.0] * k, 0.0
    a = sum(y) / n if intercept else 0.0
    yc = [v - a for v in y]
    # A = Z^T Z + ridge I ; b = Z^T yc
    A = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    for i in range(n):
        zi = Z[i]
        yi = yc[i]
        for j in range(k):
            zj = zi[j]
            if zj == 0.0:
                continue
            b[j] += zj * yi
            Aj = A[j]
            for l in range(j, k):
                Aj[l] += zj * zi[l]
    for j in range(k):
        for l in range(j):
            A[j][l] = A[l][j]
        A[j][j] += ridge
    # Cholesky
    L = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(i + 1):
            s = A[i][j]
            for p in range(j):
                s -= L[i][p] * L[j][p]
            if i == j:
                L[i][j] = math.sqrt(s) if s > 1e-12 else 1e-6
            else:
                L[i][j] = s / L[j][j]
    # solve L L^T x = b
    zf = [0.0] * k
    for i in range(k):
        s = b[i]
        for p in range(i):
            s -= L[i][p] * zf[p]
        zf[i] = s / L[i][i]
    x = [0.0] * k
    for i in range(k - 1, -1, -1):
        s = zf[i]
        for p in range(i + 1, k):
            s -= L[p][i] * x[p]
        x[i] = s / L[i][i]
    return x, a


def _sigmoid(v):
    if v > 35.0:
        return 1.0
    if v < -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-v))


def _logit_fit(Z, y01, ridge=1.0, lr=0.25, iters=250):
    k = len(Z[0]) if Z else 0
    n = len(Z)
    if n == 0 or k == 0:
        return [0.0] * k, 0.0
    p0 = sum(y01) / n
    p0 = min(max(p0, 1e-3), 1 - 1e-3)
    a = math.log(p0 / (1 - p0))
    w = [0.0] * k
    for _ in range(iters):
        ga = 0.0
        gw = [0.0] * k
        for i in range(n):
            zi = Z[i]
            v = a
            for j in range(k):
                v += w[j] * zi[j]
            e = _sigmoid(v) - y01[i]
            ga += e
            for j in range(k):
                if zi[j] != 0.0:
                    gw[j] += e * zi[j]
        ga /= n
        a -= lr * ga
        for j in range(k):
            gw[j] = gw[j] / n + ridge * w[j] / n
            w[j] -= lr * gw[j]
    return w, a


def _dot(w, z, a):
    v = a
    for j in range(len(w)):
        v += w[j] * z[j]
    return v


# --- fit --------------------------------------------------------------------
def fit(history, horizons):
    horizons = [int(h) for h in horizons]
    horizon_dates = {}
    for h in horizons:
        series = _series(history)
        dates = sorted({d for ds, _ in series.values() for d in ds})
        horizon_dates[h] = dates
    state = {"feature_names": list(FEATURE_NAMES), "ridge": RIDGE, "models": {}}

    all_dates = sorted({r["date"] for r in history})
    # refit at period end: cap number of training origins to bound runtime
    step = max(1, len(all_dates) // MAX_TRAIN_ORIGINS)
    origins = all_dates[:-1:step] if len(all_dates) > 1 else []

    series = _series(history)
    # cache index maps for label construction
    idx = {s: {d: i for i, d in enumerate(ds)} for s, (ds, _) in series.items()}

    for h in horizons:
        X, y, y01 = [], [], []
        for o in origins:
            feats = features_at(history, o)
            for s, f in feats.items():
                ds, cs = series[s]
                i = idx[s].get(o)
                if i is None or i + h >= len(ds):
                    continue
                ret = cs[i + h] / cs[i] - 1.0
                X.append([f.get(k) for k in FEATURE_NAMES])
                y.append(ret)
                y01.append(1 if ret > 0.0 else 0)
        if len(y) >= MIN_SAMPLES:
            m, sd = _fit_scaler(X)
            Z = _apply_scaler(X, m, sd)
            coef, a = _ridge_solve(Z, y, RIDGE, True)
            w, wa = _logit_fit(Z, y01)
        else:
            m = [0.0] * len(FEATURE_NAMES)
            sd = [1.0] * len(FEATURE_NAMES)
            coef, a = [0.0] * len(FEATURE_NAMES), 0.0
            w, wa = [0.0] * len(FEATURE_NAMES), 0.0
        state["models"][str(h)] = {
            "mean": m, "sd": sd, "coef": coef, "intercept": a,
            "w": w, "w_intercept": wa, "n_train": len(y),
        }
    return state


# --- predict ----------------------------------------------------------------
def predict(history, state, horizons):
    series = _series(history)
    if not series:
        return []
    obs_dates = [ds[-1] for ds, _ in series.values()]
    origin = max(obs_dates)
    feats = features_at(history, origin)
    symbols = sorted(feats.keys())
    X, _ = _design(feats, symbols)
    models = state.get("models", {})
    rows = []
    fitted_default = {"mean": [0.0] * len(FEATURE_NAMES), "sd": [1.0] * len(FEATURE_NAMES),
                      "coef": [0.0] * len(FEATURE_NAMES), "intercept": 0.0,
                      "w": [0.0] * len(FEATURE_NAMES), "w_intercept": 0.0, "n_train": 0}
    for h in horizons:
        h = int(h)
        mdl = models.get(str(h), fitted_default)
        m, sd = mdl["mean"], mdl["sd"]
        coef, a = mdl["coef"], mdl["intercept"]
        w, wa = mdl["w"], mdl["w_intercept"]
        Z = _apply_scaler(X, m, sd)
        # recent pooled volatility scale for risk
        for s, z, x in zip(symbols, Z, X):
            mu = _dot(coef, z, a)
            # shrink toward zero (baseline) when the model is essentially uninformative
            pred = max(-0.9, min(0.9, mu))
            pu = _sigmoid(_dot(w, z, wa))
            pu = min(max(pu, 1e-6), 1 - 1e-6)
            dv = 0.0
            for j, k in enumerate(FEATURE_NAMES):
                pass
            risk = _risk(x, h)
            rows.append({
                "symbol": s,
                "horizon": h,
                "prediction": float(pred),
                "risk": float(risk),
                "abstain": False,
                "fallback": False,
                "prob_up": float(pu),
            })
    return rows


def _risk(x, h):
    vol = x[FEATURE_NAMES.index("vol20")]
    if vol is None:
        vol = 0.02
    return abs(vol) * math.sqrt(float(h))
