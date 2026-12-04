"""Causal feature helper for the walk-forward panel.

Contract
--------
features_at(history, origin) -> {symbol: {feature_name: float | None}}

* `history` is a list of {"symbol": str, "date": ISO-str, "close": positive float}.
* `origin` is an ISO date string (or datetime.date) naming the last session that
  may be used. Rows strictly after `origin` are ignored: the function filters the
  panel by date <= origin BEFORE computing anything, so future rows supplied in
  `history` cannot leak into the features.
* One entry per symbol observed at or before `origin`; the same feature names for
  every symbol.
* `None` means "unavailable / warmup", never an error.
* All values are dimensionless (returns, realized-vol, ratios, cross-sectional
  z-scores) so they are comparable across folds. No fitted state is used, so the
  helper is trivially safe to call in every fit/predict worker.

Features (6)
------------
ret_1      close[t]/close[t-1] - 1                    (needs 2 closes)
ret_5      close[t]/close[t-5] - 1                    (needs 6 closes)
vol_20     std of last 20 daily log returns           (needs 21 closes)
mom_gap    close[t-5]/close[t-20] - 1, i.e. a 15-session
           momentum window that ends 5 sessions before
           the origin (a mild reversal/momentum gap)  (needs 21 closes)
dist_ma20  close[t]/mean(close[t-19..t]) - 1          (needs 20 closes)
xs_rank_5  cross-sectional rank in [0,1] of ret_5
           across symbols available at `origin`        (needs >=2 symbols with ret_5)
"""

from __future__ import annotations

import math

REQUIRED_LOOKBACK = 21  # sessions of closes needed before every feature is non-null

FEATURE_NAMES = (
    "ret_1",
    "ret_5",
    "vol_20",
    "mom_gap",
    "dist_ma20",
    "xs_rank_5",
)


def _as_iso(value):
    """Normalise an origin (str or date-like) to an ISO date string."""
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _series_through(history, origin):
    """Per-symbol date-sorted closes using only rows with date <= origin."""
    cut = _as_iso(origin)
    raw = {}
    for row in history:
        try:
            sym = row["symbol"]
            date = row["date"]
            close = float(row["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if _as_iso(date) > cut:          # causal filter: future rows dropped
            continue
        if not (close > 0.0) or not math.isfinite(close):
            continue
        raw.setdefault(sym, []).append((_as_iso(date), close))
    out = {}
    for sym, pairs in raw.items():
        pairs.sort(key=lambda p: p[0])
        out[sym] = pairs
    return out


def _finite_or_none(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _features_from_closes(closes):
    """Compute the per-symbol (no cross-sectional) features from a close list."""
    n = len(closes)
    ret_1 = ret_5 = vol_20 = mom_gap = dist_ma20 = None
    if n >= 2:
        c0, c1 = closes[-1], closes[-2]
        if c1 > 0:
            ret_1 = c0 / c1 - 1.0
    if n >= 6:
        c0, c5 = closes[-1], closes[-6]
        if c5 > 0:
            ret_5 = c0 / c5 - 1.0
    if n >= 21:
        window = closes[-21:]
        logs = [math.log(window[i] / window[i - 1]) for i in range(1, 21)
                if window[i - 1] > 0 and window[i] > 0]
        if len(logs) == 20:
            mu = sum(logs) / 20.0
            var = sum((x - mu) ** 2 for x in logs) / 20.0
            vol_20 = math.sqrt(var)
        c5, c20 = closes[-6], closes[-21]
        if c20 > 0:
            mom_gap = c5 / c20 - 1.0
    if n >= 20:
        window = closes[-20:]
        ma = sum(window) / 20.0
        if ma > 0:
            dist_ma20 = closes[-1] / ma - 1.0
    return {
        "ret_1": ret_1,
        "ret_5": ret_5,
        "vol_20": vol_20,
        "mom_gap": mom_gap,
        "dist_ma20": dist_ma20,
    }


def features_at(history, origin):
    """Return {symbol: {feature_name: finite float or None}} as of `origin`."""
    series = _series_through(history, origin)
    if not series:
        return {}

    feats = {}
    for sym, pairs in series.items():
        feats[sym] = _features_from_closes([p[1] for p in pairs])

    # Cross-sectional rank of ret_5 across the symbols available at origin.
    avail = [(s, f["ret_5"]) for s, f in feats.items()
             if f["ret_5"] is not None and math.isfinite(f["ret_5"])]
    ranks = {}
    m = len(avail)
    if m >= 2:
        avail.sort(key=lambda t: t[1])
        i = 0
        while i < m:
            j = i
            while j + 1 < m and avail[j + 1][1] == avail[i][1]:
                j += 1
            # average rank for ties, scaled to [0, 1]
            avg_rank = (i + j) / 2.0
            value = avg_rank / (m - 1.0)
            for k in range(i, j + 1):
                ranks[avail[k][0]] = value
            i = j + 1

    symbols = sorted(feats)
    out = {}
    for sym in symbols:
        f = feats[sym]
        rec = {name: _finite_or_none(f[name]) for name in FEATURE_NAMES[:-1]}
        rec["xs_rank_5"] = _finite_or_none(ranks.get(sym))
        out[sym] = rec
    return out
