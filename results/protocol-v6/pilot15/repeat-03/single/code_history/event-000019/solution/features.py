"""Causal feature helper: features_at(history, origin).

Only rows with date <= origin are used. Missing lookback yields None.
"""
import math

NAMES = [
    "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
    "mom_20_5", "vol_10", "vol_20", "ma_gap_10", "ma_gap_20",
    "range_5", "last_gap",
]


def feature_names():
    return list(NAMES)


def _finite(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _sym_features(dates, closes, origin):
    """dates/closes for one symbol, sorted, already truncated to <= origin."""
    n = len(closes)
    out = {k: None for k in NAMES}
    if n == 0:
        return out

    def ret(k):
        if n <= k:
            return None
        c0 = closes[n - 1 - k]
        if c0 <= 0:
            return None
        return _finite(closes[n - 1] / c0 - 1.0)

    out["ret_1"] = ret(1)
    out["ret_3"] = ret(3)
    out["ret_5"] = ret(5)
    out["ret_10"] = ret(10)
    out["ret_20"] = ret(20)

    if n > 25:
        a = closes[n - 6] / closes[n - 26] - 1.0 if closes[n - 26] > 0 else None
        b = ret(5)
        out["mom_20_5"] = _finite(a - b) if (a is not None and b is not None) else None

    for k, name in ((10, "vol_10"), (20, "vol_20")):
        if n >= k + 1:
            rs = [closes[i] / closes[i - 1] - 1.0 for i in range(n - k, n)]
            m = sum(rs) / k
            v = sum((r - m) ** 2 for r in rs) / k
            out[name] = _finite(math.sqrt(v))

    for k, name in ((10, "ma_gap_10"), (20, "ma_gap_20")):
        if n >= k:
            m = sum(closes[n - k:n]) / k
            if m > 0:
                out[name] = _finite(closes[n - 1] / m - 1.0)

    if n >= 6:
        seg = closes[n - 6:n]
        if abs(seg[0]) > 0:
            out["range_5"] = _finite(seg[-1] / seg[0] - 1.0)

    out["last_gap"] = _finite(dates[n - 1] - dates[n - 2]) if n >= 2 else None
    # last_gap as numeric day difference is unavailable from string dates here;
    # keep None to avoid mixing types.
    out["last_gap"] = None
    return out


def features_at(history, origin):
    by_sym = {}
    for r in history:
        if r["date"] > origin:
            continue
        by_sym.setdefault(r["symbol"], []).append((r["date"], float(r["close"])))
    res = {}
    for sym, series in by_sym.items():
        series.sort(key=lambda t: t[0])
        dates = [d for d, _ in series]
        closes = [c for _, c in series]
        res[sym] = _sym_features(dates, closes, origin)
    return res
