"""Causal feature helper: features_at(history, origin) -> {symbol: {name: value}}."""

LOOKBACKS = (1, 2, 3, 5, 10, 20)


def _series(history):
    """Return {symbol: {date: close}} using only rows (any order)."""
    out = {}
    for r in history:
        out.setdefault(r["symbol"], {})[r["date"]] = float(r["close"])
    return out


def _features_for_closes(closes):
    """closes: list of close levels in ascending date order (through origin)."""
    n = len(closes)
    f = {}
    if n == 0:
        return f
    f["close"] = closes[-1]
    f["log_close"] = __import__("math").log(closes[-1]) if closes[-1] > 0 else None
    for k in LOOKBACKS:
        if n >= k + 1 and closes[-k - 1] > 0:
            f["ret_%d" % k] = closes[-1] / closes[-k - 1] - 1.0
        else:
            f["ret_%d" % k] = None
    # volatility of 1-day returns over trailing windows
    if n >= 21:
        rets = [closes[i] / closes[i - 1] - 1.0 for i in range(n - 20, n)]
        mean = sum(rets) / len(rets)
        var = sum((x - mean) ** 2 for x in rets) / (len(rets) - 1)
        f["vol_20"] = var ** 0.5
    else:
        f["vol_20"] = None
    if n >= 11:
        rets = [closes[i] / closes[i - 1] - 1.0 for i in range(n - 10, n)]
        mean = sum(rets) / len(rets)
        var = sum((x - mean) ** 2 for x in rets) / (len(rets) - 1)
        f["vol_10"] = var ** 0.5
    else:
        f["vol_10"] = None
    # trailing max drawdown-free trend: close vs 20-day mean
    if n >= 20:
        m = sum(closes[-20:]) / 20.0
        f["close_over_ma20"] = closes[-1] / m - 1.0 if m > 0 else None
    else:
        f["close_over_ma20"] = None
    return f


import math  # noqa: E402


def features_at(history, origin):
    """Features as of `origin` (inclusive); ignores later rows."""
    by = {}
    for r in history:
        if r["date"] > origin:
            continue
        by.setdefault(r["symbol"], {})[r["date"]] = float(r["close"])
    res = {}
    for sym, dmap in by.items():
        dates = sorted(dmap)
        res[sym] = _features_for_closes([dmap[d] for d in dates])
    return res
