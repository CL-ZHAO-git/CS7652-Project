"""Causal feature helper. Only data with date <= origin is used."""
import math


def _by_symbol(history, origin=None):
    d = {}
    for row in history:
        if origin is not None and row["date"] > origin:
            continue
        d.setdefault(row["symbol"], []).append((row["date"], float(row["close"])))
    return d


def features_at(history, origin):
    groups = _by_symbol(history, origin)
    out = {}
    for sym, recs in groups.items():
        recs.sort(key=lambda r: r[0])
        closes = [c for _, c in recs]
        n = len(closes)
        f = {}

        def ret(k):
            if n >= k + 1 and closes[n - 1 - k] > 0:
                v = closes[-1] / closes[-1 - k] - 1.0
                return v if math.isfinite(v) else None
            return None

        f["ret_1"] = ret(1)
        f["ret_3"] = ret(3)
        f["ret_5"] = ret(5)
        f["ret_10"] = ret(10)
        f["ret_20"] = ret(20)
        f["ret_60"] = ret(60)

        # volatility of daily returns over last 20 sessions
        if n >= 21:
            rs = [closes[i] / closes[i - 1] - 1.0 for i in range(n - 20, n) if closes[i - 1] > 0]
            if len(rs) >= 5:
                m = sum(rs) / len(rs)
                sd = math.sqrt(sum((x - m) ** 2 for x in rs) / len(rs))
                f["vol_20"] = sd if math.isfinite(sd) else None
            else:
                f["vol_20"] = None
        else:
            f["vol_20"] = None

        # distance from 20-session moving average
        if n >= 20:
            ma = sum(closes[-20:]) / 20.0
            f["ma_gap_20"] = (closes[-1] / ma - 1.0) if ma > 0 else None
        else:
            f["ma_gap_20"] = None

        # distance from 60-session high
        if n >= 60:
            hi = max(closes[-60:])
            f["hi_gap_60"] = (closes[-1] / hi - 1.0) if hi > 0 else None
        else:
            f["hi_gap_60"] = None

        out[sym] = f
    return out
