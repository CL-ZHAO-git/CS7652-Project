"""Causal feature helper for the walk-forward return/direction pipeline."""
import math

_STATS = [("ret1", 1), ("ret5", 5), ("ret20", 20), ("ret60", 60)]


def _panel(history, origin):
    """Return {symbol: list of (date, close)} truncated to rows with date <= origin."""
    panel = {}
    for row in history:
        d = row["date"]
        if d > origin:
            continue
        panel.setdefault(row["symbol"], []).append((d, float(row["close"])))
    return panel


def features_at(history, origin):
    """Causal features for every symbol observed through origin."""
    panel = _panel(history, origin)
    out = {}
    # cross-sectional ret20 ranking support
    ret20s = {}
    for sym, recs in panel.items():
        recs.sort(key=lambda r: r[0])
        closes = [c for _, c in recs]
        n = len(closes)
        f = {}
        for name, lag in _STATS:
            if n >= lag + 1 and closes[-1 - lag] > 0:
                f[name] = closes[-1] / closes[-1 - lag] - 1.0
            else:
                f[name] = None
        # volatility of daily returns over last 20 sessions
        if n >= 21:
            rets = [closes[i] / closes[i - 1] - 1.0 for i in range(n - 20, n)]
            m = sum(rets) / len(rets)
            v = sum((r - m) ** 2 for r in rets) / (len(rets) - 1)
            f["vol20"] = math.sqrt(v) if v > 0 else None
        else:
            f["vol20"] = None
        # short/long volatility ratio proxy (mean abs ret 5 vs 20)
        if n >= 21:
            abs20 = sum(abs(closes[i] / closes[i - 1] - 1.0) for i in range(n - 20, n)) / 20.0
            abs5 = sum(abs(closes[i] / closes[i - 1] - 1.0) for i in range(n - 5, n)) / 5.0
            f["volratio"] = (abs5 / abs20) if abs20 > 0 else None
        else:
            f["volratio"] = None
        # distance from 60-day max / min
        if n >= 60:
            w = closes[-60:]
            hi, lo = max(w), min(w)
            cur = closes[-1]
            f["dist_hi60"] = (cur / hi - 1.0) if hi > 0 else None
            f["dist_lo60"] = (cur / lo - 1.0) if lo > 0 else None
        else:
            f["dist_hi60"] = None
            f["dist_lo60"] = None
        ret20s[sym] = f["ret20"]
        out[sym] = f
    # cross-sectional rank of ret20 in [0,1]
    avail = sorted([(v, s) for s, v in ret20s.items() if v is not None])
    k = len(avail)
    for rank, (_, s) in enumerate(avail):
        out[s]["cs_rank_ret20"] = (rank + 0.5) / k if k > 0 else None
    for s in out:
        if "cs_rank_ret20" not in out[s]:
            out[s]["cs_rank_ret20"] = None
    return out


FEATURE_NAMES = ["ret1", "ret5", "ret20", "ret60", "vol20", "volratio",
                 "dist_hi60", "dist_lo60", "cs_rank_ret20"]
