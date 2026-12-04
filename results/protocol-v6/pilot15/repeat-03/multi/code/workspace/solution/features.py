"""Causal feature helper: features_at(history, origin) -> {symbol: {name: value|null}}.

Signatures
----------
features_at(history, origin) -> dict[str, dict[str, float | None]]
    history: list[{symbol: str, date: "YYYY-MM-DD", close: positive float}]
             (may contain rows with date > origin; those are ignored)
    origin:  ISO date string; only closes with date <= origin are used.
    Returns every symbol observed at or before origin with a consistent set of
    feature names. Values may be None during documented warm-up.

FEATURE_NAMES: tuple of the feature names produced for every symbol.
LOOKBACK: closes required (per symbol) for the longest-window feature.
"""
from __future__ import annotations

import math

FEATURE_NAMES = (
    "ret_1",        # 1-session return                     (needs 2 closes)
    "ret_5",        # 5-session return                     (needs 6 closes)
    "ret_20",       # 20-session return                    (needs 21 closes)
    "vol_20",       # stdev of daily returns over 20 days  (needs 21 closes)
    "ma_gap_10",    # close / mean(close last 10) - 1      (needs 10 closes)
    "xsec_rank_20", # cross-sectional rank of ret_20 in [0,1], 1 = highest
)

LOOKBACK = 21


def _num(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def _prefix_closes(history, origin):
    """Per-symbol list of (date, close) sorted by date, keeping only date <= origin."""
    by_sym = {}
    for row in history or ():
        try:
            sym = row["symbol"]
            d = row["date"]
            c = _num(row["close"])
        except (TypeError, KeyError):
            continue
        if c is None or c <= 0.0:
            continue
        if d > origin:  # ISO dates compare lexicographically == chronologically
            continue
        by_sym.setdefault(sym, []).append((d, c))
    for sym in by_sym:
        by_sym[sym].sort(key=lambda t: t[0])
    return by_sym


def _ret(closes, k):
    if len(closes) <= k:
        return None
    base = closes[-1 - k]
    if base <= 0.0:
        return None
    return closes[-1] / base - 1.0


def _vol(closes, k):
    if len(closes) < k + 1:
        return None
    rets = [closes[i] / closes[i - 1] - 1.0
            for i in range(len(closes) - k, len(closes))]
    m = sum(rets) / k
    var = sum((r - m) ** 2 for r in rets) / (k - 1)
    v = math.sqrt(var)
    return v if math.isfinite(v) else None


def _ma_gap(closes, k):
    if len(closes) < k:
        return None
    ma = sum(closes[-k:]) / k
    if ma <= 0.0:
        return None
    return closes[-1] / ma - 1.0


def features_at(history, origin):
    """Causal features as of `origin` (all rows with date > origin are ignored)."""
    by_sym = _prefix_closes(history, origin)
    out = {}
    r20 = {}
    for sym in sorted(by_sym):
        closes = [c for _, c in by_sym[sym]]
        r20v = _ret(closes, 20)
        r20[sym] = r20v
        out[sym] = {
            "ret_1": _ret(closes, 1),
            "ret_5": _ret(closes, 5),
            "ret_20": r20v,
            "vol_20": _vol(closes, 20),
            "ma_gap_10": _ma_gap(closes, 10),
            "xsec_rank_20": None,
        }
    # cross-sectional rank (0 = lowest, 1 = highest); ties get average rank
    vals = [(s, v) for s, v in r20.items() if v is not None]
    n = len(vals)
    if n >= 2:
        order = sorted(range(n), key=lambda i: vals[i][1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]][1] == vals[order[i]][1]:
                j += 1
            avg = (i + j) / 2.0
            for t in range(i, j + 1):
                ranks[order[t]] = avg / (n - 1)
            i = j + 1
        for t in range(n):
            out[vals[t][0]]["xsec_rank_20"] = ranks[t]
    return out
