"""Causal feature helper.

Public API
----------
features_at(history, origin) -> {symbol: {feature_name: float | None}}

* ``history`` is a list of dict rows ``{"symbol", "date", "close"}``; it may
  contain rows with ``date > origin``. Such rows are ignored
  (prefix-causal / future-perturbation invariant).
* ``origin`` is an ISO date string ``YYYY-MM-DD`` (lexicographic ordering is
  chronological for this format).
* Every symbol observed with ``date <= origin`` is present in the result.
* Values are finite floats or ``None`` during documented warm-up windows.

Features (all per symbol, computed only from closes at dates <= origin)
----------------------------------------------------------------------
ret_1   : 1-session close ratio - 1                       (needs 2 closes)
ret_5   : 5-session close ratio - 1                       (needs 6 closes)
mom_20  : 20-session close ratio - 1                      (needs 21 closes)
vol_20  : stdev of daily returns over the last 20 returns  (needs 21 closes)
xs_rank_mom_20 : cross-sectional percentile rank in [0,1] of mom_20 among
                 symbols with an available mom_20 at origin (needs >= 2
                 symbols ranked; else None). Higher = stronger momentum.
"""

from __future__ import annotations

import math

FEATURE_NAMES = ("ret_1", "ret_5", "mom_20", "vol_20", "xs_rank_mom_20")

__all__ = ["features_at", "FEATURE_NAMES"]


def _series_upto(history, origin):
    """Group closes by symbol using only rows with date <= origin."""
    series = {}
    for row in history:
        try:
            date = row["date"]
            sym = row["symbol"]
            close = float(row["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(date, str) or date > origin:
            continue
        if not (isinstance(close, float) and math.isfinite(close)) or close <= 0.0:
            continue
        series.setdefault(sym, []).append((date, close))
    for sym in series:
        series[sym].sort(key=lambda t: t[0])
    return series


def _symbol_features(closes):
    out = {name: None for name in FEATURE_NAMES}
    n = len(closes)
    if n >= 2 and closes[-2] > 0.0:
        out["ret_1"] = closes[-1] / closes[-2] - 1.0
    if n >= 6 and closes[-6] > 0.0:
        out["ret_5"] = closes[-1] / closes[-6] - 1.0
    if n >= 21 and closes[-21] > 0.0:
        out["mom_20"] = closes[-1] / closes[-21] - 1.0
    if n >= 21:
        rets = [closes[i] / closes[i - 1] - 1.0
                for i in range(n - 20, n) if closes[i - 1] > 0.0]
        if len(rets) >= 20:
            mean = sum(rets) / len(rets)
            var = sum((r - mean) ** 2 for r in rets) / len(rets)
            out["vol_20"] = math.sqrt(max(var, 0.0))
    return out


def features_at(history, origin):
    """Return causal per-symbol features using only closes dated <= origin."""
    if not isinstance(origin, str):
        raise ValueError("origin must be an ISO date string")
    series = _series_upto(history, origin)
    result = {}
    for sym, pairs in series.items():
        if not pairs:
            continue
        result[sym] = _symbol_features([c for _, c in pairs])

    ranked = {s: f["mom_20"] for s, f in result.items() if f["mom_20"] is not None}
    if len(ranked) >= 2:
        ordered = sorted(ranked.items(), key=lambda kv: kv[1])
        denom = float(len(ordered) - 1)
        for pos, (sym, _) in enumerate(ordered):
            result[sym]["xs_rank_mom_20"] = pos / denom

    for feat in result.values():
        for name, value in feat.items():
            if value is not None:
                if not math.isfinite(value):
                    feat[name] = None
                else:
                    feat[name] = float(value)
    return result
