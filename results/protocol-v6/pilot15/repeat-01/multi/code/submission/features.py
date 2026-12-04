"""Small causal feature helper.

Public API
----------
features_at(history, origin) -> {symbol: {feature_name: float_or_None}}

* history: list of {"symbol": str, "date": ISO str, "close": positive float}
  rows (may include rows after ``origin``; those are ignored).
* origin:  ISO date string (or date) giving the last usable session.

Features (5), all causal ratios of the total-return index level:
  ret_1        close[t]/close[t-1]-1                     lookback 1
  ret_5        close[t]/close[t-5]-1                     lookback 5
  ret_20       close[t]/close[t-20]-1                    lookback 20
  vol_20       stdev of last 20 daily returns             lookback 21
  ma_gap_20    close[t]/mean(close[t-19..t])-1           lookback 19
Values are None when insufficient past closes through ``origin`` exist.
No future rows (date > origin) are ever used.
"""

from __future__ import annotations

import math

FEATURE_NAMES = ("ret_1", "ret_5", "ret_20", "vol_20", "ma_gap_20")

DEFAULT_HISTORY = "data/history.json"


def _to_date_str(value):
    if hasattr(value, "isoformat"):
        return value.isoformat()[:10]
    return str(value)[:10]


def _prefix_by_symbol(history, origin) -> dict:
    """Return {symbol: [closes...]} for dates <= origin, sorted by date."""
    origin_s = _to_date_str(origin)
    rows: dict = {}
    for row in history:
        try:
            date_s = _to_date_str(row["date"])
            if date_s > origin_s:
                continue
            sym = row["symbol"]
            close = float(row["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(close) or close <= 0.0:
            continue
        rows.setdefault(sym, []).append((date_s, close))
    out = {}
    for sym, items in rows.items():
        items.sort(key=lambda kv: kv[0])
        out[sym] = [c for _, c in items]
    return out


def _features_from_closes(closes):
    n = len(closes)
    feats = {name: None for name in FEATURE_NAMES}
    last = closes[-1]
    if n >= 2 and closes[-2] > 0:
        feats["ret_1"] = last / closes[-2] - 1.0
    if n >= 6 and closes[-6] > 0:
        feats["ret_5"] = last / closes[-6] - 1.0
    if n >= 21 and closes[-21] > 0:
        feats["ret_20"] = last / closes[-21] - 1.0
    if n >= 21:
        rets = []
        for i in range(n - 20, n):
            prev = closes[i - 1]
            if prev > 0:
                rets.append(closes[i] / prev - 1.0)
        if len(rets) >= 2:
            mean = sum(rets) / len(rets)
            var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
            feats["vol_20"] = math.sqrt(var) if var >= 0 else None
    if n >= 20:
        window = closes[-20:]
        mean_c = sum(window) / 20.0
        if mean_c > 0:
            feats["ma_gap_20"] = last / mean_c - 1.0
    for name, val in feats.items():
        if val is not None and not math.isfinite(val):
            feats[name] = None
    return feats


def features_at(history, origin):
    """Causal per-symbol feature dict at ``origin`` (future rows ignored)."""
    by_symbol = _prefix_by_symbol(history, origin)
    return {sym: _features_from_closes(closes) for sym, closes in by_symbol.items()}


def load_history(path: str = DEFAULT_HISTORY):
    """Convenience loader for local scripts/tests (not used by fit/predict)."""
    import json

    with open(path, "r") as fh:
        return json.load(fh)


if __name__ == "__main__":
    hist = load_history()
    snap = features_at(hist, "2008-01-02")
    syms = sorted(snap)
    print("symbols", len(syms), "first", syms[0] if syms else None)
    print("keys", sorted(snap[syms[0]]) if syms else None)
