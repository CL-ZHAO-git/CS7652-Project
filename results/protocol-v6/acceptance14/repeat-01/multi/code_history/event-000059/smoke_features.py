"""Compact smoke check for solution/features.py (kept outside solution/)."""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "solution"))

from features import FEATURE_NAMES, features_at  # noqa: E402


def load_history():
    with open(os.path.join(HERE, "data", "history.json"), "r") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get("rows") or data.get("history") or []
    return data


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    history = load_history()
    check(len(history) > 0, "empty history")
    dates = sorted({r["date"] for r in history})
    symbols = sorted({r["symbol"] for r in history})

    origins = [dates[0], dates[1], dates[25], dates[400], dates[-6]] + dates[1200:1204]
    for origin in origins:
        feats = features_at(history, origin)
        observed = {r["symbol"] for r in history if r["date"] <= origin}
        check(set(feats) == observed,
              "symbol set mismatch at %s: %d vs %d" % (origin, len(feats), len(observed)))
        for sym, f in feats.items():
            check(set(f) == set(FEATURE_NAMES), "feature keys differ for %s at %s" % (sym, origin))
            for name, v in f.items():
                check(v is None or (isinstance(v, float) and math.isfinite(v)),
                      "non-finite %s/%s at %s" % (sym, name, origin))
            # warm-up expectations from the documented lookbacks
            n = sum(1 for r in history if r["symbol"] == sym and r["date"] <= origin)
            if n < 2:
                check(f["ret_1"] is None, "ret_1 should be null with %d closes" % n)
            if n < 6:
                check(f["ret_5"] is None, "ret_5 should be null with %d closes" % n)
            if n < 21:
                check(f["mom_20"] is None and f["vol_20"] is None,
                      "20-session features should be null with %d closes" % n)
            check(f["xs_rank_mom_20"] is None or 0.0 <= f["xs_rank_mom_20"] <= 1.0,
                  "rank out of range")

    # causal-prefix consistency: truncating history must not change results
    for origin in dates[300:305] + [dates[-6]]:
        truncated = [r for r in history if r["date"] <= origin]
        a = features_at(history, origin)
        b = features_at(truncated, origin)
        check(a == b, "future rows changed features at %s" % origin)
        # future perturbation: inflate all rows after origin
        bumped = [dict(r, close=r["close"] * 7.0) if r["date"] > origin else r
                  for r in history]
        check(features_at(bumped, origin) == a,
              "perturbed future rows changed features at %s" % origin)
        # warm-up: origin-based availability must never exceed available closes
        check(all(set(f) == set(FEATURE_NAMES) for f in a.values()), "bad keys")

    # degenerate fixtures must return nulls, not raise
    tiny = [{"symbol": "A", "date": "2020-01-01", "close": 100.0}]
    out = features_at(tiny, "2020-01-01")
    check(list(out) == ["A"] and all(v is None for v in out["A"].values()),
          "single-row warm-up must be all null")
    out = features_at(tiny, "2019-12-31")
    check(out == {}, "no rows before origin should give empty mapping")

    print("SMOKE OK: origins=%d symbols=%d" % (len(origins), len(symbols)))
    print("symbols:", symbols[0], "...", symbols[-1])
    print("finite sample:", {k: v for k, v in features_at(history, dates[-6])[symbols[0]].items()})


if __name__ == "__main__":
    main()
