"""Compact smoke check for solution/features.py: shape, finite values, causality.

Run: python checks/feature_smoke.py   (exit 0 = pass, non-zero = fail)
No exceptions are swallowed; failures surface with a message and location.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "solution"))
from features import features_at, FEATURE_NAMES  # noqa: E402


def verify(history, origin, label):
    feats = features_at(history, origin)
    assert isinstance(feats, dict), f"{label}: not a dict"
    observed = sorted({r["symbol"] for r in history if r["date"] <= origin})
    assert sorted(feats) == observed, f"{label}: symbol set mismatch"
    for sym, d in feats.items():
        assert sorted(d) == sorted(FEATURE_NAMES), f"{label}:{sym}: feature names"
        for k, v in d.items():
            assert v is None or (isinstance(v, float) and math.isfinite(v)), \
                f"{label}:{sym}.{k} is not finite/None"
    return feats


# --- synthetic panel: 3 symbols x 40 sessions, shuffled row order, integer closes
synth = []
for s in ("A", "B", "C"):
    for i in range(40):
        base = 100 + i * (1 if s == "A" else 2 if s == "B" else 3)
        synth.append({"symbol": s,
                      "date": "2020-01-%02d" % (i + 1) if i < 31 else "2020-02-%02d" % (i - 30),
                      "close": float(base)})
synth = synth[::-1]  # unsorted on purpose
dates = sorted({r["date"] for r in synth})

# shape + finite values at several origins (warm-up None allowed)
early = verify(synth, dates[0], "early")          # 1 close: all long windows None
assert early["A"]["ret_1"] is None, "ret_1 must be None with one close"
for origin in (dates[4], dates[15], dates[25], dates[-1]):
    verify(synth, origin, f"synth@{origin}")
full = features_at(synth, dates[-1])
assert full["A"]["ret_20"] is not None and full["A"]["xsec_rank_20"] is not None

# causal-prefix consistency: adding rows after origin must not change output
for origin in (dates[15], dates[-3]):
    truncated = [r for r in synth if r["date"] <= origin]
    a = features_at(synth, origin)
    b = features_at(truncated, origin)
    assert a == b, f"causality(prefix) mismatch at {origin}"
    future = [dict(r, close=r["close"] * 7.0) for r in synth if r["date"] > origin]
    c = features_at(synth + future, origin)
    assert a == c, f"causality(future rows) mismatch at {origin}"

# origin before all rows: empty result, no crash
assert features_at(synth, "2019-12-31") == {}
print("feature smoke: PASS")
