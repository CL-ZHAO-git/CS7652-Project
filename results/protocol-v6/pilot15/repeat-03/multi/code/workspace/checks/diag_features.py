"""Diagnostic copy of the feature smoke checks; prints each step so local
inspection can locate failures (run_python stdout stays local)."""
import json
import math
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "solution"))
from features import features_at, FEATURE_NAMES  # noqa: E402


def verify(history, origin, label):
    print("step", label)
    feats = features_at(history, origin)
    assert isinstance(feats, dict), f"{label}: not a dict"
    observed = sorted({r["symbol"] for r in history if r["date"] <= origin})
    assert sorted(feats) == observed, f"{label}: symbol set mismatch {sorted(feats)} vs {observed}"
    for sym, d in feats.items():
        assert sorted(d) == sorted(FEATURE_NAMES), f"{label}:{sym} names {sorted(d)}"
        for k, v in d.items():
            assert v is None or (isinstance(v, float) and math.isfinite(v)), f"{label}:{sym}.{k}={v!r}"
    return feats


synth = []
for s in ("A", "B", "C"):
    c = 100.0
    for i in range(60):
        c *= 1.0 + (0.01 * ((i % 7) - 3) * (1 if s == "A" else -1 if s == "C" else 0.5))
        synth.append({"symbol": s, "date": f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}",
                      "close": round(c, 6)})
synth.sort(key=lambda r: r["date"])
synth.reverse()
dates = sorted({r["date"] for r in synth})
print("n dates", len(dates), dates[0], dates[-1])
for origin in (dates[2], dates[10], dates[25], dates[-1]):
    verify(synth, origin, f"synth@{origin}")
print("synth ok")
last3 = dates[-3:]
short = [r for r in synth if r["date"] in last3]
f = verify(short, last3[-1], "short")
print("short", json.dumps(f["A"]))
print("short ok")
for origin in (dates[10], dates[-3]):
    future = [dict(r, close=r["close"] * 5.0) for r in synth if r["date"] > origin]
    a = features_at(synth, origin)
    b = features_at(synth + future, origin)
    assert a == b, f"causality:{origin}"
print("causality ok")
real = os.path.join(HERE, "..", "data", "history.json")
print("real exists", os.path.exists(real))
print("ALL OK")
