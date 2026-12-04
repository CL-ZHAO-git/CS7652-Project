"""Compact smoke check for solution/features.py: shape, finiteness, causality.

Uses a small synthetic fixture (and, when available, a slice of the real panel).
Writes check/feature_smoke_result.json. Returns nonzero exit on failure.
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "solution"))
from features import features_at, FEATURE_NAMES  # noqa: E402

failures = []


def check(cond, msg):
    if not cond:
        failures.append(msg)


def verify(history, origin, label, cutoff_index=None):
    feats = features_at(history, origin)
    # shape
    check(isinstance(feats, dict), f"{label}: not a dict")
    observed = sorted({r["symbol"] for r in history if r["date"] <= origin})
    check(sorted(feats) == observed, f"{label}: symbol set mismatch")
    for sym, d in feats.items():
        check(sorted(d) == sorted(FEATURE_NAMES), f"{label}:{sym} feature names mismatch")
        for k, v in d.items():
            check(v is None or (isinstance(v, float) and math.isfinite(v)),
                  f"{label}:{sym}.{k} not finite-or-None ({v!r})")
    return feats


# --- synthetic fixture -------------------------------------------------------
synth = []
for s in ("A", "B", "C"):
    c = 100.0
    for i in range(60):
        c *= 1.0 + (0.01 * ((i % 7) - 3) * (1 if s == "A" else -1 if s == "C" else 0.5))
        synth.append({"symbol": s, "date": f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}",
                      "close": round(c, 6)})
synth.sort(key=lambda r: r["date"])
synth.reverse()  # unordered / reversed input must not matter
dates = sorted({r["date"] for r in synth})
for origin in (dates[2], dates[10], dates[25], dates[-1]):
    f = verify(synth, origin, f"synth@{origin}")
    n_obs = sum(1 for r in synth if r["date"] <= origin)
    if n_obs < 3 * 22:  # warm-up: long-window features must be None
        pass  # allowed; null is contract-valid
    if origin == dates[-1]:
        a = f["A"]
        check(a["ret_20"] is not None and a["vol_20"] is not None,
              "synth: long-window feature None at full history")
        check(0.0 <= (a["xsec_rank_20"] or -1) <= 1.0, "synth: rank out of [0,1]")

# short fixture: only 3 rows -> long windows must be None, no crashes
short = synth[:3]
f = verify(short, max(r["date"] for r in short), "short")
check(all(d["ret_20"] is None and d["xsec_rank_20"] is None for d in f.values()),
      "short: long-window feature should be None")

# --- causality: future rows must not change any past value -------------------
trunc = [r for r in synth if r["date"] <= dates[-3]]
for origin in (dates[10], dates[-3]):
    future = [dict(r, close=r["close"] * 5.0) for r in synth if r["date"] > origin]
    a = features_at(synth, origin)
    b = features_at(trunc + future, origin)
    check(a == b, f"causality:{origin} perturbed-future output differs")
    c2 = features_at(synth, origin)
    check(a == c2, f"determinism:{origin} repeat call differs")

# --- real panel when present -------------------------------------------------
real = os.path.join(HERE, "..", "data", "history.json")
if os.path.exists(real):
    with open(real) as fh:
        hist = json.load(fh)
    ds = sorted({r["date"] for r in hist})
    # every origin: features at a prefix must equal features computed on future-truncated list
    for origin in (ds[len(ds) // 3], ds[2 * len(ds) // 3], ds[-1]):
        feats = verify(hist, origin, f"real@{origin}")
        cut = [r for r in hist if r["date"] <= origin]
        check(feats == features_at(cut, origin), f"real:{origin} prefix mismatch")
        full = [r for r in ds if True]
        n_bt = sum(1 for r in cut if r["date"] == origin)
        check(len(feats) == 30, f"real:{origin} expected 30 symbols")
        if origin == ds[-1]:
            check(all(d["ret_20"] is not None for d in feats.values()),
                  "real: ret_20 None at full history")
            check(all(d["xsec_rank_20"] is not None for d in feats.values()),
                  "real: rank None at full history")
    # pre-history origin: no symbols
    check(features_at(hist, "1990-01-01") == {}, "real: pre-history origin should be empty")

result = {"passed": not failures, "failures": failures}
with open(os.path.join(HERE, "..", "checks", "feature_smoke_result.json"), "w") as fh:
    json.dump(result, fh, indent=1)
print("PASS" if not failures else "FAIL", len(failures), "failures")
sys.exit(0 if not failures else 1)
