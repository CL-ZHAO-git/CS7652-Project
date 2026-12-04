"""Compact causal smoke check for solution/features.py (kept outside solution/)."""
import json
import math
import sys

sys.path.insert(0, "solution")
from features import FEATURE_NAMES, features_at  # noqa: E402

ok = True


def fail(msg):
    global ok
    ok = False
    print("FAIL:", msg)


with open("data/history.json") as fh:
    history = json.load(fh)
if isinstance(history, dict):  # tolerate {"history": [...]} style payloads
    history = history.get("history", history.get("rows", []))

dates = sorted({r["date"] for r in history})
syms = sorted({r["symbol"] for r in history})
print("rows", len(history), "dates", len(dates), "symbols", len(syms))

# --- 1. shape / finiteness / warmup on a late origin -------------------------
origin = dates[200]
feats = features_at(history, origin)
observed = {r["symbol"] for r in history if r["date"] <= origin}
if set(feats) != observed:
    fail("symbol set mismatch at origin %s" % origin)
for s, rec in feats.items():
    if set(rec) != set(FEATURE_NAMES):
        fail("feature names mismatch for %s: %s" % (s, sorted(rec)))
        break
    for k, v in rec.items():
        if v is not None and not math.isfinite(float(v)):
            fail("non-finite %s/%s=%r" % (s, k, v))
    for k in ("ret_1", "ret_5", "vol_20", "mom_gap", "dist_ma20", "xs_rank_5"):
        if rec.get(k) is None:
            fail("unexpected None %s/%s at origin %s" % (s, k, origin))
    if rec.get("vol_20") is not None and rec["vol_20"] < 0:
        fail("negative vol_20 %s" % s)
    xr = rec.get("xs_rank_5")
    if xr is not None and not (0.0 <= xr <= 1.0):
        fail("xs_rank_5 out of [0,1] %s=%r" % (s, xr))
print("shape/finite check done at origin", origin)

# --- 2. causality: future rows must not change features ----------------------
for o in (dates[0], dates[1], dates[2], dates[20], dates[199], dates[500]):
    full = features_at(history, o)
    past = [r for r in history if r["date"] <= o]
    prefix = features_at(past, o)
    if full != prefix:
        fail("future rows changed features at origin %s" % o)
    # warmup: no feature values before the documented lookback
    n_past = len({r["date"] for r in past})
    for s, rec in full.items():
        if n_past < 2 and rec["ret_1"] is not None:
            fail("ret_1 available too early %s@%s" % (s, o))
        if n_past < 21 and any(rec[k] is not None
                               for k in ("vol_20", "mom_gap", "dist_ma20", "xs_rank_5")):
            fail("long-lookback feature available at warmup %s@%s" % (s, o))
print("causal-prefix check done")

# --- 3. hand-computed values on a synthetic fixture -------------------------
closes = [100.0 * (1.01 ** i) for i in range(30)]
fixture = [{"symbol": "A", "date": dates[i], "close": closes[i]} for i in range(30)]
got = features_at(fixture, dates[25])["A"]
exp_ret1 = closes[25] / closes[24] - 1
exp_ret5 = closes[25] / closes[20] - 1
if abs(got["ret_1"] - exp_ret1) > 1e-12:
    fail("ret_1 fixture mismatch")
if abs(got["ret_5"] - exp_ret5) > 1e-12:
    fail("ret_5 fixture mismatch")
if abs(got["vol_20"] - math.log(1.01)) > 1e-12:
    fail("vol_20 fixture mismatch %r" % got["vol_20"])
if abs(got["dist_ma20"] - (closes[25] / (sum(closes[6:26]) / 20.0) - 1)) > 1e-12:
    fail("dist_ma20 fixture mismatch")
# short fixture: unavailable features are None, not errors
short = fixture[:3]
gshort = features_at(short, dates[2])["A"]
if gshort["vol_20"] is not None or gshort["xs_rank_5"] is not None:
    fail("short-history fixture should yield None long-lookback features")
if gshort["ret_1"] is None:
    fail("ret_1 should be available with 3 closes")
print("fixture check done")

print("SMOKE_CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
