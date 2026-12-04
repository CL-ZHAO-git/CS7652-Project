"""Compact smoke check for solution/features.py:features_at.

Checks:
 1. shape: dict of symbols -> dict with identical feature names
 2. numeric values are finite or None; None only during documented warmup
 3. causal-prefix consistency: appending future rows must not change output
 4. truncating history before a short-window feature's lookback yields None
"""

import json
import math
import sys

sys.path.insert(0, "solution")
from features import FEATURE_NAMES, features_at  # noqa: E402

LOOKBACK = {"ret_1": 1, "ret_5": 5, "ret_20": 20, "vol_20": 20, "ma_gap_20": 19}


def load():
    with open("data/history.json") as fh:
        return json.load(fh)


def main():
    hist = load()
    ok = True

    # --- shape & finiteness at a mid-sample origin -------------------------
    origin = "2009-06-01"
    base = features_at(hist, origin)
    assert isinstance(base, dict) and base, "empty feature dict"
    name_sets = {tuple(sorted(v)) for v in base.values()}
    if len(name_sets) != 1 or list(name_sets)[0] != tuple(sorted(FEATURE_NAMES)):
        raise AssertionError(f"inconsistent feature names: {name_sets}")
    n_vals = 0
    n_none = 0
    for sym, feats in base.items():
        for name, val in feats.items():
            if val is None:
                n_none += 1
            else:
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise AssertionError(f"non-finite {sym}.{name}={val!r}")
                n_vals += 1
    print(f"[shape] {len(base)} symbols, consistent names, finite={n_vals} none={n_none}")
    for name in FEATURE_NAMES:
        missing = [s for s, f in base.items() if f[name] is None]
        if missing:
            raise AssertionError(f"unexpected warmup None for {name}: {missing[:3]}")
    print("[finiteness] no None at mature origin 2009-06-01 (all lookbacks available)")

    # --- causal-prefix consistency ----------------------------------------
    cutoff = "2009-06-01"
    prefix = [r for r in hist if str(r["date"])[:10] <= cutoff]
    # prefix-derived output vs. full-history output (future rows ignored)
    assert features_at(prefix, origin) == base, "prefix vs full-history mismatch"

    # rebuild with future rows replaced by adversarial values
    future = [r for r in hist if str(r["date"])[:10] > cutoff]
    poisoned = prefix + [
        {"symbol": r["symbol"], "date": r["date"], "close": r["close"] * 7.3} for r in future
    ]
    assert features_at(poisoned, origin) == base, "future perturbation leaked into features"
    shuffled = list(reversed(hist))
    assert features_at(shuffled, origin) == base, "row order dependence detected"
    print(f"[causality] prefix rows={len(prefix)} future rows={len(future)}: identical output")

    # --- warmup nulls ------------------------------------------------------
    # Take a symbol's first 3 closes as a tiny history.
    sym = sorted({r["symbol"] for r in hist})[0]
    rows = sorted((r for r in hist if r["symbol"] == sym), key=lambda r: r["date"])
    for k in (1, 3, 6, 21):
        small = rows[:k]
        out = features_at(small, small[-1]["date"])[sym]
        for name, lb in LOOKBACK.items():
            need = lb + 1 if name != "ma_gap_20" else 20
            if k < need and out[name] is not None:
                raise AssertionError(f"{name} non-null with only {k} closes")
            if k >= need and out[name] is None:
                raise AssertionError(f"{name} null with {k} closes (needs {need})")
    print("[warmup] None exactly when lookback unmet (k=1,3,6,21)")

    # --- origin before any data -------------------------------------------
    empty = features_at(hist, "2004-01-01")
    assert empty == {}, "features before first date should be empty"
    print("[edge] origin before first session -> empty dict")
    print("SMOKE CHECK PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
