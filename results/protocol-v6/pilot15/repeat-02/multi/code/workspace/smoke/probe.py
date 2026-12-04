"""Minimal probe: does features.py import and run at all?"""
import sys
print("start")
sys.path.insert(0, "solution")
try:
    from features import features_at
    print("imported")
except Exception as e:
    print("IMPORT_ERROR", type(e).__name__, repr(e)[:300])
    raise
try:
    out = features_at([], "2010-01-01")
    print("empty ok", out)
except Exception as e:
    print("EMPTY_ERROR", type(e).__name__, repr(e)[:300])
    raise
try:
    out = features_at([{"symbol": "A", "date": "2010-01-04", "close": 10.0}], "2010-01-04")
    print("single ok", out)
except Exception as e:
    print("SINGLE_ERROR", type(e).__name__, repr(e)[:300])
    raise
try:
    feats = features_at([{"symbol": "A", "date": "2010-01-04", "close": 10.0},
                         {"symbol": "B", "date": "2010-01-04", "close": 20.0}], "2010-01-04")
    print("two ok", feats)
except Exception as e:
    print("TWO_ERROR", type(e).__name__, repr(e)[:300])
    raise
