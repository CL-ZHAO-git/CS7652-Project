import json
h = json.load(open("data/history.json"))
assert isinstance(h, list) and isinstance(h[0], dict), type(h)
assert set(h[0].keys()) == {"symbol", "date", "close"}, h[0].keys()
dates = sorted({r["date"] for r in h})
syms = sorted({r["symbol"] for r in h})
assert len(syms) == 30 and len(dates) > 1500
by = {}
for r in h:
    by.setdefault(r["symbol"], {})[r["date"]] = r["close"]
# balanced panel check
for s in syms:
    assert len(by[s]) == len(dates), (s, len(by[s]))
print("ok balanced", len(dates), dates[0], dates[-1])
