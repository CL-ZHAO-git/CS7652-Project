import json
h = json.load(open("data/history.json"))
print(type(h), len(h))
print(h[0])
print(h[-1])
dates = sorted({r["date"] for r in h})
print(len(dates), dates[0], dates[-1])
syms = sorted({r["symbol"] for r in h})
print(len(syms), syms[:3])
