import json
h = json.load(open("data/history.json"))
dates = sorted({r["date"] for r in h})
syms = sorted({r["symbol"] for r in h})
by = {}
for r in h:
    by.setdefault(r["symbol"], {})[r["date"]] = r["close"]
out = {"n_rows": len(h), "n_syms": len(syms), "n_dates": len(dates),
       "first": dates[0], "last": dates[-1], "sample_sym": syms[0]}
# check first few closes of one symbol
c = [by[syms[0]][d] for d in dates[:5]]
out["first_closes"] = c
# crude autocorr of pooled daily returns at lag 1..5
import math
lag = {}
for s in syms:
    cl = [by[s][d] for d in dates]
    rets = [cl[i]/cl[i-1]-1 for i in range(1, len(cl))]
    for L in range(1, 6):
        a = rets[:-L]; b = rets[L:]
        ma = sum(a)/len(a); mb = sum(b)/len(b)
        cov = sum((x-ma)*(y-mb) for x, y in zip(a, b))/len(a)
        va = sum((x-ma)**2 for x in a)/len(a)
        vb = sum((y-mb)**2 for y in b)/len(b)
        lag.setdefault(L, []).append(cov/math.sqrt(va*vb))
out["pooled_lag_autocorr"] = {L: round(sum(v)/len(v), 4) for L, v in lag.items()}
json.dump(out, open("probe_out.json", "w"), indent=1)
print("ok")
