import json, math, collections

rows = json.load(open("data/history.json"))
if isinstance(rows, dict):
    rows = rows.get("history", rows.get("rows", list(rows.values())[0]))

res = {}
res["n_rows"] = len(rows)
res["fields_superset"] = sorted({k for r in rows[:50] for k in r})

syms = sorted({r["symbol"] for r in rows})
res["n_symbols"] = len(syms)
res["symbols"] = syms

# duplicate keys / duplicate (symbol,date)
keys = collections.Counter((r["symbol"], r["date"]) for r in rows)
res["duplicate_symbol_date"] = sum(1 for v in keys.values() if v > 1)

# invalid dates / levels / nonfinite
bad = 0
dates_by_sym = collections.defaultdict(list)
for r in rows:
    c = r.get("close")
    if c is None or not isinstance(c, (int, float)) or not math.isfinite(c) or c <= 0:
        bad += 1
    else:
        dates_by_sym[r["symbol"]].append((r["date"], float(c)))
res["invalid_levels"] = bad

# date ordering & gaps per symbol
unsorted_syms, gap_syms = [], []
all_dates = set()
for s, lst in dates_by_sym.items():
    ds = [d for d, _ in lst]
    all_dates.update(ds)
    if ds != sorted(ds):
        unsorted_syms.append(s)
    if len(set(ds)) != len(ds):
        gap_syms.append(s)
res["unsorted_symbols"] = unsorted_syms
res["dup_date_in_symbol"] = gap_syms

# panel balance
per_date = collections.Counter(d for d, _ in [(r["date"], 0) for r in rows])
lens = {len(v) for v in dates_by_sym.values()}
res["sessions_per_symbol"] = sorted(lens)
res["panel_balanced"] = len(lens) == 1 and max(per_date.values()) == len(syms) and min(per_date.values()) == len(syms)

res["first_date"] = min(all_dates)
res["last_date"] = max(all_dates)
res["n_sessions"] = len(all_dates)

# trading calendar sanity: no weekend dates
import datetime as dt
wk = sum(1 for d in all_dates if dt.date.fromisoformat(d).weekday() >= 5)
res["weekend_dates"] = wk

# per-symbol return stats at h=1
series = {s: [c for _, c in sorted(v)] for s, v in dates_by_sym.items()}
r1stats = []
for s, c in series.items():
    r = [c[i+1]/c[i]-1 for i in range(len(c)-1)]
    r1stats.append((s, sum(r)/len(r), min(r), max(r)))
res["daily_return_zero_frac"] = round(sum(1 for s in series for i in range(len(series[s])-1)
                                         if series[s][i+1] == series[s][i]) /
                                     sum(len(v)-1 for v in series.values()), 4)
res["flat_price_symbols"] = [s for s, c in series.items() if len(set(c)) < 5]

# horizon label distribution: fraction of zero returns (direction ties) and NaN-free-ness
hor = [1, 3, 5]
hlab = {}
for h in hor:
    n = zero = 0
    mn, mx = 0.0, 0.0
    for s, c in series.items():
        for i in range(len(c)-h):
            v = c[i+h]/c[i]-1
            n += 1
            if v == 0: zero += 1
            mn = min(mn, v); mx = max(mx, v)
    hlab[str(h)] = {"n": n, "zero_frac": round(zero/n, 5), "min": round(mn, 5), "max": round(mx, 5)}
res["horizon_labels"] = hlab

# train/val split availability (origins per fold have enough prior closes)
val_dates = sorted(d for d in all_dates if d > "2007-12-31")
res["val_sessions"] = len(val_dates)

# close-level scale per symbol (heteroscedastic?)
res["close_range_sample"] = {s: (round(min(series[s]), 2), round(max(series[s]), 2)) for s in syms[:5]}

print(json.dumps(res, indent=1, default=str)[:6000])
