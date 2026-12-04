import json, math, os, statistics as st
from collections import defaultdict, Counter

H = json.load(open("data/history.json"))
rows = H if isinstance(H, list) else H.get("rows") or H.get("history")
print("rows", len(rows), "keys", sorted(rows[0].keys()))

# duplicates
keys = Counter((r["symbol"], r["date"]) for r in rows)
dups = sum(1 for k, v in keys.items() if v > 1)
print("duplicate_keys", dups)

# invalid levels
bad = [i for i, r in enumerate(rows) if not isinstance(r["close"], (int, float)) or not math.isfinite(r["close"]) or r["close"] <= 0]
print("invalid_levels", len(bad))
print("date_types", Counter(type(r["date"]).__name__ for r in rows))

by_sym = defaultdict(dict)
for r in rows:
    by_sym[r["symbol"]][r["date"]] = r["close"]

syms = sorted(by_sym)
print("symbols", len(syms), syms[0], syms[-1])
# panel shape: same sessions per symbol
lens = {s: len(by_sym[s]) for s in syms}
print("min_sessions", min(lens.values()), "max_sessions", max(lens.values()))
sets = [set(by_sym[s]) for s in syms]
all_dates = sorted(set().union(*sets))
print("union_dates", len(all_dates), "first", all_dates[0], "last", all_dates[-1])
missing_cells = sum(len(set(all_dates) - sets[i]) for i in range(len(syms)))
print("missing_cells", missing_cells)

# date ordering / monotonic, duplicates per symbol
nonmono = 0
for s in syms:
    ds = list(by_sym[s].keys())
    if ds != sorted(ds):
        nonmono += 1
    if len(ds) != len(set(ds)):
        nonmono += 1
print("symbols_nonmonotonic_or_dupe", nonmono)

# calendar consistency across symbols
date_counts = Counter(r["date"] for r in rows)
odd = [(d, c) for d, c in date_counts.items() if c != len(syms)]
print("dates_with_partial_coverage", len(odd))

# date format check
import re
isin = sum(1 for d in all_dates if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) is None)
print("non_iso_dates", isin)

# returns stats
recent = {}
for s in syms:
    ds = sorted(by_sym[s])
    rets = [by_sym[s][ds[i+1]] / by_sym[s][ds[i]] - 1 for i in range(len(ds)-1)]
    recent[s] = rets

def pooled(k):
    out = []
    for s in syms:
        out.extend(recent[s] if k == 1 else None or [])
    return out

allr = [x for s in syms for x in recent[s]]
print("n_ret", len(allr), "mean %.6f" % st.mean(allr), "std %.6f" % st.pstdev(allr))
print("min %.6f max %.6f" % (min(allr), max(allr)))
neg = sum(1 for x in allr if x < 0); pos = sum(1 for x in allr if x > 0); zer = sum(1 for x in allr if x == 0)
print("ret_sign_counts neg %d zero %d pos %d" % (neg, zer, pos))

# extreme single-day returns (possible bad levels)
ext = [(s, x) for s in syms for x in recent[s] if abs(x) > 0.25]
print("abs_daily_gt_25pct", len(ext))

# horizon stats for 1,3,5
for h in (1, 3, 5):
    hr = []
    up = 0
    for s in syms:
        ds = sorted(by_sym[s])
        for i in range(len(ds)-h):
            r = by_sym[s][ds[i+h]] / by_sym[s][ds[i]] - 1
            hr.append(r)
            up += 1 if r > 0 else 0
    print("h%d n=%d mean=%.6f std=%.6f up_frac=%.4f" % (h, len(hr), st.mean(hr), st.pstdev(hr), up/len(hr)))

# train / validation split sanity
tr = sum(1 for r in rows if r["date"] <= "2007-12-31")
va = sum(1 for r in rows if "2007-12-31" < r["date"] <= "2011-12-30")
print("rows_train", tr, "rows_validation", va, "rows_after_val", len(rows) - tr - va)

# cross-sectional dispersion per date (mean abs deviation of daily return)
disp = []
for d in all_dates[1:]:
    vals = []
    for s in syms:
        ds = sorted(by_sym[s])
        # build return using previous date present
    # simpler: use previous union date
prev = all_dates[all_dates.index(d)-1]
vals = [by_sym[s][d]/by_sym[s][prev]-1 for s in syms if d in by_sym[s] and prev in by_sym[s]]
if vals:
    disp.append(st.pstdev(vals))
print("xs_disp median %.5f mean %.5f" % (st.median(disp), st.mean(disp)))
print("OK")
