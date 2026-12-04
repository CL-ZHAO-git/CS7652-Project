import json, math, statistics
from collections import Counter, defaultdict
from datetime import date

H = json.load(open("data/history.json"))
rows = H if isinstance(H, list) else H.get("rows", H)

sym_counts = Counter(); dup = Counter(); bad = []; dates_all = set()
per_sym = defaultdict(list)
for r in rows:
    s, d, c = r["symbol"], r["date"], r["close"]
    sym_counts[s] += 1; dates_all.add(d); dup[(s, d)] += 1
    per_sym[s].append((d, float(c)))
    try:
        cf = float(c)
        if not math.isfinite(cf) or cf <= 0:
            bad.append((s, d, c))
    except Exception:
        bad.append((s, d, c))

ds = sorted(dates_all)
full = len(sym_counts) * len(ds)
unordered = [s for s, v in per_sym.items() if [x[0] for x in v] != sorted(x[0] for x in v)]

allret = []; by_date = defaultdict(dict)
for s, v in per_sym.items():
    v.sort()
    cl = [x[1] for x in v]
    allret.extend(cl[i] / cl[i - 1] - 1 for i in range(1, len(cl)))
    for d, c in v:
        by_date[d][s] = c

xs = []
for i in range(1, len(ds)):
    prev, cur = by_date[ds[i - 1]], by_date[ds[i]]
    rs = [cur[s] / prev[s] - 1 for s in cur if s in prev]
    if len(rs) > 1:
        xs.append(statistics.pstdev(rs))

gaps = [(a, b, (date(*map(int, b.split('-'))) - date(*map(int, a.split('-'))) ).days)
        for a, b in zip(ds, ds[1:])
        if (date(*map(int, b.split('-'))) - date(*map(int, a.split('-')))).days > 10]

# return autocorrelation (pooled, lag1) and vol clustering stat
m = statistics.fmean(allret); v = statistics.pvariance(allret)
ac1 = statistics.fmean([(allret[i] - m) * (allret[i - 1] - m) for i in range(1, len(allret))]) / v
lag5 = statistics.fmean([(allret[i] - m) * (allret[i - 5] - m) for i in range(5, len(allret))]) / v

# per-symbol annualized vol spread
vols = {}
for s, vv in per_sym.items():
    cl = [x[1] for x in sorted(vv)]
    rt = [cl[i] / cl[i - 1] - 1 for i in range(1, len(cl))]
    vols[s] = round(statistics.pstdev(rt) * math.sqrt(252), 3)

# label counts for horizons
lab = {}
for h in (1, 3, 5):
    ntr = nva = 0; pos = 0; tot = 0; zeros = 0
    for s, vv in per_sym.items():
        cl = [x[1] for x in sorted(vv)]
        dl = [x[0] for x in sorted(vv)]
        for i in range(len(cl) - h):
            r = cl[i + h] / cl[i] - 1
            if dl[i] <= "2007-12-31" and dl[i + h] <= "2007-12-31": ntr += 1
            elif dl[i] >= "2008-01-02" and dl[i + h] <= "2011-12-30": nva += 1
            tot += 1; pos += (r > 0); zeros += (r == 0)
    lab[str(h)] = {"train_labels": ntr, "val_labels": nva, "frac_up": round(pos / tot, 4), "frac_exact_zero": round(zeros / tot, 4)}

print(json.dumps({
    "rows": len(rows), "stocks": len(sym_counts), "sessions": len(ds),
    "rows_per_symbol_min_max": [min(sym_counts.values()), max(sym_counts.values())],
    "duplicates": sum(1 for x in dup.values() if x > 1), "invalid_levels": len(bad),
    "missing_cells_vs_balanced": full - len(rows), "unordered_symbols": len(unordered),
    "first_last": [ds[0], ds[-1]],
    "gaps_gt10d": gaps,
    "ret_mean_std": [round(m, 6), round(statistics.pstdev(allret), 6)],
    "frac_zero_ret": round(sum(1 for x in allret if x == 0) / len(allret), 4),
    "frac_abs_ret_gt_0.25": round(sum(1 for x in allret if abs(x) > .25) / len(allret), 5),
    "ac1": round(ac1, 4), "ac5": round(lag5, 4),
    "xs_dispersion_mean": round(statistics.fmean(xs), 5),
    "ann_vol_min_max": [min(vols.values()), max(vols.values())],
    "sessions_per_year": dict(sorted(Counter(d[:4] for d in ds).items())),
    "train_sessions": sum(1 for d in ds if d <= "2007-12-31"),
    "val_sessions": sum(1 for d in ds if "2008-01-02" <= d <= "2011-12-30"),
    "labels": lab,
}, indent=1))
