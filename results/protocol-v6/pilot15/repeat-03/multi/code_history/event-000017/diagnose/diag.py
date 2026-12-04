import json, math
from collections import Counter, defaultdict

H = json.load(open("data/history.json"))
rows = H if isinstance(H, list) else H.get("rows", H)
out = {}
out["n_rows"] = len(rows)
out["keys"] = sorted(rows[0].keys())

sym_counts = Counter(); sym_dates = defaultdict(set)
dup = Counter(); bad = []; dates_all = set()
for r in rows:
    s, d, c = r["symbol"], r["date"], r["close"]
    sym_counts[s] += 1
    k = (s, d)
    dup[k] += 1
    dates_all.add(d)
    try:
        cf = float(c)
        if not math.isfinite(cf) or cf <= 0:
            bad.append((s, d, c))
    except Exception:
        bad.append((s, d, c))

out["n_symbols"] = len(sym_counts)
out["rows_per_symbol"] = {"min": min(sym_counts.values()), "max": max(sym_counts.values())}
out["n_sessions"] = len(dates_all)
out["duplicate_keys"] = sum(1 for v in dup.values() if v > 1)
out["invalid_levels"] = len(bad)
out["bad_examples"] = bad[:3]

# panel completeness: every symbol has every session?
full = len(sym_counts) * len(dates_all)
out["expected_rows_balanced"] = full
out["missing_cells"] = full - len(rows)

# date ordering per symbol & ISO format
bad_dates = sorted({r["date"] for r in rows if len(r["date"]) != 10 or r["date"][4] != "-"})[:3]
out["bad_date_formats"] = bad_dates
per_sym = defaultdict(list)
for r in rows:
    per_sym[r["symbol"]].append(r["date"])
unordered = [s for s, ds in per_sym.items() if ds != sorted(ds)]
out["symbols_unordered_input"] = unordered[:5]
out["n_symbols_unordered"] = len(unordered)

# trading calendar gaps
ds = sorted(dates_all)
out["first_date"], out["last_date"] = ds[0], ds[-1]
gaps = []
for a, b in zip(ds, ds[1:]):
    from datetime import date
    ya, ma, da = map(int, a.split("-")); yb, mb, db = map(int, b.split("-"))
    delta = (date(yb, mb, db) - date(ya, ma, da)).days
    if delta > 10:
        gaps.append((a, b, delta))
out["large_calendar_gaps"] = gaps[:5]

# returns stats per symbol and pooled; jump / stale checks
import statistics
allret = []
zero_run = Counter(); last_zero = {}
for s, ds_ in per_sym.items():
    rs = [r for r in rows if r["symbol"] == s]
    cl = [float(x["close"]) for x in rs]
    rt = [cl[i] / cl[i - 1] - 1 for i in range(1, len(cl))]
    allret.extend(rt)
out["pooled_ret_stats"] = {
    "n": len(allret),
    "mean": round(statistics.fmean(allret), 6),
    "std": round(statistics.pstdev(allret), 6),
    "min": round(min(allret), 6),
    "max": round(max(allret), 6),
    "frac_zero": round(sum(1 for x in allret if x == 0) / len(allret), 4),
    "frac_abs_gt_0.25": round(sum(1 for x in allret if abs(x) > 0.25) / len(allret), 5),
}
out["extreme_ret_examples"] = sorted(allret, key=abs, reverse=True)[:3]

# split dates: count sessions per year, and check cross-symbol same-day return dispersion
by_date = defaultdict(dict)
for r in rows:
    by_date[r["date"]][r["symbol"]] = float(r["close"])
sess = sorted(by_date)
xs = []
for i in range(1, len(sess)):
    prev, cur = by_date[sess[i - 1]], by_date[sess[i]]
    rs = [cur[s] / prev[s] - 1 for s in cur if s in prev]
    if len(rs) > 1:
        xs.append(statistics.pstdev(rs))
out["cross_sectional_dispersion_mean"] = round(statistics.fmean(xs), 5)

yr = Counter(d[:4] for d in sess)
out["sessions_per_year"] = dict(sorted(yr.items()))
out["train_sessions"] = sum(1 for d in sess if d <= "2007-12-31")
out["val_sessions"] = sum(1 for d in sess if "2008-01-01" <= d <= "2011-12-30")

print(json.dumps(out, indent=1))
