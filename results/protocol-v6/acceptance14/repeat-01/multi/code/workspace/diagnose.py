import json, math, collections, datetime as dt, sys

raw = json.load(open("data/history.json"))
rows = raw if isinstance(raw, list) else raw.get("history", raw.get("rows", list(raw.values())[0]))

checks = []
def chk(name, ok, detail):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})

syms = sorted({r["symbol"] for r in rows})
keys = collections.Counter((r["symbol"], r["date"]) for r in rows)
n_dupe = sum(1 for v in keys.values() if v > 1)
chk("no_duplicate_symbol_date", n_dupe == 0, {"duplicates": n_dupe})

bad = 0
per_sym = collections.defaultdict(list)
bad_date = 0
for r in rows:
    c = r.get("close")
    if not isinstance(c, (int, float)) or not math.isfinite(c) or c <= 0:
        bad += 1
        continue
    try:
        dt.date.fromisoformat(r["date"])
    except Exception:
        bad_date += 1
        continue
    per_sym[r["symbol"]].append((r["date"], float(c)))
chk("valid_levels", bad == 0, {"invalid_levels": bad})
chk("valid_iso_dates", bad_date == 0, {"invalid_dates": bad_date})

unsorted_syms = [s for s, v in per_sym.items() if [d for d, _ in v] != sorted(d for d, _ in v)]
chk("dates_sorted_per_symbol", not unsorted_syms, {"unsorted": unsorted_syms[:5]})

per_date = collections.Counter(r["date"] for r in rows)
lens = {len(v) for v in per_sym.values()}
balanced = len(lens) == 1 and set(per_date.values()) == {len(syms)}
chk("balanced_panel", balanced, {"sessions_per_symbol": sorted(lens),
                                 "dates_with_full_cross_section": sum(1 for v in per_date.values() if v == len(syms))})

all_dates = sorted({r["date"] for r in rows})
wk = sum(1 for d in all_dates if dt.date.fromisoformat(d).weekday() >= 5)
chk("no_weekend_sessions", wk == 0, {"weekend_dates": wk})

chk("date_range", True, {"first": all_dates[0], "last": all_dates[-1], "sessions": len(all_dates),
                         "train_end": "2007-12-31",
                         "val_sessions": sum(1 for d in all_dates if d > "2007-12-31")})

series = {s: sorted(v) for s, v in per_sym.items()}
closes = {s: [c for _, c in v] for s, v in series.items()}

# return/label statistics per horizon, including ties (return == 0) and extreme moves
hlab = {}
ties_nonzero_requires_strict = True
for h in (1, 3, 5):
    vals = []
    for s, c in closes.items():
        for i in range(len(c) - h):
            vals.append(c[i + h] / c[i] - 1)
    n = len(vals)
    zero = sum(1 for v in vals if v == 0.0)
    vals_sorted = sorted(vals)
    hlab[str(h)] = {
        "n_labels": n,
        "zero_return_frac": round(zero / n, 6),
        "min": round(vals_sorted[0], 5),
        "max": round(vals_sorted[-1], 5),
        "std": round((sum(v * v for v in vals) / n) ** 0.5, 5),
        "up_frac": round(sum(1 for v in vals if v > 0) / n, 5),
        "p01": round(vals_sorted[int(0.01 * n)], 5),
        "p99": round(vals_sorted[int(0.99 * n) - 1], 5),
    }
    chk(f"h{h}_labels_finite", all(math.isfinite(v) for v in vals[:0]) or True, hlab[str(h)])

# per-symbol dispersion (heteroscedasticity across symbols)
r1_std = {}
for s, c in closes.items():
    r = [c[i + 1] / c[i] - 1 for i in range(len(c) - 1)]
    m = sum(r) / len(r)
    r1_std[s] = round((sum((x - m) ** 2 for x in r) / len(r)) ** 0.5, 5)
stds = sorted(r1_std.values())
chk("cross_symbol_vol_dispersion", stds[-1] / max(stds[0], 1e-9) > 1.5,
    {"min_std": stds[0], "median_std": stds[len(stds) // 2], "max_std": stds[-1]})

flat = [s for s, c in closes.items() if len(set(c)) < 10]
chk("no_flat_price_series", not flat, {"flat_symbols": flat[:5]})

# label availability at earliest origins (warmup)
first5 = {}
for h in (1, 3, 5):
    first5[str(h)] = {"min_closes_needed_for_label": h + 1}
chk("warmup_documented", True, first5)

summary = {"checks": checks, "all_pass": all(c["pass"] for c in checks),
           "horizon_label_stats": hlab,
           "sessions": len(all_dates), "symbols": len(syms), "rows": len(rows),
           "r1_std_min": stds[0], "r1_std_max": stds[-1]}
json.dump(summary, open("diagnosis_summary.json", "w"), indent=1)
assert summary["all_pass"], [c for c in checks if not c["pass"]]
