"""Compact data-quality / temporal-structure diagnosis for development data."""
import json
import math
import statistics as st

with open("data/history.json") as f:
    hist = json.load(f)

report = {}
report["n_rows"] = len(hist)
report["fields"] = sorted({k for r in hist for k in r})

# schema / key validity
bad_schema = [r for r in hist if not isinstance(r.get("symbol"), str)
              or not isinstance(r.get("date"), str) or not isinstance(r.get("close"), (int, float))]
report["rows_bad_schema"] = len(bad_schema)

# duplicates
keys = [(r["symbol"], r["date"]) for r in hist]
dup_keys = len(keys) - len(set(keys))
dup_full = len(hist) - len({(r["symbol"], r["date"], r["close"]) for r in hist})
report["duplicate_symbol_date_keys"] = dup_keys
report["duplicate_full_rows"] = dup_full

# invalid levels
nonpos = [r for r in hist if not (isinstance(r["close"], (int, float)) and math.isfinite(r["close"]) and r["close"] > 0)]
report["nonpositive_or_nonfinite_close"] = len(nonpos)

# date parsing and global ordering
import datetime as dt
bad_dates = []
for r in hist:
    try:
        dt.date.fromisoformat(r["date"])
    except Exception:
        bad_dates.append(r["date"])
report["unparseable_dates"] = len(bad_dates)
dates_in_file_order = [r["date"] for r in hist]
report["date_column_non_decreasing_in_file"] = all(a <= b for a, b in zip(dates_in_file_order, dates_in_file_order[1:]))

# per-symbol panel shape
by_sym = {}
for r in hist:
    by_sym.setdefault(r["symbol"], []).append((r["date"], r["close"]))
syms = sorted(by_sym)
report["n_symbols"] = len(syms)
report["symbols"] = syms
sessions_sorted = None
gaps = {}
ordered_ok = True
for s in syms:
    rows = by_sym[s]
    dts = [d for d, _ in rows]
    if any(a >= b for a, b in zip(dts, dts[1:])):
        ordered_ok = False
    if sessions_sorted is None:
        sessions_sorted = dts
    elif sessions_sorted != dts:
        gaps.setdefault(s, "date-set differs from first symbol")
report["all_symbols_strictly_increasing_dates"] = ordered_ok
report["symbols_with_deviant_calendar"] = len(gaps)
lens = {len(v) for v in by_sym.values()}
report["balanced_panel"] = (len(lens) == 1) and not gaps
report["sessions_per_symbol"] = sorted(lens)
report["n_sessions"] = len(sessions_sorted)
report["first_date"], report["last_date"] = sessions_sorted[0], sessions_sorted[-1]

# gaps between consecutive sessions
iso = [dt.date.fromisoformat(d) for d in sessions_sorted]
deltas = [(b - a).days for a, b in zip(iso, iso[1:])]
report["calendar_day_gaps"] = {"min": min(deltas), "max": max(deltas),
                               "gt7_days": sum(1 for x in deltas if x > 7),
                               "le0_days": sum(1 for x in deltas if x <= 0)}

# returns and horizon labels
horizons = [1, 3, 5]
ret_stats = {}
for h in horizons:
    all_r, cls = [], []
    for s in syms:
        c = [x for _, x in by_sym[s]]
        for i in range(len(c) - h):
            r = c[i + h] / c[i] - 1.0
            all_r.append(r)
    n = len(all_r)
    mu = sum(all_r) / n
    sd = st.pstdev(all_r)
    pos = sum(1 for r in all_r if r > 0)
    zero = sum(1 for r in all_r if r == 0)
    ret_stats[f"h{h}"] = {
        "count": n,
        "mean": round(mu, 6),
        "std": round(sd, 6),
        "min": round(min(all_r), 6),
        "max": round(max(all_r), 6),
        "frac_positive": round(pos / n, 4),
        "frac_exactly_zero": round(zero / n, 6),
        "annualized_vol_h_approx": round(sd / math.sqrt(h) * math.sqrt(252), 4),
    }
report["horizon_return_stats_all_dev"] = ret_stats

# regime split: train (<= train_end) vs validation (> train_end)
train_end = "2007-12-31"
val_end = "2011-12-30"
split = {}
for name, lo, hi in (("train", "0000", train_end), ("validation", train_end, val_end)):
    d1 = {}
    for h in horizons:
        rs = []
        for s in syms:
            rows = [(d, c) for d, c in by_sym[s] if lo < d <= hi]
            # only returns fully inside the window
            c = [x for d, x in rows]
            for i in range(len(c) - h):
                rs.append(c[i + h] / c[i] - 1.0)
        if rs:
            mu = sum(rs) / len(rs)
            d1[f"h{h}"] = {"count": len(rs), "mean": round(mu, 6),
                           "std": round(st.pstdev(rs), 6),
                           "frac_positive": round(sum(1 for r in rs if r > 0) / len(rs), 4)}
    split[name] = d1
report["regime_split"] = split

# horizon label maturity at window boundaries
report["label_maturity"] = {
    "train_end": train_end,
    "last_train_label_origin_max_h": sessions_sorted[max(i for i, d in enumerate(sessions_sorted) if d <= train_end) - max(horizons)],
}

with open("diagnosis/diagnosis_report.json", "w") as f:
    json.dump(report, f, indent=1, sort_keys=True)

lines = []
lines.append(f"rows={report['n_rows']} stocks={report['n_symbols']} sessions={report['n_sessions']} "
             f"{report['first_date']}..{report['last_date']} balanced={report['balanced_panel']}")
lines.append(f"schema_bad={report['rows_bad_schema']} dup_keys={report['duplicate_symbol_date_keys']} "
             f"dup_rows={report['duplicate_full_rows']} nonpos={report['nonpositive_or_nonfinite_close']} "
             f"unparseable_dates={report['unparseable_dates']} ordered={report['all_symbols_strictly_increasing_dates']}")
lines.append(f"calendar max_gap={report['calendar_day_gaps']['max']}d gaps>7d={report['calendar_day_gaps']['gt7_days']}")
for h in horizons:
    r = ret_stats[f"h{h}"]
    lines.append(f"h{h}: n={r['count']} mean={r['mean']} std={r['std']} frac_pos={r['frac_positive']} zero={r['frac_exactly_zero']} min={r['min']} max={r['max']}")
for nm, d in split.items():
    lines.append(nm + ": " + " | ".join(f"h{h} mean={v['mean']} std={v['std']} pos={v['frac_positive']}" for h, v in d.items()))
with open("diagnosis/diagnosis_summary.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
