"""Uncertainty for comparisons of two forecasters on identical rows.

Stock forecasts made on the same day are not independent replications, and 3- and
5-session returns overlap across consecutive origins. So every comparison first
averages the loss difference over stocks within each origin, giving one value per
day, and then accounts for serial dependence across days with:

- a circular moving-block bootstrap over origins (blocks at least as long as the
  horizon), for confidence intervals; and
- a Diebold-Mariano test with Newey-West (HAC) variance, for a p-value.

Catastrophic errors use thresholds fixed from development labels only: the 99th
percentile of absolute h-session returns at origins through validation_end.
"""

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

CATASTROPHIC_QUANTILE = 0.99


def load_rows(path):
    """Rows with origin, symbol, horizon, prediction and target, from a baseline
    predictions file (.csv.gz) or an evaluator report (test_report.json)."""
    path = Path(path)
    if path.name.endswith(".csv.gz"):
        with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return [{"origin": r["origin"], "symbol": r["symbol"], "horizon": int(r["horizon"]),
             "prediction": float(r["prediction"]), "target": float(r["target"]),
             **({"risk": float(r["risk"])} if r.get("risk") not in (None, "") else {}),
             **({"prob_up": float(r["prob_up"])} if r.get("prob_up") not in (None, "") else {})}
            for r in rows]


def by_horizon(rows):
    """{h: (origins, symbols, prediction (T,S), target (T,S))} with a full origin x symbol grid."""
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["horizon"]][(row["origin"], row["symbol"])] = row
    out = {}
    for h, cells in grouped.items():
        origins = sorted({o for o, _ in cells})
        symbols = sorted({s for _, s in cells})
        if len(cells) != len(origins) * len(symbols):
            raise ValueError(f"Horizon {h}: rows do not form a complete origin x stock grid")
        grid = lambda key: np.array([[cells[(o, s)][key] for s in symbols] for o in origins])
        out[h] = (origins, symbols, grid("prediction"), grid("target"))
    return out


def aligned(rows_a, rows_b):
    """Per-horizon (predictions_a, predictions_b, target) on identical rows, or an error."""
    a, b = by_horizon(rows_a), by_horizon(rows_b)
    if set(a) != set(b):
        raise ValueError("The two forecasters cover different horizons")
    out = {}
    for h in sorted(a):
        if a[h][0] != b[h][0] or a[h][1] != b[h][1]:
            raise ValueError(f"Horizon {h}: the forecasters were scored on different origins or stocks")
        if not np.array_equal(a[h][3], b[h][3]):
            raise ValueError(f"Horizon {h}: targets differ, so the rows are not identical")
        out[h] = (a[h][2], b[h][2], a[h][3])
    return out


def newey_west_variance(series, lags):
    x = series - series.mean()
    n = len(x)
    variance = x @ x / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        variance += 2 * weight * (x[lag:] @ x[:-lag]) / n
    return variance


def diebold_mariano(differential, horizon):
    """Two-sided DM test of a zero mean loss differential, with HAC variance."""
    n = len(differential)
    lags = max(horizon - 1, int(math.floor(4 * (n / 100) ** (2 / 9))))
    variance = newey_west_variance(differential, lags)
    if variance <= 0:
        return {"statistic": None, "p_value": None, "lags": lags}
    statistic = differential.mean() / math.sqrt(variance / n)
    return {"statistic": statistic, "p_value": math.erfc(abs(statistic) / math.sqrt(2)), "lags": lags}


def block_bootstrap(per_origin, statistic, horizon, draws=2000, seed=7652):
    """Percentile 95% interval of statistic(resampled per-origin arrays), circular blocks."""
    n = len(per_origin[0])
    block = max(horizon, int(math.ceil(n ** (1 / 3))))
    rng = np.random.default_rng(seed)
    starts_per_draw = int(math.ceil(n / block))
    offsets = np.arange(block)
    values = np.empty(draws)
    for draw in range(draws):
        starts = rng.integers(0, n, starts_per_draw)
        index = ((starts[:, None] + offsets[None, :]) % n).reshape(-1)[:n]
        values[draw] = statistic(*(array[index] for array in per_origin))
    low, high = np.percentile(values, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "block_length": block, "draws": draws}


def compare(rows_a, rows_b, draws=2000, seed=7652, thresholds=None):
    """Per-horizon comparison of forecaster A against B (negative differences favour A)."""
    result = {}
    for h, (pred_a, pred_b, target) in aligned(rows_a, rows_b).items():
        abs_a, abs_b = np.abs(pred_a - target), np.abs(pred_b - target)
        sq_a, sq_b = (pred_a - target) ** 2, (pred_b - target) ** 2
        mae_a, mae_b = abs_a.mean(axis=1), abs_b.mean(axis=1)  # one value per origin
        relative = lambda x, y: x.sum() / y.sum() - 1
        entry = {
            "origins": int(abs_a.shape[0]), "stocks": int(abs_a.shape[1]),
            "mae_a": float(abs_a.mean()), "mae_b": float(abs_b.mean()),
            "relative_mae_difference": float(relative(mae_a, mae_b)),
            "relative_mae_ci95": block_bootstrap((mae_a, mae_b), relative, h, draws, seed),
            "mae_dm_test": diebold_mariano(mae_a - mae_b, h),
            "mse_a": float(sq_a.mean()), "mse_b": float(sq_b.mean()),
            "mse_dm_test": diebold_mariano(sq_a.mean(axis=1) - sq_b.mean(axis=1), h),
        }
        if thresholds:
            limit = thresholds[h]
            cat_a, cat_b = (abs_a > limit).mean(axis=1), (abs_b > limit).mean(axis=1)
            entry.update(catastrophic_threshold=limit, catastrophic_rate_a=float(cat_a.mean()),
                         catastrophic_rate_b=float(cat_b.mean()),
                         catastrophic_difference_ci95=block_bootstrap(
                             (cat_a, cat_b), lambda x, y: x.mean() - y.mean(), h, draws, seed))
        result[str(h)] = entry
    return result


def catastrophic_thresholds(panel, task, quantile=CATASTROPHIC_QUANTILE):
    """Per-horizon 99th percentile of |h-session return| over development origins only."""
    thresholds = {}
    dates = [d for d in panel.dates if d <= task.validation_end]
    for h in task.horizons:
        values = [abs(panel.label(s, d, h, task.validation_end))
                  for i, d in enumerate(dates[:len(dates) - h]) for s in panel.symbols]
        thresholds[h] = float(np.quantile(values, quantile))
    return thresholds
