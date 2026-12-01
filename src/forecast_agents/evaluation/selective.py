"""Abstention signals calibrated on validation and judged on the test.

A signal assigns each forecast a number where higher means less reliable. For a
target coverage c, the threshold is the c-quantile of the signal on validation rows
(per horizon); on the test, rows above it are abstained. Thresholds never see test
data.

Dropping volatile rows lowers anyone's error, including the zero forecast's, so the
headline result is the forecaster's MAE on the kept rows divided by the zero
forecast's MAE on the same kept rows. A useful signal lowers that ratio compared
with keeping every row. A random signal is included as a control.
"""

import numpy as np

from forecast_agents.evaluation.inference import by_horizon


def signal_grid(rows, key):
    """{h: (T, S) array} of a per-row value such as risk."""
    out = {}
    for h, (origins, symbols, _, _) in by_horizon(rows).items():
        cells = {(r["origin"], r["symbol"]): r[key] for r in rows if r["horizon"] == h}
        out[h] = np.array([[cells[(o, s)] for s in symbols] for o in origins])
    return out


def disagreement(rows_by_model):
    """{h: (T, S)} standard deviation of the models' predictions for each row."""
    grids = [by_horizon(rows) for rows in rows_by_model]
    return {h: np.std(np.stack([g[h][2] for g in grids]), axis=0) for h in grids[0]}


def within_origin_rank(grid):
    """{h: (T, S)} each row's percentile among that origin's stocks (0 = most reliable).

    Absolute signal levels move with the market regime, so a threshold set on a calm
    validation period means something different in a turbulent test period. Ranking
    within each day keeps the target coverage meaningful across regimes."""
    out = {}
    for h, values in grid.items():
        order = values.argsort(axis=1, kind="stable").argsort(axis=1, kind="stable")
        out[h] = order / max(values.shape[1] - 1, 1)
    return out


def random_signal(rows, seed=7652):
    rng = np.random.default_rng(seed)
    return {h: rng.random(grid[2].shape) for h, grid in sorted(by_horizon(rows).items())}


def evaluate_signal(validation_rows, test_rows, validation_signal, test_signal, coverages,
                    thresholds=None):
    """Per horizon and target coverage: achieved test coverage and kept-row errors."""
    validation, test = by_horizon(validation_rows), by_horizon(test_rows)
    result = {}
    for h in sorted(test):
        _, _, prediction, target = test[h]
        error = np.abs(prediction - target)
        zero_error = np.abs(target)
        full = error.mean() / zero_error.mean()
        entries = []
        for coverage in coverages:
            threshold = float(np.quantile(validation_signal[h], coverage))
            keep = test_signal[h] <= threshold
            kept = keep.sum()
            entry = {"target_coverage": coverage, "threshold": threshold,
                     "test_coverage": float(keep.mean()),
                     "kept_mae": float(error[keep].mean()) if kept else None,
                     "kept_zero_mae": float(zero_error[keep].mean()) if kept else None,
                     "kept_relative_mae": float(error[keep].mean() / zero_error[keep].mean()) if kept else None,
                     "all_rows_relative_mae": float(full)}
            if thresholds:
                entry["kept_catastrophic_rate"] = float((error[keep] > thresholds[h]).mean()) if kept else None
                entry["all_rows_catastrophic_rate"] = float((error > thresholds[h]).mean())
            entries.append(entry)
        # Area under the relative risk-coverage curve, ordering rows by the signal (lower is better).
        order = np.argsort(test_signal[h].reshape(-1), kind="stable")
        e, z = error.reshape(-1)[order], zero_error.reshape(-1)[order]
        steps = np.linspace(0.05, 1.0, 20)
        cut = [max(1, int(round(s * len(e)))) for s in steps]
        curve = [float(e[:n].mean() / z[:n].mean()) for n in cut]
        result[str(h)] = {"coverages": entries, "relative_risk_coverage": dict(zip(map(float, steps), curve)),
                          "area_under_relative_curve": float(np.mean(curve))}
    return result
