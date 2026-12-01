"""Score baseline configurations on the agents' walk-forward rows and select among them.

Scoring reuses the evaluator's blocks, labels, score() and report format, so every
baseline is judged on exactly the rows an agent submission would be. Baselines are
fixed, trusted code, so they run in-process instead of in per-origin sandboxes;
causality comes from passing arrays truncated at each fit cutoff and origin.

Selection uses validation scores only. The oracle is chosen on test scores after
the fact and is a reference, never a usable method. Model-selection regret is a
selector's test score minus the oracle's.
"""

import csv
import gzip
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from forecast_agents.baselines import models
from forecast_agents.baselines.features import LOOKBACK
from forecast_agents.baselines.models import Config
from forecast_agents.evaluation.evaluator import _report, summary_metrics, validate_predictions

FIXED = Config.make("ridge", alpha=100.0)  # chosen a priori, never tuned
DEFAULTS = (Config.make("mean", window=0), FIXED, Config.make("ar", lags=5, alpha=1.0),
            Config.make("hgb", max_iter=100, learning_rate=0.05, max_depth=3),
            Config.make("rf", n_estimators=100, max_depth=6, min_samples_leaf=200),
            Config.make("lgbm", n_estimators=200, learning_rate=0.03, num_leaves=15))
GRID = (
    *(Config.make("mean", window=w) for w in (0, 250, 60)),
    *(Config.make("ridge", alpha=a) for a in (1.0, 10.0, 100.0, 1000.0, 10000.0)),
    *(Config.make("ar", lags=p, alpha=a) for p in (1, 5, 20) for a in (1.0, 100.0)),
    *(Config.make("hgb", max_iter=100, learning_rate=r, max_depth=d) for d in (2, 4) for r in (0.03, 0.1)),
    *(Config.make("rf", n_estimators=100, max_depth=d, min_samples_leaf=n) for d in (4, 8) for n in (100, 500)),
    *(Config.make("lgbm", n_estimators=200, learning_rate=r, num_leaves=n) for n in (7, 31) for r in (0.02, 0.1)),
)
ZERO = Config.make("zero")


def random_configs(count, seed, families=None):
    """Random search over continuous ranges of the same families (family chosen uniformly)."""
    rng = random.Random(seed)
    log = lambda low, high: 10 ** rng.uniform(math.log10(low), math.log10(high))
    makers = {
        "mean": lambda: Config.make("mean", window=rng.choice([0, rng.randint(20, 500)])),
        "ridge": lambda: Config.make("ridge", alpha=round(log(0.1, 1e5), 4)),
        "ar": lambda: Config.make("ar", lags=rng.randint(1, 20), alpha=round(log(0.1, 1e3), 4)),
        "hgb": lambda: Config.make("hgb", max_iter=rng.randint(50, 300), learning_rate=round(log(0.01, 0.3), 4),
                                   max_depth=rng.randint(2, 6)),
        "rf": lambda: Config.make("rf", n_estimators=100, max_depth=rng.randint(3, 10),
                                  min_samples_leaf=rng.randint(50, 1000)),
        "lgbm": lambda: Config.make("lgbm", n_estimators=rng.randint(50, 400),
                                    learning_rate=round(log(0.01, 0.3), 4), num_leaves=rng.randint(4, 63)),
    }
    allowed = sorted(f for f in makers if not families or f in families)
    return tuple(makers[rng.choice(allowed)]() for _ in range(count)) if allowed else ()


def closes_matrix(panel):
    return np.array([panel.prices[symbol] for symbol in panel.symbols], dtype=float).T


def score_config(panel, task, config, split, closes=None):
    """Walk-forward report for one configuration, plus fit count and seconds."""
    started = time.monotonic()
    closes = closes_matrix(panel) if closes is None else closes
    index = {day: i for i, day in enumerate(panel.dates)}
    label_cutoff = task.validation_end if split == "validation" else panel.dates[-1]
    blocks = panel.blocks(task, split)
    rows_by_block, fits = [], 0
    for block in blocks:
        cutoff = index[block.fit_cutoff]
        state = models.fit(closes[:cutoff + 1], task.horizons, config)
        fits += state["fits"]
        rows = []
        for origin in block.origins:
            end = index[origin] + 1
            forecasts = models.predict(closes[max(0, end - LOOKBACK):end], state, task.horizons)
            predictions = [{"symbol": symbol, "horizon": h, "prediction": float(forecasts[h][0][s]),
                            "prob_up": float(forecasts[h][1][s]), "risk": float(forecasts[h][2][s]),
                            "abstain": False, "fallback": False}
                           for s, symbol in enumerate(panel.symbols) for h in task.horizons]
            validate_predictions(predictions, panel.symbols, task.horizons, require_prob_up=True)
            rows += [{**row, "origin": origin, "fit_cutoff": block.fit_cutoff,
                      "effective_prediction": row["prediction"],
                      "target": panel.label(row["symbol"], origin, row["horizon"], label_cutoff)}
                     for row in predictions]
        rows_by_block.append(rows)
    report = _report(split, task, blocks, rows_by_block, started)
    report.update(config=config.name, fits=fits, seconds=time.monotonic() - started)
    return report


def relative_mae(report, horizons):
    """Mean over horizons of MAE divided by the zero-return MAE on the same rows (lower is better)."""
    metrics = report["metrics"]
    return sum(metrics[str(h)]["raw"]["mae"] / metrics[str(h)]["zero_baseline"]["mae"] for h in horizons) / len(horizons)


def select(configs, scores):
    """The configuration with the lowest score; ties go to the earlier configuration."""
    return min(configs, key=lambda config: (scores[config], configs.index(config)))


def _write_predictions(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["origin", "fit_cutoff", "symbol", "horizon", "prediction", "prob_up", "risk", "target"])
        writer.writerows([row["origin"], row["fit_cutoff"], row["symbol"], row["horizon"],
                          repr(row["prediction"]), repr(row["prob_up"]), repr(row["risk"]),
                          repr(row["target"])] for row in rows)


def _compact(report):
    return {key: report[key] for key in ("config", "split", "protocol", "fit_cutoff", "blocks", "fits", "seconds")} | {
        "metrics": summary_metrics(report["metrics"]), "origins": len(report["origins"])}


def run(panel, task, output, random_count=12, seed=7652, families=None, agent_reports=None, log=print):
    """Score every configuration, apply the selectors, and write reports to a new directory."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "configs").mkdir()
    (output / "predictions").mkdir()
    groups = {"fixed": (FIXED,), "defaults": DEFAULTS, "grid": GRID,
              "random": random_configs(random_count, seed, families)}
    if families:
        groups = {name: tuple(c for c in configs if c.family in families) for name, configs in groups.items()}
    every = [ZERO] + [c for configs in groups.values() for c in configs]
    unique = list(dict.fromkeys(every))
    closes = closes_matrix(panel)
    horizons = task.horizons
    validation, test, compute = {}, {}, {}
    for number, config in enumerate(unique, 1):
        reports = {}
        for split in ("validation", "test"):
            report = score_config(panel, task, config, split, closes)
            slug = f"{number:02d}_{config.family}"
            _write_predictions(output / "predictions" / f"{slug}_{split}.csv.gz", report["rows"])
            reports[split] = _compact(report)
        (output / "configs" / f"{number:02d}_{config.family}.json").write_text(
            json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        validation[config] = relative_mae(reports["validation"], horizons)
        test[config] = relative_mae(reports["test"], horizons)
        compute[config] = {"fits": reports["validation"]["fits"] + reports["test"]["fits"],
                           "seconds": reports["validation"]["seconds"] + reports["test"]["seconds"],
                           "test_metrics": reports["test"]["metrics"]}
        log(f"[{number}/{len(unique)}] {config.name}: validation {validation[config]:.5f}, test {test[config]:.5f}")
    candidates = [c for c in unique if c != ZERO]
    oracle = select(candidates, test)
    selectors = {"zero_return": ZERO, "fixed_pipeline": FIXED if FIXED in candidates else None,
                 "best_individual_model": select(list(groups["defaults"]), validation) if groups["defaults"] else None,
                 "grid_search": select(list(groups["grid"]), validation) if groups["grid"] else None,
                 "random_search": select(list(groups["random"]), validation) if groups["random"] else None,
                 "oracle_selector": oracle}
    rows = []
    for name, config in selectors.items():
        if config is None:
            continue
        rows.append({"method": name, "config": config.name, "selected_on": "test (retrospective)"
                     if name == "oracle_selector" else ("none" if name in {"zero_return", "fixed_pipeline"} else "validation"),
                     "validation_relative_mae": validation[config], "test_relative_mae": test[config],
                     "regret_vs_oracle": test[config] - test[oracle], **compute[config]})
    for name, path in (agent_reports or {}).items():
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        if list(report["origins"]) != list(panel.origins(task, "test")):
            raise ValueError(f"{name}: its test origins differ from this task, so it is not comparable")
        score = relative_mae(report, horizons)
        rows.append({"method": f"agent:{name}", "config": path, "selected_on": "agent validation",
                     "validation_relative_mae": None, "test_relative_mae": score,
                     "regret_vs_oracle": score - test[oracle], "fits": None, "seconds": None,
                     "test_metrics": summary_metrics(report["metrics"])})
    summary = {"task": {"train_end": task.train_end, "validation_end": task.validation_end,
                        "protocol": task.protocol, "horizons": list(horizons),
                        "test_origins": len(panel.origins(task, "test")), "stocks": len(panel.symbols)},
               "selection_metric": "mean over horizons of raw MAE / zero-return MAE on identical rows",
               "random_search": {"configs": len(groups["random"]), "seed": seed},
               "configs_scored": len(unique), "methods": rows,
               "all_configs": [{"config": c.name, "validation_relative_mae": validation[c],
                                "test_relative_mae": test[c], "fits": compute[c]["fits"],
                                "seconds": compute[c]["seconds"]} for c in unique]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8", newline="\n")
    (output / "summary.md").write_text(markdown(summary), encoding="utf-8", newline="\n")
    return summary


def markdown(summary):
    horizons = summary["task"]["horizons"]
    head = ("| Method | Config | Chosen on | Val rel. MAE | Test rel. MAE | Regret | "
            + " | ".join(f"MAE h={h}" for h in horizons) + " | "
            + " | ".join(f"BCE h={h}" for h in horizons) + " | Fits |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    fmt = lambda v, p=5: "—" if v is None else f"{v:.{p}f}"
    for row in summary["methods"]:
        metrics = row["test_metrics"]
        mae = " | ".join(fmt(metrics[str(h)]["raw"]["mae"], 6) for h in horizons)
        bce = " | ".join(fmt((metrics[str(h)].get("direction", {}).get("raw") or {}).get("cross_entropy"), 4)
                         for h in horizons)
        lines.append(f"| {row['method']} | `{row['config']}` | {row['selected_on']} | "
                     f"{fmt(row['validation_relative_mae'])} | {fmt(row['test_relative_mae'])} | "
                     f"{fmt(row['regret_vs_oracle'])} | {mae} | {bce} | {row['fits'] if row['fits'] is not None else '—'} |")
    task = summary["task"]
    return (f"# Baselines ({task['protocol']}, {task['stocks']} stocks, {task['test_origins']} test origins)\n\n"
            "Relative MAE is MAE divided by the zero-return MAE on the same rows, averaged over horizons "
            "(below 1 beats predicting zero). Regret is test relative MAE minus the oracle's. The oracle is "
            "chosen on test results after the fact and is a reference only.\n\n" + "\n".join(lines) + "\n")
