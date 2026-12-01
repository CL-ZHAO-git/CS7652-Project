"""Compare abstention signals for one baseline, calibrated on validation only.

    python eval/reliability.py --config configs/crsp_dev_mock.toml \
        --run runs/baselines-dev-01 --primary random_search

--primary is a method from the run's summary (for example best_individual_model)
or an exact configuration name. Signals:
  volatility    the forecaster's own risk score (20-session volatility x sqrt(h))
  disagreement  spread of all other baseline models' predictions for the same row
  random        a control that should not help
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast_agents.cli import prepare_task  # noqa: E402
from forecast_agents.config import load_config  # noqa: E402
from forecast_agents.evaluation.inference import catastrophic_thresholds, load_rows  # noqa: E402
from forecast_agents.evaluation.selective import (disagreement, evaluate_signal, random_signal,  # noqa: E402
                                                   signal_grid, within_origin_rank)


def predictions(run, split):
    """{config name: rows} for every scored configuration in a baselines run."""
    out = {}
    for path in sorted((run / "configs").glob("*.json")):
        name = json.loads(path.read_text(encoding="utf-8"))["validation"]["config"]
        out[name] = load_rows(run / "predictions" / f"{path.stem}_{split}.csv.gz")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="a run directory from eval/run_baselines.py")
    parser.add_argument("--primary", default="random_search")
    parser.add_argument("--coverages", type=float, nargs="+", default=[0.9, 0.8, 0.7, 0.5])
    parser.add_argument("--output", type=Path, help="JSON output (default: <run>/reliability_<primary>.json)")
    args = parser.parse_args(argv)
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    methods = {row["method"]: row["config"] for row in summary["methods"]}
    primary = methods.get(args.primary, args.primary)
    validation, test = predictions(args.run, "validation"), predictions(args.run, "test")
    if primary not in test:
        parser.error(f"unknown primary {args.primary!r}; choose a method or one of {sorted(test)}")
    others = [name for name in test if name not in {primary, "zero()"}]
    panel, task = prepare_task(load_config(args.config).data)
    thresholds = catastrophic_thresholds(panel, task)
    signals = {
        "volatility": (signal_grid(validation[primary], "risk"), signal_grid(test[primary], "risk")),
        "disagreement": (disagreement([validation[n] for n in others]), disagreement([test[n] for n in others])),
        "random": (random_signal(validation[primary], 1), random_signal(test[primary], 2)),
    }
    # Ranks within each day keep coverage meaningful when the market regime shifts.
    for name in ("volatility", "disagreement"):
        v, t = signals[name]
        signals[f"{name}_rank"] = (within_origin_rank(v), within_origin_rank(t))
    result = {"primary": primary, "disagreement_models": others, "catastrophic_thresholds": thresholds,
              "signals": {name: evaluate_signal(validation[primary], test[primary], v, t, args.coverages, thresholds)
                          for name, (v, t) in signals.items()}}
    output = args.output or args.run / f"reliability_{args.primary}.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Primary forecaster: {primary}. Kept-row relative MAE = MAE / zero MAE on the same kept rows.")
    for h in map(str, task.horizons):
        print(f"\nh={h}  (all rows: {result['signals']['random'][h]['coverages'][0]['all_rows_relative_mae']:.4f})")
        print("signal        | " + " | ".join(f"cov {c:.0%}: achieved, rel. MAE" for c in args.coverages)
              + " | area under curve")
        for name, by_h in result["signals"].items():
            cells = " | ".join(f"{e['test_coverage']:.2f}, {e['kept_relative_mae']:.4f}" for e in by_h[h]["coverages"])
            print(f"{name:<13} | {cells} | {by_h[h]['area_under_relative_curve']:.4f}")
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
