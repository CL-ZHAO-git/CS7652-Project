"""Compare two forecasters on identical rows, with dependence-aware uncertainty.

    python eval/compare_forecasts.py --config configs/crsp_dev_mock.toml \
        --a single=runs/<pair>/single/test_report.json \
        --b ridge=runs/baselines-dev-01/predictions/05_ridge_test.csv.gz

Each side is an evaluator report (test_report.json) or a baselines predictions file.
Negative differences favour A. --config supplies the task used to fix catastrophic
thresholds from development data. The comparison zero-return forecaster is
available as --b zero (or --a zero).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast_agents.cli import prepare_task  # noqa: E402
from forecast_agents.config import load_config  # noqa: E402
from forecast_agents.evaluation.inference import catastrophic_thresholds, compare, load_rows  # noqa: E402


def side(text):
    """(name, rows), or ("zero", None) to build the zero forecaster from the other side."""
    if text == "zero":
        return "zero", None
    name, _, path = text.partition("=")
    return name, load_rows(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--a", required=True, metavar="NAME=PATH")
    parser.add_argument("--b", required=True, metavar="NAME=PATH or zero")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    args = parser.parse_args(argv)
    panel, task = prepare_task(load_config(args.config).data)
    (name_a, rows_a), (name_b, rows_b) = side(args.a), side(args.b)
    if rows_a is None and rows_b is None:
        parser.error("at least one side must be a real forecaster")
    zero_of = lambda rows: [{**row, "prediction": 0.0} for row in rows]
    rows_a = zero_of(rows_b) if rows_a is None else rows_a
    rows_b = zero_of(rows_a) if rows_b is None else rows_b
    result = compare(rows_a, rows_b, args.draws, thresholds=catastrophic_thresholds(panel, task))
    print(f"A = {name_a}, B = {name_b}. Relative MAE difference = MAE(A)/MAE(B) - 1 (negative favours A).")
    print("h | MAE A     | MAE B     | rel. diff | 95% CI               | DM p   | catastrophic A / B")
    for h, r in result.items():
        ci = r["relative_mae_ci95"]
        p = r["mae_dm_test"]["p_value"]
        print(f"{h} | {r['mae_a']:.7f} | {r['mae_b']:.7f} | {r['relative_mae_difference']:+.3%} | "
              f"[{ci['low']:+.3%}, {ci['high']:+.3%}] | {'n/a' if p is None else f'{p:.3f}'} | "
              f"{r['catastrophic_rate_a']:.3%} / {r['catastrophic_rate_b']:.3%}")
    if args.output:
        args.output.write_text(json.dumps({"a": name_a, "b": name_b, "horizons": result}, indent=2) + "\n",
                               encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
