"""Score the non-agent baselines on a configured task's walk-forward rows.

    python eval/run_baselines.py --config configs/crsp_dev_mock.toml --output runs/baselines-dev-01

Optionally add agent test reports scored on the same task, to place them on the same
scale and compute their regret against the baseline oracle:

    --agent single=runs/<pair>/single/test_report.json --agent multi=runs/<pair>/multi/test_report.json

Needs the "baselines" extra (numpy, scikit-learn, lightgbm). Outputs contain CRSP-derived
predictions and stay under runs/, which git ignores.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecast_agents.baselines import runner  # noqa: E402
from forecast_agents.baselines.models import FAMILIES  # noqa: E402
from forecast_agents.cli import prepare_task  # noqa: E402
from forecast_agents.config import load_config  # noqa: E402
from forecast_agents.tasks.corruptions import KINDS, Corruption, CorruptedPanel  # noqa: E402

FINAL_WINDOW_MARKER = "2015_2024"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="run config whose [data] section defines the task")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    parser.add_argument("--random-configs", type=int, default=12, help="random-search sample size")
    parser.add_argument("--seed", type=int, default=7652, help="random-search seed")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, help="score only these families")
    parser.add_argument("--agent", action="append", default=[], metavar="NAME=PATH",
                        help="an agent test_report.json from the same task")
    parser.add_argument("--final", action="store_true", help="allow the reserved 2015-2024 final window")
    parser.add_argument("--corrupt", metavar="KIND[:rate=R,severity=S,seed=N,start=DATE]",
                        help=f"corrupt test-period inputs, keeping clean targets ({', '.join(KINDS)})")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if FINAL_WINDOW_MARKER in config.data.path and not args.final:
        parser.error("this is the reserved final window; pass --final only once prompts and settings are frozen")
    agents = dict(item.split("=", 1) for item in args.agent)
    panel, task = prepare_task(config.data)
    if args.corrupt:
        panel = CorruptedPanel(panel, Corruption.parse(args.corrupt), task.validation_end)
        print(f"Corrupting inputs after {panel.start}: {panel.record()}")
    summary = runner.run(panel, task, args.output, args.random_configs, args.seed, args.families, agents)
    if args.corrupt:
        summary["corruption"] = panel.record()
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8",
                                                  newline="\n")
    print(f"\nWrote {args.output / 'summary.md'}")
    for row in summary["methods"]:
        print(f"{row['method']:>22}: test relative MAE {row['test_relative_mae']:.5f}, "
              f"regret {row['regret_vs_oracle']:+.5f}  {row['config']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
