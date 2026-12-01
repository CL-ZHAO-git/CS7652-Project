import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAVE_EXTRAS = all(importlib.util.find_spec(name) for name in ("numpy", "sklearn", "lightgbm"))

if HAVE_EXTRAS:
    import numpy as np

    from forecast_agents.baselines import features as F
    from forecast_agents.baselines import runner
    from forecast_agents.baselines.models import Config

from forecast_agents.evaluation.evaluator import summary_metrics, zero_baseline
from forecast_agents.tasks.panel import Bar, Panel, TaskSpec, synthetic_panel


def small_task():
    panel = synthetic_panel(stocks=4, sessions=300)  # weekdays from 2020-01-01
    return panel, TaskSpec("2020-06-30", "2020-09-30", refit="quarter", validation_stride=5, test_stride=5)


@unittest.skipUnless(HAVE_EXTRAS, 'needs the "baselines" extra (numpy, scikit-learn, lightgbm)')
class BaselineTests(unittest.TestCase):
    def test_features_use_only_past_rows_and_the_lookback_tail(self):
        closes = np.cumprod(1 + np.random.default_rng(1).normal(0, 0.01, (200, 3)), axis=0)
        full = F.feature_matrix(closes)
        for t in (70, 120, 199):
            np.testing.assert_array_equal(F.feature_matrix(closes[:t + 1]), full[:t + 1])
            tail = F.feature_matrix(closes[t + 1 - F.LOOKBACK:t + 1])[-1]
            np.testing.assert_allclose(tail, full[t], rtol=1e-12)

    def test_future_prices_cannot_change_earlier_forecasts(self):
        panel, task = small_task()
        origin = panel.origins(task, "test")[3]
        altered = Panel([Bar(r["symbol"], r["date"], r["close"] * (3 if r["date"] > origin else 1))
                         for r in panel.history(panel.dates[-1])])
        for config in (Config.make("ridge", alpha=10.0), Config.make("ar", lags=5, alpha=1.0),
                       Config.make("mean", window=60),
                       Config.make("hgb", max_iter=30, learning_rate=0.1, max_depth=2),
                       Config.make("rf", n_estimators=20, max_depth=4, min_samples_leaf=20)):
            first = runner.score_config(panel, task, config, "test")["rows"]
            second = runner.score_config(altered, task, config, "test")["rows"]
            early = lambda rows: [(r["origin"], r["symbol"], r["horizon"], r["prediction"], r["prob_up"])
                                  for r in rows if r["origin"] <= origin]
            self.assertEqual(early(first), early(second), config.name)
            self.assertNotEqual([r["target"] for r in first], [r["target"] for r in second])

    def test_zero_config_matches_the_evaluator_baseline_on_identical_rows(self):
        panel, task = small_task()
        ours = runner.score_config(panel, task, runner.ZERO, "test")
        reference = zero_baseline(panel, task, "test")
        self.assertEqual(ours["origins"], reference["origins"])
        self.assertEqual([r["target"] for r in ours["rows"]], [r["target"] for r in reference["rows"]])
        # Accuracy metrics match exactly; only the risk-coverage curve differs, because
        # baselines share a volatility risk score while the evaluator's zero uses risk 0.
        self.assertEqual(summary_metrics(ours["metrics"]), summary_metrics(reference["metrics"]))

    def test_selectors_use_validation_and_the_oracle_uses_test(self):
        panel, task = small_task()
        with tempfile.TemporaryDirectory() as directory:
            summary = runner.run(panel, task, Path(directory) / "out", random_count=2,
                                 families=["zero", "mean", "ridge"], log=lambda message: None)
            scores = {row["config"]: row for row in summary["all_configs"]}
            methods = {row["method"]: row for row in summary["methods"]}
            grid = [c.name for c in runner.GRID if c.family in {"mean", "ridge"}]
            best_validation = min(grid, key=lambda name: scores[name]["validation_relative_mae"])
            self.assertEqual(methods["grid_search"]["config"], best_validation)
            oracle = min((n for n in scores if n != runner.ZERO.name), key=lambda n: scores[n]["test_relative_mae"])
            self.assertEqual(methods["oracle_selector"]["config"], oracle)
            self.assertEqual(methods["oracle_selector"]["regret_vs_oracle"], 0)
            for name in ("fixed_pipeline", "best_individual_model", "grid_search", "random_search"):
                self.assertGreaterEqual(methods[name]["regret_vs_oracle"], 0)
            self.assertTrue((Path(directory) / "out/summary.md").is_file())
            self.assertEqual(json.loads((Path(directory) / "out/summary.json").read_text())["configs_scored"],
                             len(summary["all_configs"]))

    def test_tree_models_are_reproducible(self):
        panel, task = small_task()
        config = Config.make("lgbm", n_estimators=30, learning_rate=0.1, num_leaves=7)
        first = runner.score_config(panel, task, config, "validation")["metrics"]
        second = runner.score_config(panel, task, config, "validation")["metrics"]
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
