import importlib.util
import unittest

from forecast_agents.tasks.corruptions import Corruption, CorruptedPanel
from forecast_agents.tasks.panel import TaskSpec, synthetic_panel

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
if HAVE_NUMPY:
    import numpy as np

    from forecast_agents.evaluation import inference, selective


def rows_from(predictions, targets, origins, symbols, horizon=1, risk=None):
    return [{"origin": o, "symbol": s, "horizon": horizon, "prediction": float(predictions[t, j]),
             "target": float(targets[t, j]), **({"risk": float(risk[t, j])} if risk is not None else {})}
            for t, o in enumerate(origins) for j, s in enumerate(symbols)]


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class InferenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.origins = [f"2020-{1 + t // 28:02d}-{1 + t % 28:02d}" for t in range(300)]
        self.symbols = ["A", "B", "C"]
        self.target = rng.normal(0, 0.01, (300, 3))

    def test_identical_forecasters_have_zero_difference_and_no_signal(self):
        a = rows_from(self.target * 0.1, self.target, self.origins, self.symbols)
        result = inference.compare(a, a, draws=200)["1"]
        self.assertEqual(result["relative_mae_difference"], 0)
        self.assertIsNone(result["mae_dm_test"]["p_value"])

    def test_a_clearly_better_forecaster_is_detected(self):
        good = rows_from(self.target * 0.8, self.target, self.origins, self.symbols)
        zero = rows_from(np.zeros_like(self.target), self.target, self.origins, self.symbols)
        result = inference.compare(good, zero, draws=500)["1"]
        self.assertLess(result["relative_mae_ci95"]["high"], 0)
        self.assertLess(result["mae_dm_test"]["p_value"], 0.001)

    def test_rows_from_different_tasks_are_refused(self):
        a = rows_from(self.target, self.target, self.origins, self.symbols)
        b = rows_from(self.target, self.target + 0.01, self.origins, self.symbols)
        with self.assertRaisesRegex(ValueError, "targets differ"):
            inference.compare(a, b)

    def test_blocks_are_at_least_the_horizon(self):
        series = np.zeros(300)
        result = inference.block_bootstrap((series,), lambda x: x.mean(), horizon=20, draws=10)
        self.assertGreaterEqual(result["block_length"], 20)

    def test_catastrophic_thresholds_use_development_data_only(self):
        panel = synthetic_panel(3, 200)
        task = TaskSpec(panel.dates[100], panel.dates[150], (1, 5))
        before = inference.catastrophic_thresholds(panel, task)
        from forecast_agents.tasks.panel import Bar, Panel
        wild = Panel([Bar(r["symbol"], r["date"], r["close"] * (5 if r["date"] > task.validation_end else 1))
                      for r in panel.history(panel.dates[-1])])
        self.assertEqual(inference.catastrophic_thresholds(wild, task), before)


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class SelectiveTests(unittest.TestCase):
    def test_an_informative_signal_beats_random_relative_to_zero(self):
        rng = np.random.default_rng(5)
        origins = [f"2021-{1 + t // 28:02d}-{1 + t % 28:02d}" for t in range(200)]
        symbols = ["A", "B", "C", "D"]
        target = rng.normal(0, 0.01, (200, 4))
        noise = rng.normal(0, 1, (200, 4))
        # The forecast is good where the signal is low and pure noise where it is high.
        signal = np.abs(noise)
        prediction = target * 0.9 + 0.02 * noise * (signal > 1)
        val = rows_from(prediction, target, origins, symbols, risk=signal)
        test = rows_from(prediction, target, origins, symbols, risk=signal)
        grid = selective.signal_grid(val, "risk")
        informative = selective.evaluate_signal(val, test, grid, grid, [0.6])["1"]["coverages"][0]
        rand = selective.evaluate_signal(val, test, selective.random_signal(val, 1),
                                         selective.random_signal(test, 2), [0.6])["1"]["coverages"][0]
        self.assertLess(informative["kept_relative_mae"], rand["kept_relative_mae"])
        self.assertAlmostEqual(informative["test_coverage"], 0.6, delta=0.02)


class CorruptionTests(unittest.TestCase):
    def setUp(self):
        self.panel = synthetic_panel(3, 120)
        self.task = TaskSpec(self.panel.dates[60], self.panel.dates[90])

    def test_inputs_change_only_after_the_start_and_targets_stay_clean(self):
        for kind in ("missing", "outlier", "level_shift", "seasonality"):
            corrupted = CorruptedPanel(self.panel, Corruption(kind, rate=0.3, severity=0.2), self.task.validation_end)
            for s in self.panel.symbols:
                for i, day in enumerate(self.panel.dates):
                    if day <= self.task.validation_end:
                        self.assertEqual(corrupted.prices[s][i], self.panel.prices[s][i], kind)
            changed = any(corrupted.prices[s] != self.panel.prices[s] for s in self.panel.symbols)
            self.assertTrue(changed, kind)
            origin = self.panel.dates[95]
            self.assertEqual(corrupted.label("S000", origin, 3, self.panel.dates[-1]),
                             self.panel.label("S000", origin, 3, self.panel.dates[-1]))

    def test_corruptions_are_seeded_and_parsed(self):
        spec = Corruption.parse("outlier:rate=0.1,severity=0.3,seed=4")
        self.assertEqual((spec.kind, spec.rate, spec.severity, spec.seed), ("outlier", 0.1, 0.3, 4))
        a = CorruptedPanel(self.panel, spec, self.task.validation_end)
        b = CorruptedPanel(self.panel, spec, self.task.validation_end)
        self.assertEqual(a.prices, b.prices)
        with self.assertRaises(ValueError):
            Corruption.parse("typo")


if __name__ == "__main__":
    unittest.main()
