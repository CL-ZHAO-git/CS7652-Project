"""Controlled input corruptions with clean targets.

A CorruptedPanel serves corrupted prices to forecasters (history() and prices) and
keeps scoring on the clean prices (label()). By default only sessions after
validation_end are corrupted, so systems are developed on clean data and stressed
during the test. Every corruption is seeded and recorded.

- missing: a stock's level is frozen at its previous value for a run of sessions
  (a stale or missing quote, since the panel cannot hold empty values).
- outlier: a single-session spike of +/- severity that reverts the next session
  (a bad tick).
- level_shift: a permanent jump of +/- severity in the input series from a random
  session onwards, never reflected in the clean targets.
- seasonality: a weekday return pattern of amplitude severity is added to inputs
  (Monday up, Friday down), a seasonal structure absent from development data.
"""

import random
from dataclasses import asdict, dataclass

from forecast_agents.tasks.panel import Bar, Panel

KINDS = ("missing", "outlier", "level_shift", "seasonality")


@dataclass(frozen=True)
class Corruption:
    kind: str
    rate: float = 0.02       # share of stock-sessions affected (missing, outlier, level_shift)
    severity: float = 0.1    # spike/shift size or seasonal amplitude, as a return
    start: str = ""          # first corrupted session is after this date (default: validation_end)
    seed: int = 7652
    run_length: int = 5      # sessions per missing-quote run

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Corruption kind must be one of {', '.join(KINDS)}")
        if not 0 <= self.rate <= 1 or self.severity < 0 or self.run_length < 1:
            raise ValueError("Corruption rate must be in [0, 1] and severity nonnegative")

    @classmethod
    def parse(cls, text):
        """'kind', or 'kind:rate=0.05,severity=0.2' from the command line."""
        kind, _, options = text.partition(":")
        values = {}
        for item in filter(None, options.split(",")):
            key, _, value = item.partition("=")
            values[key] = int(value) if key in {"seed", "run_length"} else value if key == "start" else float(value)
        return cls(kind, **values)


class CorruptedPanel(Panel):
    def __init__(self, clean, corruption, start):
        self.clean = clean
        self.corruption = corruption
        self.start = corruption.start or start
        prices = _corrupt(clean, corruption, self.start)
        super().__init__([Bar(symbol, day, prices[symbol][i])
                          for symbol in clean.symbols for i, day in enumerate(clean.dates)])

    def label(self, symbol, origin, horizon, available_by):
        return self.clean.label(symbol, origin, horizon, available_by)

    def record(self):
        return {**asdict(self.corruption), "start": self.start}


def _corrupt(panel, corruption, start):
    rng = random.Random(corruption.seed)
    first = next((i for i, day in enumerate(panel.dates) if day > start), len(panel.dates))
    prices = {s: list(panel.prices[s]) for s in panel.symbols}
    sessions = range(first, len(panel.dates))
    if corruption.kind == "seasonality":
        for s in panel.symbols:
            factor = 1.0
            for i in sessions:
                weekday = _weekday(panel.dates[i])
                factor *= 1 + corruption.severity * {0: 1, 4: -1}.get(weekday, 0)
                prices[s][i] = panel.prices[s][i] * factor
        return prices
    for s in panel.symbols:
        for i in sessions:
            if rng.random() >= corruption.rate:
                continue
            sign = rng.choice((-1, 1))
            if corruption.kind == "outlier":
                prices[s][i] *= 1 + sign * corruption.severity
            elif corruption.kind == "level_shift":
                for j in range(i, len(panel.dates)):
                    prices[s][j] *= 1 + sign * corruption.severity
            elif corruption.kind == "missing":
                for j in range(i, min(i + corruption.run_length, len(panel.dates))):
                    prices[s][j] = prices[s][i - 1] if i > 0 else prices[s][j]
    return prices


def _weekday(day):
    from datetime import date
    return date.fromisoformat(day).weekday()
