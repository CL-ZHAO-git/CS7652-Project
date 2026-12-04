# Preliminary Experimental Findings

This document covers pilot15 only. For acceptance14 and all eight executed v6
attempts, including intermediate evidence, see the [complete v6 archive](../protocol-v6/README.md).

We compared a single coding agent with four sequential specialist roles
(diagnosis, features, modeling and auditing) using DeepSeek Flash. The task was
to predict 1-, 3- and 5-session cumulative returns for 30 CRSP stocks. Three fresh
paired repetitions used the same frozen v6 framework, data, image and resource
limits. Independent test scoring covered 2012–2014; 2015–2024 remains reserved.

## Main Results

The primary score is mean relative MAE across the three horizons: each MAE is
divided by the same-row zero-return MAE before averaging. **1.0 is the baseline;
lower is better.**

| Repetition | Single-agent score | Multi-agent score |
| --- | ---: | ---: |
| 1 | 1.005158 | 1.012035 |
| 2 | 1.004740 | Failed in features |
| 3 | 0.992699 | Failed in features |

- **Forecasting performance remained near baseline.** Single's three-run mean
  was 1.000866, approximately 0.087% worse than zero. Its best run improved by
  0.73%, which does not demonstrate a stable improvement.
- **Completion differed:** single completed 3/3 attempts and multi 1/3. Only
  repetition 1 supports a complete paired accuracy comparison; single had the
  lower primary score in that pair.
- **Multi used more tokens:** 330,301 versus 118,744 in the completed pair
  (2.78 times). Across all attempts, including early failures, token totals were
  577,956 multi and 354,778 single. Tokens are not a billing estimate.
- **Direction prediction was mixed:** all completed direction accuracies were
  below the always-up baseline. Single binary cross entropy improved on the
  constant 0.5-probability baseline at all horizons; multi improved at three/five
  sessions but worsened at one session.

## Failure Analysis and Limitations

Both failed multi attempts requested revision into their own already finish-only
features role after a smoke-check failure. The controller rejected reopening;
neither exhausted the global token allowance. Agent-authored checks also had
incorrect expectations, including nonzero volatility for constant returns and
treating a valid rank of 0.0 as missing. These failures illustrate difficulties
in testing and role handoffs under the current protocol.

All four completed candidates produced varying forecasts and probabilities,
with full coverage and no evaluator fallback. MAE, MSE, direction cross entropy
and accuracy were independently recomputed from saved predictions; 80 review
checks passed. Failed runs remain unscored rather than being replaced or assigned
invented forecast metrics.

**We found no clear multi-agent advantage under this setting.** Three attempts
per workflow and one complete pair are insufficient for general superiority or
statistical-significance claims. The models and searches were limited; these
findings describe this dataset, implementation and budget. Acceptance run14 is
separate and is not pooled with this pilot.

## Shared Artifacts

[`summary.json`](summary.json) contains aggregate metrics, resource use, failures
and protocol fingerprints. Raw CRSP rows, per-observation forecasts, API messages,
credentials and local run directories are excluded. Detailed private evidence
remains in `runs/crsp-paired-15-protocol-v6-pilot/`; review it locally with:

```bash
.venv/bin/python runs/crsp-paired-15-protocol-v6-pilot/review_pilot.py
```

The local review requires retained run artifacts and makes no API calls.
