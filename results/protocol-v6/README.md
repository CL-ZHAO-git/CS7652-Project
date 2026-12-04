# Executed V6 Experiments and Intermediate Evidence

This archive covers **all eight executed v6 attempts**: acceptance14 (one pair)
and pilot15 (three fresh pairs). Six attempts completed independent test scoring;
two multi-agent attempts failed in features. Both batches used the same frozen
framework, driver, dataset bytes, image, model and budgets. Configuration file
hashes differ because the private dataset snapshot paths differ.

The primary score is the mean of 1/3/5-session MAE divided by each horizon's
same-row zero-return MAE. **Zero baseline = 1; lower is better.**

| Batch | Repetition | Single score | Multi score |
| --- | ---: | ---: | ---: |
| Acceptance14 | 1 | 1.000858 | 1.000000 |
| Pilot15 | 1 | 1.005158 | 1.012035 |
| Pilot15 | 2 | 1.004740 | Failed in features |
| Pilot15 | 3 | 0.992699 | Failed in features |

Acceptance14 multi intentionally selected zero point forecasts after validation;
its direction probabilities still vary. Pilot15's two multi failures requested
self-revision into a finish-only features role after agent-authored smoke-check
failures. Keep these failures and their costs. Acceptance is separate from the
repeated pilot; accuracy is not pooled across batches or only successful arms.
There is no established stable multi-agent advantage.

## Where to Find Results

- [`index.json`](index.json): inventory of all eight attempts, status, primary
  score, observed budget use and batch membership. Total observed tokens across
  both batches are 1,444,511; this is not a billing estimate.
- [`acceptance14/`](acceptance14/) and [`pilot15/`](pilot15/): separate batch
  comparisons, settings, protocol fingerprints and independent review checks.
- Each `repeat-NN/single/` or `repeat-NN/multi/` contains:
  - `run_summary.json`: final status, errors, stage/global budgets and test metrics.
  - `validation_aggregate.json`: last validation's pooled and yearly-fold metrics.
  - `test_report_aggregate.json` and `baseline_report_aggregate.json`: independent
    test and zero-baseline metrics, including yearly blocks, MSE and direction scores.
  - `events_summary.jsonl`: every recorded event in sequence, with model usage,
    tool names, script exit status, **every intermediate validation and fit
    benchmark**, stage budgets and scoring progress. Bodies are selectively omitted.
  - `handoffs_summary.json`: stage decisions and controller evidence; agent prose
    is omitted and is not treated as proof.
  - `controller_fit_benchmark.json` and `controller_audit.json`: final available
    fit/JSON/predict checks and sampled causality/schema probes.
  - `code/`: saved final submission, validation snapshots and workspace Python files.
  - `code_history/`: every Python-file write from tool events, including failed and
    superseded versions. Timeline entries link to these exact source bytes.
  - `evidence_index.json`: source hashes and event counts. Failed arms lack reports
    they never produced; their forecasting metrics remain null.
- [`export_manifest.json`](export_manifest.json): SHA-256 fingerprints of the
  exported evidence. Batch manifests separately fingerprint the retained private
  originals. Exported candidate code matches the original frozen submission hashes.
- [`bundle_verification.json`](bundle_verification.json): 64 passing archive
  checks, including exact code-history replay to controller hashes, event/call/token
  accounting, private-payload exclusion and an identical independent re-export.

These are preserved research artifacts, including original code/test mistakes.
Audit passes are sampled checks, not exhaustive correctness guarantees. Coarse
risk-coverage curves retain at most ten pooled coverage points without thresholds;
they are post-hoc descriptions, not calibrated policies or significance tests.
No training-loss values are invented where the agents did not record them.

## Data Boundary and Offline Reproduction

Raw CRSP/WRDS observations, individual predictions/targets, fitted state, API
message bodies, arbitrary stdout/stderr, free-form agent reports and credentials
remain local. Absolute dataset paths are redacted. Restricted evidence remains
under the original ignored `runs/` directories; this archive is a shareable
projection, not a byte-for-byte copy of those directories. `report/` drafts are
outside this export.

With the retained private run artifacts, repeat the independent metric reviews:

```bash
.venv/bin/python results/protocol-v6/acceptance14/review_local.py \
  runs/crsp-paired-14-protocol-v6-full
.venv/bin/python results/protocol-v6/pilot15/review_local.py \
  runs/crsp-paired-15-protocol-v6-pilot
```

The archived review entry points accept the original run directory as an argument;
their checks are unchanged. They write review JSON only inside that local run.
Acceptance14 passed 37 checks and pilot15 passed 80, including independent saved-row
MAE/MSE/BCE/accuracy recomputation and original-artifact preservation.

To export the reviewed artifacts again, choose a **new** destination:

```bash
.venv/bin/python eval/export_v6_results.py --output /tmp/v6-evidence-new
```

This fixed-batch exporter reads private artifacts but makes no API calls and never
executes submitted code. The aggregate JSON and source archive can be inspected
without WRDS access; reproducing numerical scores requires the retained authorized
data. The reserved 2015–2024 research window remains untouched.
