# Development Progress and Next Steps

Updated December 4, 2026.

The initial experimental framework is implemented and runs end to end with
synthetic data and a deterministic MockBackend. Both single-agent and four-role
workflows complete forecasting and independent scoring. The runtime now runs on
macOS, Linux, and Windows, and a CRSP/WRDS data layer builds the panel from CRSP.
Real DeepSeek four-role runs now complete on both synthetic data and the local
CRSP development panel, with generated code executed in Docker, a frozen
submission, and independent scoring. Real-data runs return controlled summaries
to the LLM. The first CRSP run is approximately tied with, slightly worse than,
zero-return forecasts on matched-sample MAE. A discovered selection-comparison
error has been corrected in the evaluator feedback. The first fully completed
frozen real-data single/multi pair is now available at `runs/crsp-paired-04/`.
Both arms are slightly worse than zero-return forecasts on test MAE; no
multi-agent advantage has been established.

## Current Handoff Summary

The complete shareable archive of all executed v6 attempts is now available at
[`results/protocol-v6/`](results/protocol-v6/README.md): acceptance14 (two completed
arms) and pilot15 (four completed arms and two feature-stage failures). Batches
remain separate. It includes all recorded intermediate validation/preflight
results, per-stage decisions and budget use, sanitized event timelines, yearly
test/validation metrics, audits and exact generated-source histories. Independent
offline reviews passed 37 and 80 checks respectively. Restricted row-level data,
predictions/targets, fitted state, message bodies and arbitrary execution output
remain local. The earlier `results/protocol-v6-pilot/summary.json` deliberately
covers pilot15 only; the new archive is the complete eight-attempt inventory.
This publication adds evidence and an offline exporter without changing v6
runtime behavior, rerunning agent experiments or modifying `report/` drafts.
The archive also passed 64 export checks: complete event/call/token accounting,
source-history replay to intermediate controller hashes, snapshot equality,
absence of restricted payload fields and deterministic independent re-export.

The framework supports single-agent and sequential four-role AutoML, generic LLM
backends, shared/role budgets, local code generation, Docker execution, immutable
candidate submissions, and chronological independent scoring. Real-data feedback
is restricted to controller-produced summaries; raw rows and arbitrary script
output remain local. All 184 regression tests pass in the isolated baseline
environment, including the five tests previously skipped without ML dependencies.

Two real DeepSeek integration pilots completed: a synthetic run and the 30-stock
CRSP development run `runs/deepseek-crsp-dev-01/`. The latter used 44 model calls,
322,057 tokens and about 17.3 minutes including final scoring. Its same-sample MAE
was approximately tied with, slightly worse than, zero-return forecasts. Claims
of a 2–3% gain were invalid because served forecasts and the baseline used
different rows. The evaluator now exposes the matched served baseline, and the
original run is preserved with a separate corrected review artifact.

Two executed frozen pairs (02 and 03) completed with a single-agent success and a
multi-agent failure. Pair 02 involved invalid agent-authored tests; pair 03 also
exposed an evaluator package-loading incompatibility and opaque validation errors.
Both are preserved, including failed-run costs. Pair 04 completed both arms under
the corrected worker protocol, passing fixed audits and independent scoring on
identical 2012–2014 origins. Single used 147,710 tokens; multi used 404,682.
Multi's MAE was slightly worse at 1/3 sessions and slightly better at 5, while
both arms were slightly worse than the zero-return baseline at all horizons.
Neither abstained or used fallback on test. Non-agent baselines, fit accounting,
dependence-aware comparisons, reliability analysis and controlled corruptions
are now implemented, with the first three baseline pilot scenarios completed on
December 1 (below). Repeated agent trials and the full baseline family/search
suite remain outstanding. No general multi-agent advantage has been established.
The 2015–2024 final research window remains reserved.

MSE and direction binary cross entropy/accuracy are now implemented. Future
candidates must provide `prob_up`; pair 04's saved forecasts have no probabilities,
so its MSE was backfilled but direction scores remain unavailable. Pair 05 then
ran under the probability contract: single completed, while multi passed the
fixed audit but failed to finalize within its role allowance. That failure is
preserved; a corrected protocol is prepared, not executed, at `runs/crsp-paired-06/`.

The new shared-ML-image acceptance pair 07 has now completed both workflows.
Single's mean relative MAE was 0.992273 and multi's 0.999992, with zero forecasts
as 1.0. Multi used 3.43 times the observed tokens. Both final pipelines still
use hand-written ridge/logistic models. A three-pair pilot is prepared at
`runs/crsp-paired-08-ml-pilot/`, pinning the acceptance image and unchanged source,
data and budgets; it has now been executed. Single completed 3/3 attempts,
while multi completed 1/3. The completed multi candidate has a severe generated
training-target error. Acceptance remains a separate observation; neither batch
establishes stable architecture superiority.

The v2 acceptance pair09 has subsequently completed both arms. Its mean relative
MAE was 0.999554 for single and 0.997763 for multi, with 1.0 representing zero
forecasts. Multi used 2.52 times the observed tokens. The stale-validation gate
was exercised successfully; this remains one acceptance pair, not stability
evidence across repeated agent runs.

The subsequent three-pair v2 pilot10 was interrupted after two first-pair
failures and one partially executed second-pair arm. No test-scored pair is
available from that pilot. Pause new paid batches until the execution-time and
closing-state issues below are addressed or explicitly accepted as measured
failure modes. The v3 changes below have now passed one live acceptance pair:
both workflows completed, but the single candidate silently defaults to zero
forecasts because its integer model-state keys change to strings during JSON
transport. Multi remains close to zero on forecasting error. Operational
completion is separate from correct use of the fitted model or forecasting value.

The approved follow-up is now implemented as v4: fit rejects non-string model
state keys and validation flags exact zero-return/0.5-probability output. Both
mock arms pass. The subsequent live v4 pair failed both arms for separate
reasons: single rejected using stale benchmark evidence after code edits, while
multi's closing request had only 14 output tokens. No test-scored v4 result is
available. The deterministic controller issues were subsequently addressed as
v5 and checked offline. The subsequent live v5 pair was interrupted: single
rejected after a generated feature-code failure, while multi had completed all
agent stages and was interrupted during independent local test evaluation.
No complete test-scored pair is available.

The user requested a new complete experiment after addressing single's failures.
V6 now checks fit-to-predict execution before full validation, prevents repeated
unchanged failed validation while closing, and displays local scoring progress.
The new real-data v6 pair has now completed both arms, including independent
test scoring. Single emits varying forecasts rather than defaults; multi
intentionally selects zero return forecasts while retaining its direction model.
Both remain close to baseline. The subsequent frozen v6 three-pair pilot15
completed single 3/3 and multi 1/3; the two multi failures occurred in features.
Only repetition 1 supplies a complete paired forecasting comparison. Preserve
those failures and keep acceptance14 separate from the pilot results below.

### December 2, 2026: Frozen V6 Three-Pair Pilot Reviewed

The user executed `runs/crsp-paired-15-protocol-v6-pilot/` without framework
changes. Source, driver, dataset bytes, exact image and settings match acceptance14;
the configuration file hash differs only because its dataset snapshot path differs.
All six attempts are retained. The batch took approximately 42.9 minutes.

Primary score is the arithmetic mean of 1/3/5-session all-row MAE divided by the
same-row zero-return MAE, where **1.0 is baseline and lower is better**.

| Repetition | Single status / primary score | Multi status / primary score |
| --- | --- | --- |
| 1 | Completed / 1.005158 | Completed / 1.012035 |
| 2 | Completed / 1.004740 | Failed in features / unavailable |
| 3 | Completed / 0.992699 | Failed in features / unavailable |

Single completed **3/3** and multi **1/3**. Only repetition 1 permits a complete
paired comparison: single has lower horizon-averaged MAE; multi uses 330,301
tokens versus 118,744 (2.782 times). Single's three-run primary mean is 1.000866,
approximately 0.087% worse than zero. Its best run improves by approximately
0.73%, including a 1.43% MAE improvement at five sessions. Do not compare the
three-single mean with the sole completed multi as a matched architecture effect,
or select the best single as evidence of stable improvement.

Both failed multi arms finish features with `status=revise, next_role=features`
after that role becomes finish-only. The controller rejects reopening with
`Revision target features is already finish-only; code work cannot reopen`.
Their global token use is 110,064 and 137,591, below the 600,000 global limit;
role closing and revision routing, rather than global budget exhaustion, stop
these attempts. No test submission or forecasting score exists for either.

Static review also identifies mistakes in agent-authored checks. Repetition 2
expects nonzero volatility for constant geometric growth and applies a blanket
21-close warmup to features with shorter documented requirements. Repetition 3
uses `(rank or -1)`, rejecting a valid cross-sectional rank of 0.0; the saved
smoke result records this as its only failure. Its two later smoke rewrites were
never rerun. Its final handoff incorrectly describes the helper as returning a
list; the actual source returns the documented symbol-to-feature dictionary.
These findings do not establish that every generated helper is correct, but
they do distinguish faulty checks from demonstrated feature implementation bugs.
Raw script output remained withheld, limiting the agent's diagnostic feedback.

All four completed candidates produce varying forecasts and probabilities,
with coverage 1.0 and no evaluator fallback, on identical 749 origins and 22,470
rows per horizon. MSE, direction BCE and accuracy were independently recomputed
from saved predictions. All direction accuracies trail the p=0.5 always-up
baseline. Single BCE improves on ln(2) at every horizon; completed multi BCE
improves at three/five sessions but worsens at one session. Single repetition 3
first fails preflight on string-date subtraction, repairs the helper and then
passes preflight, validation and audit. Its final estimator uses NumPy ridge
with sigmoid calibration on in-fit ridge scores; this is not demonstrated broad
ML/DL model search or out-of-fold calibration.

Observed tokens across **all attempts, including failures**, total 354,778
single and 577,956 multi (932,734 combined). This includes early failed multi
arms and must not be presented as the cost of three completed multi runs.
Token counts are not billing estimates. All recorded model usage is known.

Offline evidence is in the local `review_pilot.py` and `pilot_review.json` under
pilot15. The review recomputes saved-row metrics, checks immutable source and
protocol evidence, canonicalizes sample/target keys, and verifies original
artifacts remain unchanged. No new API calls or candidate executions were made.
The result is preliminary evidence of lower completion reliability for this
four-role protocol and forecasting performance near zero, rather than a stable
architecture-superiority finding. Keep v6 outcomes frozen. Any subsequent
repair needs a separately versioned protocol and fresh trials; do not selectively
replace the two failed arms or pool acceptance14 silently. The 2015–2024 window
remains reserved.

### December 2, 2026: Frozen V6 Three-Pair Stability Pilot Prepared

Prepared `runs/crsp-paired-15-protocol-v6-pilot/` for three fresh pairs (six
agent runs). Current framework and comparison driver match the completed v6
pair14; frozen source/driver hashes, dataset fingerprint, exact image ID, model,
settings and all budgets were verified identical apart from snapshot paths.
Orders alternate single/multi, multi/single, single/multi. Every arm starts a
fresh agent history/workspace. At preparation time no paid API calls were made
and credentials/Docker were not accessed. The user subsequently executed this
plan; the completed review is recorded above.

Keep v6 fixed during this pilot. Summarize all six attempts: completion/failure
rates and observed resource use unconditionally, forecast metrics conditional
on availability, and intentional baseline selections separately from code
defaults. Primary score remains mean per-horizon relative MAE; report MSE,
direction BCE/accuracy and actual cost alongside it. Preserve failed outcomes,
do not selectively replace arms, and summarize acceptance14 separately from
this new pilot. Three pairs offer preliminary stability evidence, not a strong
architecture-superiority claim; use the observed variation to plan formal
repetitions. The reserved2015–2024 window remains untouched.

### December 2, 2026: Complete V6 Single/Multi Pair Reviewed

The user completed `runs/crsp-paired-14-protocol-v6-full/`. Both arms passed the
current-source fit/JSON/predict preflight, validation, fixed audit and independent
evaluation. No policy corrections, backend errors or candidate execution failures
were recorded. The progress display reached **749/749 test origins** for each arm.
The pair started December 1 at 23:40 and ended December 2 at 00:06 New York time
(04:40–05:06 UTC), about 26 minutes total. The dataset, exact image ID, model,
budgets and reserved final window remained unchanged.

The independent test covers 2012–2014: 22,470 rows per horizon and 67,410 rows
per candidate, with coverage 1.0 and no abstention/evaluator fallback. Samples and
targets match after canonicalizing candidate-defined stock/horizon row ordering.

| Horizon | Zero MAE | Single MAE | Multi MAE |
| --- | --- | --- | --- |
| 1 session | 0.00854199 | 0.00857981 | 0.00854199 |
| 3 sessions | 0.01512970 | 0.01513924 | 0.01512970 |
| 5 sessions | 0.01984297 | 0.01979369 | 0.01984297 |

Primary mean relative MAE was **1.000858 single / 1.000000 multi**, where 1.0 is
the same-row zero baseline. Single was 0.0858% worse on this horizon-averaged
metric, with MAE worse at 1/3 and better at 5. Its MSE was
0.000145826 / 0.000435319 / 0.000713969: worse than zero at 1 and better at 3/5.
Multi's return MAE/MSE exactly matched zero at all horizons.

Single is a real fitted-pipeline observation this time: all return forecasts
are nonzero and both predictions and probabilities vary within each horizon.
Static inspection confirms numeric-return and separate binary direction labels,
with matching string model-state keys. Its fit took 50.33 seconds and the combined
smoke check 50.70 seconds under the 120-second per-job limit. The old feature
unpacking and silent state-key defaults did not recur. Sampled audits and static
review remain limited evidence, not exhaustive proof of model semantics.

Multi's zero returns are an **intentional baseline choice**, not a serialization
bug. Its first candidate had validation MAE above zero at every horizon. Modeling
then set SHRINK=0.0, re-benchmarked/revalidated the new hash and explicitly
disclosed that choice in final review. Direction probabilities still vary and
use their separately trained classifier. The joint zero-return/0.5-probability
warning does not apply because its probabilities are not constant 0.5. Do not
claim learned return-forecast skill from matching the zero baseline.

Direction test metrics, horizons 1/3/5:

- Single BCE: **0.693175 / 0.688564 / 0.684943**; accuracy:
  **50.73% / 55.76% / 57.65%**.
- Multi BCE: **0.693791 / 0.690714 / 0.690114**; accuracy:
  **48.91% / 55.89% / 57.05%**.
- The p=0.5 baseline has BCE ln(2) and always-up accuracy
  **52.23% / 56.34% / 58.23%**. Both candidates trail its accuracy at every horizon;
  BCE improves at 3/5 and slightly worsens at 1. Single's BCE is lower than multi's
  at all horizons. Validation handoff claims are not independent test results.

Single used **8 calls / 10 tools / 75,427 tokens**; multi used
**41 calls / 50 tools / 436,350 tokens**: **5.785x tokens**, not necessarily that
billing ratio because cache pricing differs. Agent-phase wall time was 326.2
versus 384.1 seconds; final scoring took 454.6 versus 392.2 seconds. Both final
pipelines still implement ridge/logistic estimators by hand; the ML image alone
does not establish broad model-family search.

Offline review recomputed MAE, MSE, BCE and accuracy from saved forecasts and
verified canonical sample/target identity, current source/preflight/audit/handoff
hashes, progress completion, known usage and unchanged original artifacts:
**37 checks passed**. See local results_review.json and reproducible
review_results.py in the run directory. Review made no API calls, ran no candidate
code or Docker and changed no framework or original experiment artifacts. The
separate report/ work was untouched.

This completes the requested full single/multi run, not repeated-run stability
or architecture-superiority evidence. A further stability pilot should keep this
v6 source/driver, data, image and settings frozen and retain all outcomes. Do not
pool older protocol versions as identical repetitions or tune toward a preferred
architecture. Keep 2015–2024 reserved.

### December 1, 2026: V6 Pipeline Preflight and Full Experiment Prepared

Implemented **`stage-v6-2026-12-01`** after the user requested a complete new
single/multi run, especially a corrected single workflow. No paid request was
made during implementation; original v5 candidates, failures and interruption
records were preserved.

The existing benchmark_fit tool now runs **fit → JSON state transport → predict
→ prediction-schema checks** in fresh isolated workers on the longest development
training prefix. This catches the v5 pattern where fit swallows a feature error
and returns empty models while predict still fails. Fitted state and prediction
rows stay local. The summary separates fit_wall_seconds from total wall_seconds,
records the failed operation and safe diagnostics, and marks preflight passed
only after both operations and full stock/horizon/probability schema succeed.
Each job retains the same per-job timeout; predict also respects remaining
role/global time after fit. Guidance now asks single/modeling to establish a
minimal pipeline and run this check promptly, before optional exploration, and
to repair helper return-structure mismatches instead of hiding training errors.

Validation failures are recorded against the exact source hash. During closing,
an unchanged failed candidate transitions to validation_failed with only explicit
revise/rejected handoff available. It can no longer repeat the same validation
23 times when source edits are disabled. During normal work, source repair and
revalidation remain available; edits mark prior failure evidence stale. No
approval gate, quota, per-role share or retry limit was relaxed.

The final evaluator now publishes controlled fit/predict/completed phase,
block counts and completed/total origin counts, without targets or metrics.
CLI checkpoints show evaluating after agent submission. A parent-side progress
watcher displays these counts during independent scoring while preserving
captured child output and interruption handling. This output is user/controller
only, outside agent feedback; the same final scoring protocol and metrics remain.

Validation: **184 tests passed, zero skips**, in the isolated baseline environment.
Six new cases reproduce the hidden-training-error feature bug, demonstrate the
corrected fixture completing validation/audit/test, prevent repeated closing
validation failures, reject malformed predict schemas, check remaining predict
deadlines after fit, and verify safe terminal progress. Existing runtime,
privacy, budget, comparison and statistical tests pass. Both mock workflows
completed at `runs/protocol-v6-mock-acceptance-01/`; full output is in tests.log,
and implementation_review.json records verification.

Prepared one new complete real CRSP pair at
`runs/crsp-paired-14-protocol-v6-full/`. It retains the prior dataset, split,
DeepSeek backend/model, exact image ID, 120-second job cap and all budgets.
Only the source/driver protocol and snapshot paths changed. Its frozen framework
hash is `3769259d720d4a4c8f829964fc9845319e21e080337734d3c1a03211706b55a3`;
driver hash is `31ae76b23cf13efa97ebc3cdac270f2d2e422f7332fe2880827b3ea1cd92ff81`.
Initial status was prepared. Preparation accessed no credentials, Docker or API.
The user subsequently completed the pair as recorded above.
V5 original artifact hashes were verified unchanged. The separate report/ work
and reserved 2015–2024 window were untouched. This prepares a fresh generated
single/multi experiment; it does not retroactively repair/rescore the old single
or guarantee future agent success. Keep protocol versions separate in reporting.

### December 1, 2026: V5 Single Rejected; Multi Interrupted During Final Scoring

The user executed `runs/crsp-paired-13-protocol-v5-acceptance/` and pressed Ctrl-C
during multi. Outcomes must be distinguished: **single failed, multi was manually
interrupted**. Neither has final test metrics. Recorded API usage was 75 calls /
561,858 tokens single and 43 calls /410,843 tokens multi: **118 calls and 972,701
tokens** total. All requests had recorded responses; no pending LLM request or
unknown usage is missing from the ledger.

**Single's root cause is generated feature code.** features.py _load returns a
dictionary of per-symbol lists of (date,close) rows. features_at line128 instead
does `dates, closes = dc`, unpacking the entire observation list as two arrays.
This raises `ValueError: too many values to unpack (expected 2)` on ordinary
long histories. pipeline.py fit catches every exception from _training_samples
and replaces the result with empty samples. That hides this feature failure and
allows the fit-only benchmark to pass in 0.407 seconds, with no useful fitted
models established. predict calls features_at outside that catch, exposing the
same failure. This is not a warmup/nullable-feature issue.

The candidate reached finish-only before benchmark/validation. It then called
validate_candidate **23 times on exactly the same source**, each failing in
predict at the same feature line. The controller offered validation repeatedly
although editing was disabled, and the agent eventually selected rejected at
75 calls /561,858 tokens. This repeated-failure closing loop wastes budget;
repeating an unchanged deterministic failure cannot repair it. The v5 minimum
output rule worked as specified: all closing requests admitted 1024 output tokens,
with no tiny-output or protocol-correction failure.

**Multi had finished its agent work.** Diagnosis, features, modeling and auditing
completed. The current-source benchmark passed in 2.120 seconds; validation and
fixed audit passed on unchanged hash
`98c231ecab588c1d32272d99ea5295f2d00128b51f1d14bd9c218254366f3019`.
There were no recorded backend/execution errors or severe/constant-output
validation warnings. Submission was frozen at 04:14:24.587 UTC; Ctrl-C ended the
comparison at 04:15:07.257 UTC, about 43 seconds into independent local evaluation.
The child run.json retains a running checkpoint; comparison interrupted is the
authoritative status. No matching controller Python process remained at review.

The CLI prints Finished multi only after local scoring, so a quiet console after
Starting multi does not establish deadlock. Earlier completed acceptance pairs
spent minutes on this phase. The frozen multi candidate's test quality is still
unknown. Its independent evaluation can be recovered separately with the same
frozen source/image/data/settings and no new LLM calls. Preserve the original
interrupted status and record any additional evaluation compute/results as
recovery, rather than marking the original run retrospectively complete.

Prioritize local evaluation recovery before new paid batches. Further engineering
should stop repeated unchanged failures while closing, exercise fit-to-predict
JSON transport before expensive validation, and show independent-evaluation
progress. Preserve the generated-code failure as an experimental outcome; do
not replace it with a hand-repaired score. The local run_review.json contains
**18 passing artifact/accounting checks**, including identical failed-validation
source hashes and current multi submission/audit/benchmark/handoff identities.
Review used no API, Docker execution, candidate execution or framework edits;
the separate report/ work and reserved 2015–2024 data were untouched.

### December 1, 2026: V5 Live Acceptance Plan Prepared

Prepared `runs/crsp-paired-13-protocol-v5-acceptance/` for one single/multi pair
after confirming current source matches the tested v5 fingerprint. It retains
the v4 dataset, exact image ID, backend and budgets; normalized settings differ
only in snapshot paths and the new256-token minimum closing-output policy.
Protocol, frozen source, configuration and dataset checks passed. Initial status
was prepared; no credentials, Docker or API were accessed during preparation.
The user subsequently executed and interrupted the pair as recorded above.

Next: execute this single acceptance pair and review operational completion,
current-source checks, state-transport behavior and any constant-output
explanations. If no controller defect is found, use the same frozen protocol for
a three-pair stability pilot and retain all agent failures. Distinguish candidate
failures from controller defects; only confirmed controller defects justify a
new protocol rather than silently replacing poor outcomes. No plan implies a
guarantee of completion or forecast improvement; keep2015–2024 reserved.

### December 1, 2026: V5 Closing Admission and Stale Diagnostics Fixed Offline

Following the v4 review, implemented **`stage-v5-2026-12-01`** without changing
past candidates or spending API budget. The work addresses controller behavior;
it does not repair the generated single candidate or guarantee agent compliance.

- **All-role compact closure:** diagnosis/features now receive the same bounded
  closing view as coding roles. It retains authoritative completion state,
  pooled descriptive statistics, recent execution status, bounded handoff
  findings and safe latest-error evidence; source bulk and arbitrary output are
  omitted. The rule uses completion.can_complete rather than assuming every
  role has a pipeline-ready phase. Failed feature checks and explicit handoff
  requirements still apply. Full call/result pairs remain in histories/events.
- **Minimum output admission:** scheduling.finish_min_output_tokens defaults to
  256 and must be positive and no larger than finish_output_tokens. If the next
  closing request cannot admit that output after estimated input, it fails before
  begin_call/provider invocation rather than sending a 14-token handoff. Existing
  input admission, actual usage charging, role/global quotas and correction
  limits remain unchanged. The floor is a practical lower bound, not a promise
  that every verbose response fits or provider token estimates are exact.
- **Explicit stale benchmarks:** benchmark views and controller handoffs include
  current_source. Edits mark old success/failure evidence false. Completion state
  retains historical diagnostics while stating that current benchmark status is
  unknown and directing benchmark_fit. Only failures on matching current source
  produce fit_benchmark_failed; old failures cannot certify new source failure.

Validation: **178 tests passed, zero skips** in the isolated baseline environment.
Four new tests replay the v4 token ledger for diagnosis/features, verify a tiny
closing allocation stops before any paid call or ledger increment, validate
floor configuration, and distinguish current versus stale failed benchmarks.
The replay preserves the 90,000-token role cap while admitting normal handoff
output with compact context. Existing blocked-call tests verify complete error
results remain archived when compact provider context omits those exchanges.

The offline pair at `runs/protocol-v5-mock-acceptance-01/` completed single and
multi, with current-source benchmark evidence. Full test output is in tests.log;
implementation_review.json records the checks and framework fingerprint
`2820ce91f502636403e53b9a35c32b0be8e097fc8af47b37c14f72d59a2b492c`.
V4 original artifact hashes were rechecked unchanged. No new live plan or API
request was made; only trusted synthetic fixtures were executed. The separate
report/ work and reserved 2015–2024 window remain untouched. These offline checks establish
the targeted controller behavior, not live architecture reliability or forecasting
value. Further experimentation should use a new frozen protocol and retain all
earlier failed outcomes.

### December 1, 2026: V4 Acceptance Failed Before Independent Scoring

The user executed `runs/crsp-paired-12-protocol-v4-acceptance/`. Both arms failed;
neither has independent test metrics. Recorded usage was **483,540 single +
88,806 multi = 572,346 tokens**, with all requests accounted for and no unknown
usage. The pair took about 2.25 minutes. Neither failure triggered the new
non-string-state-key error or constant-output confirmation rule.

**Single:** the first benchmark failed after 6.02 worker seconds with
`KeyError: 0` at old pipeline.py line212. fit treated a feature dictionary as a
positional feature vector (`fvec[k]`). The agent subsequently rewrote pipeline.py
at event95, but never reran benchmark_fit or validation/audit on the new source.
It read pipeline.py **31 times**, consuming budget without obtaining new fit
evidence. At 480,090 observed tokens the stage entered finish-only and still
offered benchmark_fit. It instead selected rejected, claiming the old failure
applied to current source. The final source hash differs from the failed
benchmark hash; its current validity is therefore **unknown**, not established
to fail. A separate helper script's zero exit status does not establish this
pipeline's correctness.

The controller correctly reported needs_fit_benchmark, but embedded the old
failed benchmark in completion state without an explicit current_source marker.
That presentation can mislead the agent. The record must distinguish historical
diagnostics from a failed check on unchanged source. No candidate was repaired
or executed during this review.

**Multi:** diagnosis used the sole correction by requesting an unavailable
read_file after closing allowed only finish_stage. Its final request retained
27,797 context characters. With 8,792 role tokens remaining, input admission
estimated 8,778 tokens and allowed just **14 output tokens**. That request was
sent; the provider returned 7,584 input +14 output tokens and stop_reason=length.
No partial tools executed. Correction exhaustion then stopped the run before
features/modeling/audit began. Actual usage stayed below the 90,000-token role
cap; this was not a global 600,000-token overrun.

Diagnosis/features closing still uses ordinary history rather than the compact
coding-role closing view. Together with the positive-only output admission
check, this permits a request too short to contain a usable structured handoff.
These are controller weaknesses separate from the model ignoring offered tools.

Next work before any new paid trial: compact all roles' closing contexts, require
a meaningful minimum output allowance or fail before an unusably small request,
and explicitly mark stale benchmark evidence with recheck guidance. Preserve
hash gates and budgets. Do not rerun this completed plan or silently replace
failed arms. No accuracy comparison can be made from this pair; do not use
validation scores as test scores or assign failed arms zero error.

The local `failure_review.json` and `review_failure.py` reproduce the review;
**14 artifact/accounting checks passed**. Source, image, data, budget and original
artifact identities were checked. Review used no API calls, Docker execution or
generated candidate execution and made no framework edits. The separate report/
work and reserved 2015–2024 window were untouched.

### December 1, 2026: V4 State Contract and Constant-Output Review Added

Implemented **`stage-v4-2026-12-01`**, applying the same rules to single and multi.
No API requests were made, and v3 submissions/results remain unchanged.

The isolated fit worker recursively checks dictionaries, including dictionaries
inside nested lists/tuples, before JSON writes fitted state. All keys must be
strings; integer, boolean, float and null keys are rejected instead of silently
coerced. The fixed worker exception and controlled `non_string_model_state_key`
hint tell agents to use `str(h)` consistently and test a JSON round trip. No
offending key, state value or arbitrary worker output enters model feedback.
The same worker is used by benchmark, validation, audit and final evaluation.
Fit execution failures continue to invalidate approval and remain charged under
the normal execution/time rules; the controller never repairs keys automatically.

Development validation now checks all raw rows per horizon before rounding.
When every raw return prediction is exactly zero and every probability exactly
0.5, `validation_review.constant_output_warnings` records the horizon and count.
Abstained rows are included, and incomplete/no-row summaries do not claim to
establish constant output. The check uses no evaluation-period rows or test
scores. Existing severe-MAE warnings remain separate.

Final single/auditing completion requires explicit `accept_warnings=true` and
a nonempty `review.constant_output_explanation` for these flags. The agent must
describe intentional baseline selection or an acknowledged state/default-path
limitation. Modeling can hand the flagged evidence to auditing without claiming
predictive value. An intentional zero baseline remains permitted and its scores
are retained. Flags persist in controller handoffs and compact closing context;
neither the explanation nor the key check proves that arbitrary learned state
is semantically used correctly.

Validation: **174 tests passed, zero skips**, in the isolated baseline environment
using the documented unittest-discovery command. Six new tests cover nested
non-string keys without data disclosure, rejection in an actual isolated worker,
a string-key learned coefficient surviving the real fit/predict JSON path,
exact raw-row flag boundaries, explicit baseline acceptance and compact-closing
feedback/cost accounting. Existing checks, budgets and score calculations pass.
The offline pair at `runs/protocol-v4-mock-acceptance-01/` completed both workflows;
`tests.log` preserves full-suite output.

Prepared one live acceptance pair at
`runs/crsp-paired-12-protocol-v4-acceptance/` with the same dataset, exact image,
backend and budgets as v3, including the 120-second job timeout. Its frozen
framework hash is
`8125bf952abe9645a1a081eb6217caff4772db765cc7d97cf264fe1737216190`.
Its initial status was prepared; no credentials, Docker or API were accessed in
preparation. The user subsequently executed it, with failures recorded above.
V3 artifact hashes were verified unchanged. The separate report/ work and
reserved 2015–2024 window were untouched. These changes address state transport
and disclosure of uninformative output, not predictive performance; keep all
past outcomes and distinguish protocol versions in subsequent reporting.

### December 1, 2026: Live V3 Acceptance Completed and Reviewed

The user executed `runs/crsp-paired-11-protocol-v3-acceptance/`. Both workflows
completed with the same frozen dataset, image and budgets as earlier protocols.
Final current-source benchmarks took **15.566 seconds single / 14.791 seconds
multi** against the unchanged 120-second job cap. Multi re-benchmarked after
editing its source; final evidence matches that new source hash. Both final
validation/audit hashes are current. Neither arm needed a policy correction or
recorded backend/execution failure. One pair does not establish failure rates.

The independent test again used 749 origins in 2012–2014, with 22,470 rows per
horizon. Coverage was 1.0 with no evaluator fallback or abstention in either arm.

| Horizon | Zero MAE | Single MAE | Multi MAE | Multi relative MAE |
| --- | --- | --- | --- | --- |
| 1 session | 0.00854199 | 0.00854199 | 0.00856379 | 1.002552 |
| 3 sessions | 0.01512970 | 0.01512970 | 0.01513700 | 1.000482 |
| 5 sessions | 0.01984297 | 0.01984297 | 0.01981646 | 0.998664 |

Mean relative MAE was **1.000000 single / 1.000566 multi** (baseline=1).
Multi was worse by 0.0566% on this primary metric, with mixed secondary metrics:
MSE was better at horizons 3/5 and worse at 1. Multi BCE was
0.693061 / 0.685546 / 0.680643, below ln(2), while accuracy
50.82% / 56.33% / 58.11% remained below the p=0.5 always-up baseline
52.23% / 56.34% / 58.23%. Do not conflate probability loss with accuracy.

**Single's exact baseline tie is a generated-code defect.** All 67,410 return
forecasts are exactly 0 and all probabilities exactly 0.5. In submission/pipeline.py,
fit writes `state["h"][int(h)]`, but the worker saves/loads state as JSON.
Object keys therefore become strings. predict still calls
`state.get("h", {}).get(int(h), {})`, misses every fitted horizon model and
emits its internal default path. Its explicit fallback flag remains false:
these defaults come from candidate code, not evaluator fallback. Numeric
return/direction targets in fit do not establish that predict uses learned state.
The final agent review acknowledged an uninformative baseline but missed this
cause. Static inspection plus a toy JSON round-trip established the key mismatch
without executing candidate code. Preserve its completed status and measured
metrics; do not retroactively replace them with repaired forecasts.

Single used **53 calls / 56 tools / 496,276 tokens**; multi used
**47 calls / 57 tools / 461,039 tokens**. Multi used 0.929x tokens (7.10% fewer),
but agent-phase wall time was longer: 394.1 versus 266.0 seconds. Final scoring
added 407.9 versus 392.2 seconds; the whole pair took 24.37 minutes. Both candidates
still use hand-written estimators. This is one v3 pair and does not support a
stable architecture/cost conclusion or a claim of effective learned single-agent
forecasting.

Offline review recomputed MAE, MSE, BCE and accuracy from saved rows, verified
identical samples/targets and current submission/audit/benchmark/handoff hashes,
protocol/data/image identities and unchanged original artifacts: **30 checks
passed**. See local
`runs/crsp-paired-11-protocol-v3-acceptance/acceptance_review.json`. No API request,
Docker execution, candidate repair, framework change or report/ edit occurred
during review. The benchmark/structural audit do not guarantee model semantics.
Before further batches, decide whether explicit JSON string-key guidance and
state-transport checks belong in a new protocol. Keep all observed defects and
prior failures, report versions separately, and keep 2015–2024 reserved.

### December 1, 2026: Closing Phases and Development Fit Benchmark Implemented

Implemented protocol **`stage-v3-2026-12-01`** after the user approved the pilot10
follow-up. No paid API requests were made, no old candidate was repaired, and
no failed/interrupted experiment was converted into success.

Closing now follows authoritative source-specific phases: pending fit benchmark,
pending validation, pending audit for final roles, then ready for handoff. Only
the next check and `finish_stage` are offered. Until ready, the finish schema
allows only revise/rejected; runtime gates still reject fabricated completion.
Missing candidate code and a failed current benchmark permit only explicit
revision/rejection while closing. Normal work can still repair and recheck code.
Ready stages offer only finish_stage, which the agent must call explicitly.

Compact closing context is used during pending checks as well as final handoff.
It retains phase, pending tool, current validation and warning evidence, benchmark
status, bounded earlier handoff findings and the last tool error, without claiming
that pending checks passed or partial code reads were a full review. Closing
reserves adapt to the outstanding essential calls plus handoff (minimum remains
the configured two). Actual LLM/tool/time costs and correction counts still use
the existing cumulative role/global ceilings; no extra retry pool was added.

Added **benchmark_fit**: fit executes in a fresh worker through the existing
executor on the longest development training prefix, through validation_end for
walk-forward or train_end for fixed-fit. It uses the unchanged per-job timeout
and any tighter remaining role/global time. Only hash, counts, timing and safe
failure diagnostics reach the LLM. Fitted state and arbitrary output stay local.
The result is stored in controller_fit_benchmark.json and events. A successful
benchmark on unchanged source is required before completed modeling/auditing/
single handoff; failed reruns and source edits invalidate reuse. Current benchmark
evidence is attached to controller handoffs.

The benchmark is deliberately development-only. It checks the first full
development-prefix refit without exposing evaluation-period rows, but cannot
guarantee later runtime on growing histories. Wall timing includes worker setup,
fit and state serialization; it is not a CPU profile. A 50%-of-effective-deadline
flag recommends margin. Agents now receive configured CPU, memory and per-job
limits in task.json and guidance to bound training origins/lookback or avoid
repeated full-history feature loops. The framework does not silently rewrite
their training algorithms or raise limits.

Validation: **168 tests passed, zero skips**, using the isolated baseline
environment and the existing unittest-discovery command. Nine new cases cover
development/fixed-fit cutoffs, hidden model state/output, timeout handling,
source invalidation and failed repeat, budget-limited deadlines, a trusted
fixture in a real isolated worker, dynamic closing reserves, ordered checks and
a pilot10-style rejected-read recovery. The mock pair at
`runs/protocol-v3-mock-acceptance-02/` completed both workflows with current-source
benchmark and validation/audit evidence (`tests.log` preserves full output).

A Codex server restart interrupted the first full-test invocation and the earlier
offline mock attempt01 during final evaluation. Those mock checkpoints remain
unchanged with a separate interruption note; they are not live-agent failures.
After checking that no matching processes survived, the incomplete offline checks
were rerun to completion in the new mock directory.

Prepared **one** live pair at `runs/crsp-paired-11-protocol-v3-acceptance/`, with
the same data, image ID, backend, 120-second job cap and all global/role budgets
as pilot10. The newly frozen framework hash is
`de767f78636c23ffcd2632bce743776bdaa2075f01c347bb1f83092a7f14c652`.
Its initial status was prepared; preparation used no credentials, Docker or API.
The user subsequently executed the pair as recorded above.
Pilot10 artifact hashes were verified unchanged. Reserved2015–2024 data and the
separate report/ work were untouched. Validate live v3 behavior on this one pair
before scheduling a larger batch, and report protocol versions separately.

### December 1, 2026: V2 Pilot10 Interrupted After Two Failures

The user ran `runs/crsp-paired-10-protocol-v2-pilot/` and stopped it with Ctrl-C
during repetition2 multi. Of six planned runs, **two failed, one was interrupted,
three never started, and zero completed**. Interrupted and unstarted arms must
not be counted as agent failures. No started arm has independent test metrics;
do not substitute validation scores or assign zero forecast error.

- **Repetition1 single:** validation and the fixed audit passed on the submitted
  source, and the agent stage completed. The final evaluator then timed out its
  fit job at 120.066 seconds (`timed_out=true`, returncode -9). Validation's last
  fit cutoff was 2010-12-31; final evaluation first refits through 2011-12-30 on
  a larger prefix. Static code regenerates features at many historical origins
  and runs repeated pure-Python Huber/logistic fits with four-fold calibration.
  This likely contributes to scaling cost; no execution profiling was performed,
  so the precise expensive code path is not established. Increasing the global
  token or evaluation wall budget would not change the 120-second per-job cap.
- **Repetition1 multi:** modeling validated hash `9ae5579f...`, then rewrote
  pipeline.py without revalidation. A source read attempted after finish-only
  consumed its sole policy correction (event189). It then attempted completed
  with the stale validation (event193). The current-source gate correctly blocked
  that submission and the second violation exhausted corrections. This was not
  global token exhaustion: 345,666/600,000 total and 243,931/270,000 modeling
  tokens were observed. Auditing and independent test evaluation were not reached.
- **Repetition2 multi:** manually interrupted during request27, after26 recorded
  responses. The comparison's `interrupted` status is authoritative; child
  run.json still shows its last `running` checkpoint. No matching controller
  Python process remained when reviewed. The pending API request may incur
  charges absent from the saved usage ledger.

Recorded tokens were 86,430 single1 + 345,666 multi1 + 194,124 partial multi2 =
**626,220**. This is a lower bound on provider usage because the interrupted
request has no response record. Both original failed arms remain failed; no
candidate source, protocol or saved score was changed. See local
`runs/crsp-paired-10-protocol-v2-pilot/failure_review.json` for evidence and five
passing artifact checks. Review made no API calls and executed no candidate code.

The comparison cannot resume or be executed again in place. Before another paid
batch, consider explicit closing phases: stale source permits validation or
honest revise/reject, while completed requires current validation. Also expose
development-only longest-prefix fit timing and CPU/sample-size guidance so agents
can address expensive training before submission. Those checks cannot guarantee
future-prefix runtime. If changing job timeouts, apply the same settings to both
arms and record a new protocol. Preserve existing outcomes and avoid selective
replacement until success. No implementation changes were made during this review;
the separate `report/` directory and reserved2015–2024 data were untouched.

### December 1, 2026: Live Stage-v2 Acceptance Completed

The user executed `runs/crsp-paired-09-protocol-v2-acceptance/`. Both arms completed
with the frozen v2 framework, prior dataset, exact image ID and unchanged budgets.
The independent test used the same 749 origins in 2012–2014, 22,470 stock/origin
rows per horizon. Both arms had full coverage and no fallback. Start/end UTC
timestamps are December 2; both fall on December 1 in New York.

| Horizon | Zero MAE | Single MAE | Multi MAE | Multi MAE gain over zero |
| --- | --- | --- | --- | --- |
| 1 session | 0.00854199 | 0.00855706 | 0.00853590 | 0.071% |
| 3 sessions | 0.01512970 | 0.01513705 | 0.01509785 | 0.211% |
| 5 sessions | 0.01984297 | 0.01977177 | 0.01976574 | 0.389% |

Mean relative MAE was **0.999554 single / 0.997763 multi**, corresponding to
0.045% / 0.224% average relative improvement over zero. Multi also had lower
MSE than single and zero at each horizon. These are small descriptive differences
from one pair; do not infer stable multi-agent superiority.

Single used **22 LLM calls, 24 tool calls and 166,711 tokens**; multi used
**45 calls, 59 tools and 419,837 tokens** (2.518x tokens). Agent-phase time was
169.4 versus 850.7 seconds; final evaluation added 361.3 versus 674.1 seconds.
The complete pair took about 34.3 minutes. All usage was known and both arms
remained within the original ceilings.

The new gate was exercised in the live run: multi modeling attempted completion
on stale validation (event194). One charged correction required validation of
the edited source (event198), followed by successful handoff (event203). Final
auditing accepted that unchanged hash. No response-truncation recovery was
exercised here, so its live-provider behavior remains unverified. Both arms
provided explicit semantic-review attestations and current controller evidence;
neither had severe current validation warnings.

Static inspection confirms numeric-return regression labels in both candidates.
Multi has a separate logistic classifier and correctly converts its percent-scale
regression predictions back to decimal returns. Both candidates still use
hand-written standard-library estimators. Single uses an uncalibrated normal-CDF
probability mapping; its helper already returns volatility standard deviations,
but pipeline.py takes their square roots again. This affects its feature,
probability and risk scaling. Record this generated-code limitation without
repairing the submitted candidate or rewriting its score.

Direction accuracy was single **51.68% / 52.98% / 53.99%** and multi
**50.64% / 56.07% / 57.76%**, versus the p=0.5 always-up baseline
**52.23% / 56.34% / 58.23%**. Neither beat that accuracy baseline. Both had BCE
below ln(2) on test; probability loss and threshold accuracy are different
measures and should be reported separately.

Offline review recomputed MAE, MSE, BCE and accuracy from saved predictions and
verified identical samples/targets, source hashes, current audit/handoff hashes,
protocol/data/image identities and unchanged original artifacts: **27 checks
passed**. See `runs/crsp-paired-09-protocol-v2-acceptance/acceptance_review.json`.
Review made no API calls, did not execute candidate code, and did not change the
framework or separate `report/` work. Further repetition should use this frozen
protocol and retain all attempts; do not pool prior protocol versions as identical
trials. Keep 2015–2024 reserved.

### December 1, 2026: Stage Protocol v2 Implemented and Tested Offline

Implemented `stage-v2-2026-12-01` after reviewing the three-pair pilot. No paid
API requests were made and no original candidate was repaired or rescored.

- **Bounded protocol recovery:** normal-mode text-only replies now receive one
  correction to call a tool or explicitly finish. Confirmed length stops discard
  the entire tool batch and partial native state, then request shorter complete
  content. Recovery requires a tool call, retains mandatory validation/audit
  tools, and charges every request's usage. Normal and closing corrections share
  the existing cumulative per-role `max_policy_corrections` allowance (default 1),
  including revisions. Exhaustion still fails; no budgets were increased.
- **Backend diagnostics:** OpenAI-compatible and Anthropic adapters classify
  truncation before tool parsing. Chat errors separately identify invalid tool
  JSON and invalid response schema; usage remains charged. Unconfirmed malformed
  responses, unknown usage, refusals and network failures are not retried. Raw
  malformed arguments are not copied into error messages or continuation state.
- **Current validation handoffs:** modeling cannot complete on stale source.
  Controller-produced handoff evidence binds the hash and metrics to the actual
  candidate. Summary reads mark old evidence `current_source=false`; final audit
  hash checks remain mandatory. Failed validation still invalidates approval.
- **Explicit model review:** final auditing/single completion requires short
  descriptions of the actual numeric-return target path, separate binary
  direction-label path, and current validation assessment. Development all-row
  MAE above twice zero or the best prior validation on the same fixed samples
  generates warnings, retaining the prior reference across repeated validation.
  Warnings require explicit acceptance and an explanation, or revision/rejection.
  Compact finalization includes the current metrics and warning evidence.

These target-review fields are recorded agent attestations, not automated proof
that arbitrary generated code uses correct labels. The 2x warning threshold is
a diagnostic rule, not a significance test or a requirement to beat baseline.
Poor completed models remain observed outcomes rather than being silently
replaced. Existing sampled structural audit scope is unchanged.

Validation: **159 tests passed, zero skips** in the isolated baseline environment:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  runs/dev-baseline-suite-20261201-01/env/bin/python -m unittest discover -s tests -q
```

New tests replay missing tool calls, complete/partial truncated batches,
cumulative correction exhaustion, global-call limits, charged parse failures,
refusal handling, stale validation, authoritative handoff metrics, explicit
warning decisions, and retained warnings in compact finalization. The trusted
synthetic mock pair at `runs/protocol-v2-mock-acceptance-01/` completed both arms.

Prepared **one** live acceptance pair at
`runs/crsp-paired-09-protocol-v2-acceptance/` with the same data fingerprint,
exact image ID, backend and budgets as pilot08. Its framework fingerprint is
`021d813cb21b833fe47c127a8c41c96d115fb1a0ae5ce153e834a0786bc9de77`.
Only the source protocol and snapshot paths changed. Preparation used no
credentials, Docker or API; the user subsequently executed this pair as recorded
above. Original pilot08 artifact
hashes were rechecked unchanged; the separate `report/` directory was untouched.

### December 1, 2026: Three-Pair Agent Pilot Reviewed

The user executed `runs/crsp-paired-08-ml-pilot/` with unchanged frozen framework,
dataset, budgets and the acceptance Docker image. Local start/end times were
December 1 (UTC timestamps extend into December 2). The review made no API calls
and did not execute generated candidate code. See `pilot_review.json` and its
reproducible `review_pilot.py` in that run directory. All 24 checks passed,
covering protocol/data/source/image identities, completed-submission hashes,
current fixed audits, saved metric agreement and unchanged original artifacts.

The primary summary below averages per-horizon all-row MAE divided by the
same-row zero-return MAE. A value of 1.0 matches zero; lower is better.

| Repetition | Single status / relative MAE | Multi status / relative MAE |
| --- | --- | --- |
| 1 | Completed / 0.995693 | Failed / unavailable |
| 2 | Completed / 1.037592 | Failed / unavailable |
| 3 | Completed / 0.995357 | Completed / 15.940136 |

- **Multi repetition 1:** modeling returned plain text without a tool call or
  `finish_stage`. The normal-mode runner failed immediately; its bounded
  correction applies only in finish-only mode. This was not token exhaustion:
  modeling used 161,749/270,000 tokens and the whole run 261,013/600,000.
- **Multi repetition 2:** diagnosis failed while parsing a backend response to
  a forced `finish_stage` request. Output consumed exactly its 1,024-token cap.
  Truncated tool arguments are plausible, but the raw invalid response and stop
  reason were not retained, so the exact parsing cause is unconfirmed.
- **Multi repetition 3:** modeling's last rewrite fitted return regression to
  binary direction labels instead of numeric returns. Multiplying the fitted
  scores by 0.40 produced return forecasts around 0.20. Its handoff cited an
  older validation hash. Auditing revalidated the final source and observed
  severe development MAE degradation, but still submitted it. Fixed audit passed
  its sampled causality, schema and repeatability checks; those checks do not
  establish target correctness or forecasting quality. Test MAE was
  0.200831/0.208335/0.209134 for horizons 1/3/5 versus zero baseline
  0.008542/0.015130/0.019843. Keep this completed bad outcome in the results.

Single used 1,500,678 tokens across all attempts (mean 500,226); multi used
815,821 (mean 271,940), with two early failures. The lower unconditional multi
cost is not evidence of efficiency. Single's completed-run mean relative MAE
was 1.009547, so even its average did not beat zero. Multi has only one completed
accuracy observation, and there is only one complete pair; repeated-pair
performance variance cannot be estimated from this pilot.

Pause formal API expansion. Before a new versioned pilot, address bounded
normal-mode protocol recovery, response-stop/parse diagnostics, handoffs tied to
current validated source, and development-only checks that distinguish numeric
return labels from direction labels and surface severe validation regressions.
Retain the original failures and submitted code; do not retry only failed arms
or retroactively repair their scores. Keep the 2015–2024 window reserved and
acceptance07 separate. Framework code and the separate `report/` directory were
not modified during this review.

### December 1, 2026: Baseline, Corruption and Reliability Pilots Completed

Ran the newly merged evaluation modules at source commit `e7d64b2` without LLM
requests. Results are local at `runs/dev-baseline-suite-20261201-01/`; start with
`overview.json`, `results.json`, each case's `summary.md`, and `analysis/`.
Frozen source, entry points, normalized config, dataset fingerprints, dependency
lock and the declared scenario plan are preserved alongside the outputs. All
input hashes and original agent-report hashes were verified after execution.
The separate report-writing directory was not modified.

Installed an isolated environment under the run directory using NumPy 2.2.6,
SciPy 1.15.3, scikit-learn 1.6.1 and LightGBM 4.6.0. The existing WRDS environment
was left unchanged. All **145 tests passed with zero skips** (`tests.log`).
No new live agent experiment was run; `crsp-paired-06` remains prepared.

Three development scenarios used the same 30-stock panel, yearly refits,
2008–2011 validation folds and 749 test origins in 2012–2014, for horizons 1/3/5:

- Clean inputs.
- Outliers: 1% stock/session event probability, 20% positive/negative input spikes.
- Stale quotes: 2% event probability, five-session frozen-quote runs. Overlapping
  events mean these rates are not exact fractions of all changed observations.

Corruptions start after validation_end; controller scoring targets remain clean.
Later walk-forward refits construct training labels from the observed input
levels, so those training labels can also reflect corruption. Each case scored
23 unique configurations from zero, historical mean, ridge, histogram gradient
boosting and LightGBM: the relevant 16 grid configurations, default/fixed
configurations and four seeded random samples. AR, random forest and DL were
outside this pilot. Across cases there were **69 configuration/scenario
evaluations and 2,268 recorded regression/classification fits**. Computation used
single-thread BLAS/OpenMP per process, with three baseline cases in parallel.
All model selections used validation scores, which matched across scenarios.

The metric below is MAE divided by zero-return MAE on identical rows, averaged
over horizons; 1 is the baseline and lower is better.

| Selection method | Configuration | Clean | Outliers | Stale quotes |
| --- | --- | ---: | ---: | ---: |
| Zero return | zero | 1.000000 | 1.000000 | 1.000000 |
| Fixed pipeline | ridge, alpha 100 | 0.997582 | 1.022081 | 0.997943 |
| Best default model, chosen on validation | expanding historical mean | 0.993772 | 0.993591 | 0.993776 |
| Grid search, chosen on validation | ridge, alpha 10000 | 0.995784 | 1.013598 | 0.996093 |
| Four-sample random search, chosen on validation | mean, 162-session window | 1.000558 | 1.000630 | 1.000673 |

For descriptive reference, original pair 04 single/multi scored 1.001159/1.001416
on the clean task. Their original reports were copied privately and left intact.
These historical agent runs used their original image/protocol; this is not an
equal-compute comparison against the newly added local non-agent ML pipeline.
The clean best-default and grid-search results correspond to about 0.623% and
0.422% lower MAE than zero, respectively. No significance estimate was produced
for those two selected-method improvements in this pilot.

Completed five dependence-aware comparisons, with 2,000 circular block-bootstrap
draws per horizon: random search vs zero, fixed ridge vs zero, old single 04 vs
multi 04, and each old agent vs random search. All reported 95% MAE intervals
included zero; all MAE DM p-values exceeded 0.05. Single-vs-multi p-values were
0.692/0.186/0.598 for 1/3/5 sessions. These exploratory comparisons have no
multiple-testing correction and do not demonstrate equivalence or superiority.

Completed reliability analyses in all three scenarios for the predeclared
random-search primary, selected on clean validation (`mean(window=162)`). At
target coverage 80%, the within-day volatility rank achieved exactly 80% in the
clean case, with matched-zero relative MAE 0.999493/0.995397/0.991613. The random
control gave 1.000792/1.001057/1.001332 at approximately 80% coverage. Raw absolute
volatility thresholds retained about 98.7% instead, illustrating regime-related
coverage drift. These are descriptive results for one primary model/one seed,
without selective-score uncertainty intervals or evidence of agent confidence
calibration. Model disagreement refers to numerical forecasters, not LLM roles.

All three baseline cases and eight analysis jobs completed. **Paid API calls: 0.**
The balanced-universe/survivorship limitation remains, the reserved 2015–2024
window was untouched, and no choices were tuned against the new test results.
Next: run the full family/search protocol and repeated agent comparisons under
a declared shared ML environment, then validate reliability conclusions with
appropriate uncertainty and fixed scenarios.

### December 1, 2026: Shared-ML-Image Acceptance Pair

Created `configs/deepseek_crsp_dev_ml.toml`, retaining the existing DeepSeek,
development data and resource settings while selecting `forecast-ml:2026.11`.
Prepared and verified `runs/crsp-paired-07-ml-acceptance/` with one single/multi
pair. Preparation made zero API calls. The user subsequently built the image and
executed the pair; both conditions completed, as recorded below.
This is the environment acceptance stage, before pilot variance estimation and
formal repetitions. Plan 06 retains its earlier frozen standard-library image;
it is not the new ML-environment acceptance plan.

Review artifact: `runs/crsp-paired-07-ml-acceptance/acceptance_review.json`.
Frozen inputs, identical configurations except mode, matching image IDs,
identical scoring rows/targets, recomputed metrics, and the validated/audited/
submitted hashes were verified. Both used image ID
`sha256:9bb821fbc7def8e4e53595ddc892d750c830256966c2f467a28a06cfdc4ca78a`.
The fixed sampled audits passed; multi used the compact finalization view once.
All 67,410 test rows had probabilities; coverage was 100% with no abstention or
operational fallback. The original reports and submitted code remain unchanged.

| Horizon | Zero MAE | Single MAE | Multi MAE | Single BCE | Multi BCE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 session | 0.008541989 | 0.008525244 | 0.008541989 | 0.692883 | 0.693025 |
| 3 sessions | 0.015129702 | 0.015004819 | 0.015129702 | 0.692131 | 0.688697 |
| 5 sessions | 0.019842965 | 0.019585671 | 0.019842511 | 0.691842 | 0.685513 |

Single's MAE improved over zero by 0.196%/0.825%/1.297%. Multi selected zero
point forecasts on every 1/3-session row and was nearly tied with zero at 5.
This is its own internal model selection, not controller fallback. Multi's
3/5-session direction accuracy was 56.34%/58.23%, but it predicted up on every
row, exactly matching always-up accuracy. BCE below 0.693147 can reflect a
learned class prior and does not alone demonstrate useful direction discrimination.

Single used 15 LLM calls, 17 tools and 138,228 tokens; multi used 52 calls,
67 tools and 473,915 tokens. Agent workflow times were 308.4/307.6 seconds;
independent final scoring took 398.5/344.6 seconds. The pair took 22.7 minutes.
Tokens differ by 3.43 times despite identical ceilings; this is not a dollar-cost
estimate. The shared ML image was used, but final source imports show only
standard-library helpers, so this acceptance does not demonstrate broad ML/DL
search or use of scikit-learn/LightGBM in the submitted models.

Offline comparisons (2,000 circular block-bootstrap draws per horizon) cover
single vs multi and each vs zero. For the single-vs-multi fixed forecasts, MAE
95% intervals favoured single at every horizon; DM p-values were
0.0279/0.000737/0.000263. These are exploratory time-axis comparisons without
multiple-testing correction. They do not capture variation across fresh agent
workflows and cannot establish stable architecture superiority from one pair.

Static inspection also found candidate-code issues that the sampled audit does
not cover. Multi appends samples by stock, then splits their array indices for
its claimed time CV without globally sorting by date. Its training r20 uses a
21-session ratio while the inference helper uses 20. The external fit cutoff
and independent test labels remain respected; the outer test scores are still
the observed scores of that candidate. Do not certify its internal CV or full
feature consistency from the fixed audit pass, and do not repair the submitted
candidate retrospectively. These findings belong in code-quality limitations.

Prepared `runs/crsp-paired-08-ml-pilot/` for three fresh single/multi repetitions,
using the same framework/data hashes and exact image ID from pair 07. Order is
single/multi, multi/single, single/multi. All quotas and role shares are unchanged.
Preparation and review made zero additional API requests; the pilot is unexecuted.
It can estimate within-development-task run variability, while the reserved
2015–2024 window remains untouched. No report-writing files were edited.

### Completed in This Continuation

- Added the explicit `features_at(history, origin)` feature contract and mandatory
  fixed `audit_candidate` check. The audit uses interior development origins,
  verifies that future rows actually change, compares full/truncated/perturbed
  feature outputs, and checks prediction schema/repeatability in fresh workers.
  Final completion requires the audited hash to match the validated/frozen source.
  Checks remain sampled development evidence, not exhaustive reliability proof.
- Added `eval/run_comparison.py` with preparation separate from execution. It
  snapshots framework sources, configuration and private data, verifies input
  fingerprints, pins one Docker image for both arms, and runs counterbalanced,
  sequential single/multi pairs in separate controller processes. Failures and
  invalidated attempts are retained; no started comparison is resumable.
- The 107-test suite passed. Added negative tests for future-dependent features, stale audit
  evidence, altered snapshots, mid-run protocol changes, and failed conditions.
  A persisted mock comparison completed both arms at
  `runs/frozen-pair-smoke-01/`; it validates the new driver and audit path only.
- Prepared the initial real-data plan at `runs/crsp-paired-02/` using the 2005–2014 panel.
  This preparation used no credentials, Docker or paid API requests. It contains
  private raw data and must stay local. That plan has now been executed and is
  retained. Plans 03 and 04 were subsequently prepared and executed; plan 04 is the
  first to complete both arms. Started plans cannot be executed again.

Pair 04 ran one single-agent and one multi-agent condition, each with the frozen
600,000-token/80-call global limit. More repetitions and statistical analysis remain
subsequent research work. The earlier CRSP run used different feedback/audit rules
and remains an integration pilot; it is not a valid substitute for the new pair's
multi-agent arm. The reserved 2015–2024 final window is unchanged.

Two additional guards were verified before final preparation: closing corrections
leave mandatory validation/audit tools available, and failed revalidation revokes
earlier approval instead of accepting stale evidence. The unstarted
`crsp-paired-01` preparation was marked superseded; neither preparation made paid
requests. Plan 02 was subsequently executed by the user. Its framework SHA-256 is
`970a19f535b935067feba4943a0b7abb188dcb12dbecbd562aee06977c252178`,
and its private dataset matches the existing CRSP fingerprint
`ff8d078c3cff1748e17753f527934bce83f3fbc7faed3476e152ccd047cc8a4d`.

### November 26, 2026: First Frozen Pair and Controlled Debugging Feedback

`runs/crsp-paired-02/` ended `completed_with_failures`. Single completed validation,
fixed audit, and final scoring using 7 calls and 45,067 tokens. Multi failed after
55 calls and 382,125 tokens, without creating `solution/pipeline.py` or reaching
the audit role. Neither condition exhausted the global token ceiling. Preserve
both records, including resources spent on the failed condition; no multi forecast
score exists and it must not be replaced with a successful zero-baseline result.

The multi failure was an agent development error: its feature helper correctly
returned None for 20-session ranks on a three-session fixture. Authored edge tests
then called `math.isfinite(None)` and compared two None values, raising TypeError.
Features requested revision to modeling; modeling continued debugging the invalid
fixture instead of producing a pipeline and requested a second revision, exceeding
the existing limit of one. Full-pipeline audit calls during feature-only work also
failed because no pipeline existed. The local-only feedback had exposed exception
class/line but insufficient safe type information to identify this mistake easily.

Added exact-template, builtin-type diagnostics for numeric None, incompatible
comparisons, and non-subscriptable values. No raw values or arbitrary error text
are released. Unknown/type-name/value-bearing messages remain withheld. Missing
pipeline validation/audit attempts now return fixed actionable preconditions, and
the feature contract/prompt explicitly describes nullable warmup and compatible
fixtures. Working memory retains the safe hints. Budget and revision limits are
unchanged; this does not convert the failed run into a success.

All **110 tests pass**, including exact safe-type recognition and secret-sentinel
suppression for nonwhitelisted messages. `failure_review.json` adds an aggregate
review beside the original plan; frozen sources, data, protocol and run reports
are unchanged. The next plan, `runs/crsp-paired-03/`, is prepared with the new
feedback rules and zero API calls. Execute both arms under that protocol; do not
rerun only multi and pool it with the older single result. Both plans are
development pilots, and a single pair is insufficient for a general superiority
claim. The reserved final research window remains untouched.

### November 26, 2026: Second Frozen Pair and Package-Aware Evaluation

`runs/crsp-paired-03/` ended `completed_with_failures`. Single completed using
53 calls and 472,620 tokens. Its raw MAE was about 0.005%, 0.005%, and 0.020%
below the same-row zero-return baseline for 1/3/5 sessions, respectively; these
tiny differences have no established statistical significance. Multi failed
after 48 calls and 382,288 tokens, before auditing. Modeling consumed 267,579 of
its 270,000-token role allowance; the next input was rejected even though the
global budget had room. This was not a global token exhaustion.

Unlike pair 02, a pipeline existed. It used `from .features import ...`, which
worked in its package-based local smoke script. The evaluator instead loaded it
as the bare module `candidate_module`, causing ImportError on four validation
attempts. Protected feedback exposed only generic RuntimeError, obscuring the
cause. A separate smoke-test KeyError came from assuming all horizon entries
existed inside the opaque state returned for empty training history. Modeling
also requested revision to itself after entering permanent finish-only mode,
then spent more calls validating unchanged code. Classify this run as affected
by a runtime compatibility defect alongside agent test/closing behavior; it
does not establish that the multi-agent design is intrinsically inferior.

The worker now loads a proper `solution` package and registers modules through
Python's normal importer, supporting relative and absolute local imports with
or without `__init__.py`. Candidate execution failures retain their full output
only in local logs and expose controlled exception class, authored source
locations, failed operation and fixed hints. KeyError may identify only a key
already present in unchanged authored source or public horizons. Failed checks
replace previous successes in compacted memory. Revisions to a finish-only role
now fail immediately instead of reopening a loop that cannot edit code. The
contract clarifies package imports and opaque model-state testing.

All **117 tests pass**, including package-relative fit/predict/features with
namespace and regular packages, dataclasses, safe failure propagation, unknown
key suppression, memory invalidation and the closing revision guard. Tests use
hand-written synthetic fixtures; no live generated code was executed on the host
and no paid API requests were made. Original pair 03 artifacts remain unchanged,
with an aggregate `failure_review.json` beside them. The new protocol is prepared
at `runs/crsp-paired-04/`, with unchanged global/role budgets and zero API calls.
It was unexecuted at preparation; its subsequent results are recorded below.
Run both arms under each snapshot; preserve earlier
failures and do not pool arms across protocol versions. The reserved final
2015–2024 research window remains untouched.

### November 26, 2026: First Fully Completed Real-Data Pair

`runs/crsp-paired-04/` completed both conditions using DeepSeek Flash and Docker
on the local 30-stock CRSP panel. Both submitted candidates passed the fixed
development audit. Review verified frozen input fingerprints, identical configs
except mode, a shared pinned Docker image, identical scoring rows/targets, and
matching validated/audited/frozen source hashes. Recomputing metrics from local
prediction rows reproduced the saved reports. Original artifacts remain unchanged;
aggregate checks and results are in `runs/crsp-paired-04/results_review.json`.
The review made no API calls and executed no candidate code.

The development task's independent test covers 749 origins from January 3, 2012
through December 23, 2014: 22,470 stock/origin forecasts per horizon. MAE is in
decimal-return units; lower is better, and all three columns use identical rows.

| Horizon | Zero-return MAE | Single MAE | Multi MAE |
| --- | ---: | ---: | ---: |
| 1 session | 0.008541989 | 0.008546701 | 0.008548486 |
| 3 sessions | 0.015129702 | 0.015145159 | 0.015159630 |
| 5 sessions | 0.019842965 | 0.019880721 | 0.019872942 |

Both conditions are slightly worse than zero forecasts: single by approximately
0.055%/0.102%/0.190% MAE and multi by 0.076%/0.198%/0.151%. Relative to single,
multi has 0.021%/0.096% higher MAE at 1/3 sessions and 0.039% lower MAE at 5.
These are descriptive differences from one pair, without significance estimates.
Both candidates use authored ridge regression with prediction shrinkage, rather
than a broad ML/DL search. Test coverage is 100% with zero abstentions/fallbacks;
the operational selective-prediction behavior was not exercised in this window.

| Resource | Single | Multi |
| --- | ---: | ---: |
| LLM calls | 17 | 52 |
| Observed tokens | 147,710 | 404,682 |
| Tool calls | 20 | 62 |
| Agent workflow seconds | 285.6 | 461.8 |
| Independent final scoring seconds | 376.9 | 398.0 |
| Controller start to completion minutes | 11.05 | 14.34 |

The full comparison took about 25.4 minutes. Identical resource ceilings did not
produce equal actual use: multi consumed 2.74 times the tokens. Token counts are
not a dollar-cost estimate because provider cache/input/output pricing differs.

Next: add prespecified non-agent ML baselines and explicit model-fit/compute
accounting, freeze the protocol/repetition count, then run counterbalanced pairs
and estimate uncertainty while accounting for temporal/cross-stock dependence.
Define reliability scenarios and validation-only abstention calibration before
evaluating them. Keep the balanced-universe limitation explicit, preserve failed
pairs 02/03 as development history, and leave the 2015–2024 final window untouched.
No new experiment was prepared or launched during that review. At that point,
production code and the last verified 117-test regression result were unchanged.

### November 26, 2026: MSE and Return-Direction Classification

Added MSE alongside MAE/RMSE for raw forecasts, served forecasts, both matched
zero baselines, per-fold reports and risk-coverage curves. MSE is RMSE squared;
its addition cannot improve or reorder the same fixed forecasts relative to RMSE.

Added direction labels `y = int(return > 0)` (zero returns are class 0) and the
`prob_up` prediction field. New live candidates must provide a finite probability
in `[0,1]` for every stock/horizon. Validation, fixed audit and final scoring all
enforce the field; controlled contract errors identify missing/invalid output
without exposing raw data. Probabilities must be trained/calibrated on matured
historical labels and development validation, not final test targets.

Direction scores include binary cross entropy (natural logs; clipping at
`1e-15` and `1-1e-15`) and accuracy at `p >= 0.5`. The no-information direction
baseline predicts 0.5 (cross entropy approximately 0.693147), separate from the
zero-return regression baseline. Raw scores retain candidate probabilities;
served scores exclude abstentions and substitute probability 0.5 for fallback.
Matched baseline rows are reported for each. Legacy rows with missing
probabilities have unavailable scores, with availability counts; neither returns
nor generic risk values are silently converted into probabilities. Partial
availability does not produce a selectively scored cross entropy.

The mock fixture now supplies a constant direction probability estimated from
its matured training labels with Laplace smoothing. It exercises the interface,
not a sophisticated or validated directional strategy. The fixed zero fixture
supplies probability 0.5. No feature-window restriction or frozen model was changed.

Added `eval/rescore_reports.py` for local aggregate rescoring of a saved run or
finished comparison. It records source hashes, refuses existing output files,
does not run candidate code or APIs, and preserves failed-condition status.
Backfilled pair 04 into `runs/crsp-paired-04/metrics_v2.json`:

| Horizon | Zero-return MSE | Single MSE | Multi MSE |
| --- | ---: | ---: | ---: |
| 1 session | 0.000145162554 | 0.000145310403 | 0.000145330118 |
| 3 sessions | 0.000435916346 | 0.000436577613 | 0.000436678537 |
| 5 sessions | 0.000716229690 | 0.000718366962 | 0.000717253653 |

Both remain slightly worse than zero forecasts. Pair 04 contains no `prob_up`
values, so its candidate cross entropy is unavailable; only the explicit 0.5
direction baseline can be scored retrospectively. Existing reports, protocol,
candidate code and accuracy claims remain unchanged. Future paired experiments
need a new frozen protocol containing the probability-output contract.

All **126 tests pass**, including known MSE/BCE values, zero-return labels,
probability bounds/completeness, endpoint clipping, missing/partial availability,
abstention/fallback samples, end-to-end mock probability output, safe contract
feedback, and non-destructive rescoring with failed conditions. This work made no
paid requests and executed no live generated candidate code.

Interpretation of the small predictive differences remains limited: both agents
used price-derived features, authored Ridge models and shrinkage toward zero.
The default Python image has no configured third-party ML/DL stack; this pilot
has not tested a broad model-family search. Those facts motivate richer fixed
baselines/model environments, but do not quantify the cause of weak performance
from a single pair. Preserve the 2015–2024 final window and avoid tuning against
the already inspected development task's 2012–2014 test scores.

### November 26, 2026: Probability-Metric Pair Prepared

Prepared `runs/crsp-paired-05/` with the updated MSE/probability-output protocol.
The plan contains one single/multi pair, the same CRSP development data and
unchanged resource ceilings. Preparation verified frozen inputs and made zero
API requests; neither arm had been executed at preparation. It was subsequently
executed by the user, with the outcome below. Pair 04 remains unchanged; do not substitute
one arm across the two protocol versions. Its MSE already exists in the separate
backfill, so rerunning is needed for new candidate probability forecasts, not MSE.

### November 26, 2026: Pair 05 Pagination Loop and Final-Handoff Budget

`runs/crsp-paired-05/` ended `completed_with_failures`. Single completed using
57 calls and 524,925 tokens. Multi failed using 53 calls and 459,015 tokens;
its audit role had used 142,719 of 150,000 tokens. This was not a global budget
exhaustion or a candidate exception. Modeling had produced and validated a
pipeline with direction probabilities.

Auditing requested 12,000–20,000 characters on nine file reads, exceeding the
8,000-character page limit. That limit was absent from the tool schema and
protected-mode description, while the fixed argument error was hidden behind
generic ValueError feedback. Changing offsets could not fix an oversized page.
One later read was blocked by finish-only policy. The agent then called the
fixed audit, which passed on unchanged validated hash
`95782c8d3f8d2991df011e743aa73e95aacf91019d64ce3da6ca931e09b34761`.
The final explicit handoff never happened: only 7,281 role tokens remained,
and admission still estimated the next input from the previous 9,422-token
prompt. No further request was sent. This combines a tool-feedback deficiency,
repeated invalid agent calls, and an unaffordable final-handoff context.

The fix publishes integer bounds in both read schemas/descriptions and returns
a controlled, actionable range error with character-offset/next_offset guidance.
Working memory retains read failures and paging metadata without discarding
previous successful source previews. Raw data/runtime reports remain blocked.

For finish-only single/auditing roles whose current source has passed validation
and fixed audit, the final request now offers only finish_stage and a compact
controller-evidence view. It records partial source reads without claiming full
code review, and allows acceptance, rejection or revision. The admission estimate
accounts for the intentionally smaller prompt; actual usage, all original caps,
explicit agent submission and the final hash recheck remain enforced. It does
not reopen editing, borrow another role's budget, waive auditing or automatically
complete a run. This policy applies to both conditions in subsequent experiments.

All **132 tests pass**, including pagination recovery with protected data still
blocked, retained read-error memory, finalization from the historical 7,281-token
ledger, no plain-text auto-submission, stale-source rejection, and observed-token
overrun rejection. An offline replay of pair 05's audit history produced a
5,760-character final context with estimated input 3,192 tokens plus 1,024 output
reserve. This fits the old remaining allowance by estimate only; no API request
or live candidate code was executed during this check.

Single's completed test MAE improved over zero by about 0.022%/0.226%/0.304%
for 1/3/5 sessions. Direction BCE was 0.692761/0.687979/0.686775 against 0.693147;
accuracy was 52.43%/56.34%/58.23%. The 3/5-session classifier predicted up on every
row, matching always-up accuracy. The 0.5 baseline predicts up at the documented
tie threshold, so it must not be interpreted as 50% accuracy. No significance
or general predictive edge is established; there is no final multi score.

Keep the full failed pair and its spent resources, with aggregate review in
`runs/crsp-paired-05/failure_review.json`. Prepared `runs/crsp-paired-06/` with
unchanged data/global/role budgets and zero API calls. It is unexecuted; a new
paid comparison must run both arms under this updated protocol. Do not replace
only the failed multi condition or treat the offline replay as a completed run.
The reserved 2015–2024 final research window remains untouched.

## Agreed Research Design

- Predict each stock's cumulative return over the next **1, 3, and 5 trading
  sessions** using models trained on a shared stock panel.
- Compare one agent performing the full workflow with four specialized agents:
  **data diagnosis, feature engineering, modeling, and auditing**.
- Allow every role to write and execute code as well as use shared tools.
- Keep data, underlying LLM, execution environment, and applicable resource limits
  consistent across comparison conditions.
- Evaluate forecasting accuracy and reliability separately. Distinguish withholding
  a forecast from replacing it with a predefined fallback.
- Develop a pipeline once per experimental window, then execute its predictions
  through an independent evaluator. Do not launch a new team per stock per day.

The full planning record is in [PROJECT_DESIGN.md](PROJECT_DESIGN.md). Installation,
execution, data contracts, and implementation limitations are in
[README.md](README.md).

## Completed Implementation

| Component | Current behavior | Main location |
| --- | --- | --- |
| Experiment entry point | Loads configuration, prepares development data, runs agents, freezes a submission, and saves final and baseline reports. | [cli.py](src/forecast_agents/cli.py) |
| Agent loop | Calls the model, executes requested tools, returns results, and requires explicit stage completion. Each role retains its own conversation history. | [runner.py](src/forecast_agents/agents/runner.py) |
| Coordination | Supports single-agent execution and sequential four-role execution, structured handoffs, revision requests, and a revision limit. | [policies.py](src/forecast_agents/orchestration/policies.py) |
| LLM abstraction | Defines common messages, tool calls, usage, and responses. Implements OpenAI-compatible Chat Completions, Anthropic Messages, and a scripted mock. | [llm/](src/forecast_agents/llm) |
| Shared tools | Lists, reads, and writes files; executes Python; validates candidates on historical data; finishes stages. | [workspace.py](src/forecast_agents/tools/workspace.py) |
| Execution and records | Provides local fixture execution and a Docker execution path, process deadlines, a shared budget ledger, and ordered JSONL events. | [runtime/](src/forecast_agents/runtime) |
| Forecasting task | Generates seeded synthetic panels, loads preprocessed JSON panels, defines chronological windows, and checks label maturity. | [panel.py](src/forecast_agents/tasks/panel.py) |
| Independent evaluation | Fits at the training cutoff and predicts from causal history prefixes in fresh workspaces. Checks output completeness and computes per-horizon metrics. | [evaluation/](src/forecast_agents/evaluation) |
| Reproducible settings | Provides mock, OpenAI-compatible, and Anthropic configurations, plus calendar-date split boundaries. | [configs/](configs) |
| CRSP data preparation | Fetches a point-in-time large-cap universe and daily CRSP data from WRDS; builds an anonymized total-return panel with a private symbol map and manifest. | [crsp.py](src/forecast_agents/datasets/crsp.py), [crsp_data.py](scripts/crsp_data.py) |
| Cross-platform execution | Local execution uses rlimits and process groups on POSIX and a job object on Windows; artifacts, tool paths, and candidate hashes are identical across OSes. | [executor.py](src/forecast_agents/runtime/executor.py) |

The mock workflow writes executable feature and pooled ridge-regression code,
runs diagnostics, requests historical validation, and performs syntax smoke
checks. Its tool interactions exercise the same framework used by real agents.
Its behavior is predefined; it does not autonomously choose models or establish
audit quality.

## Verification Snapshot

The initial local verification passed **27 tests** through the standard-library
test runner. The suite is also compatible with pytest. Tests cover session-based
horizons, label maturity, causal observation prefixes, fresh evaluation workspaces,
prediction validation, snapshot integrity, abstention and fallback metrics,
budget exhaustion, timeouts, local imports, and provider tool-call continuation.

Both conditions completed the default offline smoke comparison:

| Condition | Model calls | Tool calls | Outcome |
| --- | --- | --- | --- |
| Single agent mock | 9 | 9 | Completed |
| Four-role mock | 12 | 12 | Completed |

Both deliberately produced the same candidate sources. The call counts describe
scripted orchestration only and do not demonstrate comparative efficiency or
forecasting skill. Mock token usage is synthetic.

Local comparison artifacts are under `runs/smoke-comparison-final/`, including
`comparison.json` and each condition's detailed reports. `runs/` is ignored by
version control; teammates should reproduce these artifacts using the commands
below. This initial snapshot predates the completed live run described next.

### November 25, 2026: First Completed CRSP Development Run

The user completed `runs/deepseek-crsp-dev-01/` with
`configs/deepseek_crsp_dev.toml`: 30 stocks from 2005–2014, four yearly validation
folds in 2008–2011, then yearly refits and daily test origins in 2012–2014. All four
roles returned `completed`. This is a real-data integration pilot, not a controlled
single/multi-agent comparison.

- **Resources:** 44 model calls, 57 charged tool attempts, 322,057 tokens (53.7%
  of 600,000). Agent development took 545.5 seconds and final scoring 494.8 seconds,
  about 17.3 minutes overall. Diagnosis used one bounded policy correction.
- **Data boundary:** `llm_data_access` is `summaries_only`. All seven recorded
  script-result messages withheld stdout/stderr; validation responses contained
  aggregates rather than prediction/target rows. No direct raw-data reads were
  requested. This is a log/implementation check, not a license certification.
- **Submission:** reviewed source hash matches
  `3967a271d8927b434804042732e15d7c85a722e6353271b2624032c7d9386e0d`.
  No model requests followed submission freeze. The candidate uses five causal
  features and ridge regression with cross-sectionally demeaned labels, lambda 60,
  shrinkage 0.7, and a relative-volatility abstention threshold of 2.5.
- **Test coverage:** 749 forecast origins, 22,470 rows per horizon, 67,410 total.
  Per horizon, 21,210 rows were served and 1,260 abstained: coverage 94.39%, no
  fallback. Every abstained row has risk above 3.5, consistent with the code's
  volatility threshold. The audit's explanation that abstention came from early
  fold warmup was not supported: prediction prefixes contain the earlier history.

| Horizon | All-row model MAE | All-row zero MAE | Model MAE increase |
| --- | ---: | ---: | ---: |
| 1 session | 0.008543423 | 0.008541989 | 0.0168% |
| 3 sessions | 0.015133811 | 0.015129702 | 0.0272% |
| 5 sessions | 0.019855924 | 0.019842965 | 0.0653% |

On the identical served subset, MAE increases versus zero are 0.0315%, 0.0639%,
and 0.1130%. These small differences do not establish statistical significance;
no MAE advantage was observed in this test window. Comparing served model MAE with
the all-row zero baseline incorrectly suggests 2–3% gains because different rows
are compared. The generated audit made this mistake and also misinterpreted `raw`
as a model without shrinkage. Its claim of 12/12 better validation cells becomes
3/12 under the matched served-sample comparison.

Added `zero_baseline_served`, `served_count`, and `abstained_count` to future
evaluator reports, and explicit same-sample instructions to tool/agent feedback.
All **95 offline tests pass**, including a case where selecting easier rows creates
a false apparent gain. Historical reports and candidate sources remain unchanged;
`matched_baseline_review.json` derives corrected test/validation comparisons from
existing local rows without model execution or API calls. This change affects
future agent feedback: freeze it and rerun both conditions before claiming a
matched comparison. The 2015–2024 final research window remains untouched.

### November 25, 2026: First Completed Live DeepSeek Synthetic Run

The user completed `runs/deepseek-synthetic-06/` with `configs/deepseek.toml`:
`deepseek-flash`, thinking disabled, four stocks, 120 synthetic sessions, seed 7,
and horizons 1/3/5. Diagnosis, features, modeling, and auditing all returned
`completed`; no revision or policy correction was used. Modeling and auditing
entered enforced finish-only mode and completed within their allocations.

- **Resources:** 63 model calls, 74 tool calls, 461,344 tokens (442,957 input and
  18,387 output), 76.9% of the 600,000-token allowance. The agent phase took 182.1
  seconds; final evaluation took 9.0 seconds, about 191.1 seconds overall.
- **Execution:** Docker image ID
  `sha256:7249d5587b78209a006dc4a3b5340678f84ea729239193aa559962cd8c1fce50`.
  The reviewed submission hash matches `run.json`:
  `4051d7360d0517e88ac7fc060440030beb8a5323baaf83195a2ee7425e27d753`.
  Logs contain four historical validation events and no model requests after
  submission freeze.
- **Candidate:** agent-written pooled ridge regression (`lambda=20`) using six
  causal return/volatility features and per-horizon shrinkage chosen on validation.
  The standardized final test contains 20 forecast origins, 80 predictions per
  horizon (240 total), with coverage 1.0 and fallback rate 0.0.

| Horizon | Test MAE | Zero-return MAE | Relative MAE reduction |
| --- | ---: | ---: | ---: |
| 1 session | 0.008856568 | 0.008983907 | 1.42% |
| 3 sessions | 0.020176281 | 0.020226350 | 0.25% |
| 5 sessions | 0.028842788 | 0.029733954 | 3.00% |

These are single-run synthetic integration results, not evidence of a robust
predictive edge or an advantage over a single agent. No abstention/fallback cases
were exercised. The generated audit also has two limitations: its independent
MAE calculation used 96/88/80 validation examples by horizon while the evaluator
uses a common 80, and its future-poisoning check chose the final visible date,
leaving no future rows to perturb. That check is vacuous despite printing success;
it is not valid evidence of pipeline causality. The evaluator still supplies only
causal prefixes in fresh workspaces. Align audit origin sets and require an
interior-origin perturbation that actually changes rows before stronger claims.

Artifacts are local and ignored by Git: `run.json`, `handoffs.json`,
`test_report.json`, `baseline_report.json`, `events.jsonl`, and `submission/` under
the run directory. Preserve this run; use a new directory for the next condition.

### November 25, 2026: Real-Data Configuration and Summaries-Only Feedback

The user clarified the intended boundary: the LLM calls local tools for
descriptive analysis, while raw observations remain local. This is now enforced
automatically for `data.source = "json"`, rather than relying on model instructions.

- Added `describe_data` for fixed-schema, rounded development-panel statistics
  and `read_validation_summary` for controller-cached aggregate metrics.
- Raw data and runtime-created reports cannot be read into the LLM. Only original
  task/contract snapshots and unchanged agent-written files are readable; hashes
  prevent raw-data copies or patched source from being returned as code. Runtime
  filenames are excluded from agent-visible file inventories.
- Python still loads data and trains models locally. Arbitrary stdout/stderr and
  detailed candidate exceptions stay in local logs. Model feedback includes only
  status, sanitized exception types/known source line locations, and approved
  aggregates. Validation target/prediction rows remain local. Source edits must
  use `write_file`; scripts cannot modify a file and then read that modified text
  back into the LLM.
- Added `configs/deepseek_crsp_dev.toml`: the existing 30-stock, 75,510-row CRSP
  2005–2014 panel, validated fingerprint, four 2008–2011 yearly validation folds
  (51/51/51/50 origins) and three 2012–2014 test blocks (250/252/247 origins).
  Tokens/calls remain 600,000/80. Longer development/evaluation limits account
  for the larger dataset and per-origin Docker jobs. The 2015–2024 final window
  remains untouched.
- All **93 offline tests pass**, including JSON-mode activation, sentinel values
  absent from captured model requests, copied reports/modified source blocked,
  withheld stdout/error values, immutable task snapshots, aggregate-only validation
  feedback, and no post-development data in descriptive summaries.
- The real-data DeepSeek run has not been executed here: this agent session cannot
  access `/var/run/docker.sock`. The user must launch the new config in the terminal
  where the synthetic Docker run succeeded. No raw CRSP observations were sent to
  DeepSeek during this preparation. Technical filtering does not by itself establish
  a vendor-license interpretation for aggregate results.

### November 25, 2026: DeepSeek Integration and Budget Scheduling

- Added `configs/deepseek.toml` for `deepseek-flash` using the OpenAI-compatible
  API, synthetic data, Docker execution, and explicitly disabled thinking.
  The controller can read a git-ignored `key.txt` through `--key-file`; generated
  code does not inherit credentials. The user verified authentication and a
  two-request tool-call continuation using `scripts/check_deepseek.py --probe`.
- The first live synthetic multi-agent attempt reached Docker execution but failed
  during diagnosis: 19 model calls, 103,194 input tokens and 9,061 output tokens,
  exceeding the 100,000 shared observed-token limit. Diagnosis repeatedly expanded
  its probes and never handed off. Input history was charged on each call,
  including cached tokens; this was not a successful forecasting experiment.
- Added refreshed budget notices to every request and focused role instructions.
  Advisory shares are 15% diagnosis, 15% features, 45% modeling, and 25% auditing;
  single-agent mode sees the full shared allowance. Wrap-up reminders preserve
  essential checks and explicit handoffs. These are advisory targets, not forced
  stage acceptance or new allowances on revisions. Global limits remain unchanged.
- The CLI now prints recorded budget usage on success or failure. All **59 offline
  tests pass**, including notice refresh, shared-ledger continuity, and tool-message
  pairing. A new live attempt is still needed to verify end-to-end completion with
  these changes; failed output directories are preserved and cannot be resumed.
- The second attempt completed diagnosis but exhausted 101,520 tokens in 15 calls
  during feature engineering. A direct data read inserted about 32,000 characters
  into the conversation; subsequent requests each used about 20,000 input tokens.
  Budget reminders alone did not address repeated large observations.
- Added paginated file previews (1,000 characters for data, up to 8,000 for other
  text), bounded script observations, and a configurable 12,000-character target
  for model conversation views. Older exchanges are dropped as complete groups;
  current handoffs, recent native tool state, and a deterministic artifact summary
  remain. Full event records and controller histories are retained. The latest
  exchange can exceed the character target, and such cases are logged explicitly.
- All **65 offline tests pass**. Replaying the final request of the failed second
  attempt reduced the conservative context character measure from 77,360 to 10,001;
  this is not a measured live token reduction. The shared 100,000-token limit
  remains unchanged. This environment still cannot resolve the DeepSeek API host,
  so a new live run must verify whether these controls permit completion.
- The third attempt reached modeling but failed after 33 calls and 103,953 tokens:
  diagnosis used 10 calls/28,959 tokens, features 15/48,363, and modeling 8/26,631.
  Modeling repeatedly read task/contract/source without writing a pipeline.
  The first compaction policy discarded operational knowledge: file names alone
  did not tell the model what it had read or which checks had already passed.
- Replaced that summary with deterministic working memory containing observed
  protocol/source previews, recent execution outcomes, and validation evidence.
  Successful edits invalidate old cached pages; observed Python/candidate writes
  carry revisions so old checks remain distinguishable from checks of edited code.
  Report writes outside `solution/` do not invalidate source-check evidence.
  Cached previews describe the last observed read/write, so source changed by a
  script must be read again. The character target is now 32,000. Replaying the
  third trace retains the task, contract, and feature source during modeling.
- The DeepSeek development configuration now allows **300,000 observed tokens and
  60 model calls**, up from 100,000/40. This is a recorded integration-budget change,
  not a matched-budget research result; both comparison conditions must use the
  same updated settings. Completion can omit `next_role`; revisions still require
  an explicit target, and normal role transitions still include auditing.
- All **68 offline tests pass**, including preservation of protocol/check evidence
  through compaction and invalidation of stale source pages. End-to-end live
  completion remains unverified; the local network restriction is unchanged.
- The fourth attempt completed diagnosis, features, and modeling but exhausted
  301,317 tokens after 42 calls during auditing. Usage by role was 37,208, 51,094,
  176,188, and 36,827 tokens respectively. Advisory shares did not reserve enough
  of the original 300,000-token budget for the final audit.
- Added enforced scheduling in `runtime/scheduling.py`. Role allowances partition
  tokens, model calls, tool calls, and active time; revisions reuse the same role
  ledger. Other roles cannot spend the audit allocation. At 80% of tokens/time,
  two remaining calls/tools, or an estimated final-call token reserve, a role
  permanently enters finish-only mode. Only explicit handoff and, for modeling,
  auditing, and single mode, candidate validation remain available. Hidden-tool
  attempts fail before executing any tools from that response; stages are never
  accepted automatically.
- Admission estimates reserve input as well as output tokens. Actual provider
  usage remains authoritative: an unexpected overshoot is charged and fails the
  stage before tool execution. This is an observed limit, not a guaranteed billing
  ceiling. `run.json`, CLI output, and events now include cumulative stage budgets
  for both successful and failed stages. Execution deadlines use the smaller of
  the active role's remaining time and the shared remaining time.
- With user approval, the current integration profile raises the shared limits to
  **600,000 tokens, 80 model calls, 240 tool calls, and 1,800 seconds**. Role token
  allowances are 90,000 diagnosis, 90,000 features, 270,000 modeling, and 150,000
  auditing. Single-agent mode gets the same overall limits and closing policy.
  `[scheduling]` and all derived usage records make this change reviewable.
- All **78 offline tests pass**. Added checks cover audit allocation, cumulative
  revision budgets and paused role clocks, admission without an API call when
  allowance is insufficient, response overshoots, tool restrictions, and permanent
  finish-only mode. Existing single/multi mock experiments still complete and
  produce identical forecasting sources. A new live synthetic run is needed to
  verify complete DeepSeek execution under this policy.
- The fifth attempt stopped at 87,401 tokens/16 calls, rather than exhausting the
  global allowance. The feature agent had written a full predictor instead of a
  compact helper; its smoke test raised `AssertionError`. At 10 of 12 feature
  calls, finish-only activated. The next response nevertheless requested two
  unavailable reads, and the initial strict policy aborted immediately.
- Added explicit provider `tool_choice` support and enabled it only in the current
  non-thinking DeepSeek profile. Closing feature/diagnosis requests name
  `finish_stage`; other closing roles require an offered tool. Thinking-mode
  incompatibility is checked locally for DeepSeek. Other providers retain default
  tool selection unless explicitly configured for this capability.
- A blocked closing batch now receives matching tool-error feedback without any
  tools executing. One correction is permitted by default, charged to existing
  model/token/tool allowances; repeated violations still fail. Plain-text endings
  and invalid handoffs are similarly bounded, and the next correction forces
  handoff when supported. Corrections persist across revisions.
- Feature prompts now exclude trained predictors/model search. A latest observed
  failed Python check prevents a `completed` feature handoff. Unresolved work must
  be repaired or explicitly routed to modeling as `revise`, consuming the normal
  revision limit; it is never silently treated as a passed check. The shared
  600,000-token budget and per-role allocations are unchanged.
- All **85 offline tests pass**, including provider payload mapping, rejection of
  incompatible thinking settings, matching error feedback for the rejected batch,
  bounded correction, and failed-check revision handoff. Real-model end-to-end
  completion is still unverified in this environment.

### November 22, 2026: Cross-Platform Runtime, CRSP Data, and Walk-Forward Evaluation

- **Windows 11, Python 3.13.** 48 tests: 46 pass and 2 symlink tests are skipped
  (no Developer Mode), with both `python -m unittest discover -s tests` and
  `pytest -q`. The new child-process and memory-limit tests fail when the Windows
  job object is disabled, so they test it.
- **Full-size walk-forward dry run.** A fake 10-year extract shaped like the final
  window (100 candidates, 2015-2024) went through `scripts/crsp_data.py build`
  (30 stocks x 2,608 weekday sessions) and a single-mode mock run with the
  `configs/crsp_final_mock.toml` protocol: four validation folds of 52-53 origins
  and three yearly test blocks of 257-260 origins. Local execution on Windows took
  6.3 minutes in total: 56 seconds per validation call and about 4.3 minutes for
  the final test. Docker adds container start-up to every origin, so real-agent
  configs on these windows need larger time budgets than the synthetic examples.
- **Live CRSP data.** Both windows were fetched from WRDS (legacy SIZ tables, which
  end on 2024-12-31) and built: 30 stocks x 2,517 sessions for 2005-2014 and 30 x
  2,516 for 2015-2024. Every panel daily return matches CRSP RET to within 4e-16.
  The 2005-2014 build skipped Wachovia (acquired 2008) and Dell (taken private 2013)
  for incomplete history; the 2015-2024 build skipped none. Each dataset spec records
  its panel's SHA-256, and rebuilding reproduces it. Mock runs completed on both
  windows (multi-agent on 2005-2014, single-agent on 2015-2024), each in about 6.5
  minutes while running in parallel.
- **Not verified.** The suite has not been run on macOS since these changes; POSIX
  code paths changed only to apply rlimits as best effort, to resolve the Docker
  binary path, and to add `-X utf8`. Docker execution remains unverified on every OS.

## Reproduce the Current Progress

Run from the repository root on macOS, Linux, or Windows with Python 3.11 or newer
(see the README for PowerShell syntax). These commands need no API credentials or
third-party packages:

```bash
# Run both mock conditions and save reports. Choose a new output directory.
python eval/run_smoke.py --output-root runs/team-smoke-01

# Run the regression suite without installing development dependencies.
PYTHONPATH=src python -m unittest discover -s tests -v
```

For a normal development environment with package-index access:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

Development-package installation was unavailable in the initial restricted-network
environment, so verification used the offline test entry point.

## Current Limits That Affect Experiments

- **Real execution:** four-role DeepSeek synthetic and CRSP runs have completed in Docker.
  Other real providers, the real single-agent condition, and cross-platform Docker
  operation are not yet verified. Local execution is for trusted mock scripts.
- **Data:** the loader requires a balanced panel, so CRSP panels keep only stocks
  with every session, which biases them toward survivors; final windows need entries
  and exits. Local model code receives total-return indices, while the LLM receives
  summaries; volume, market-cap, and market-index fields remain unused. The legacy SIZ tables end on
  2024-12-31.
- **Models:** the mock demonstrates pooled ridge regression. Broad ML/DL search,
  prebuilt scientific-computing images, and GPU support are not implemented.
- **Evaluation:** walk-forward refits with per-fold and per-year metrics are
  implemented. Controlled corruption scenarios, confidence intervals,
  or the complete ablation matrix.
- **Reliability:** output fields and descriptive metrics exist. The mock risk
  score is an uncalibrated heuristic, and its audit checks syntax only. Useful
  failure detection and threshold calibration remain research work.
- **Budgets:** call/tool limits and time checks exist. Token limits stop work after
  reported usage reaches the limit; the last response can exceed it. Arbitrary
  code can fit multiple models, so exact fit-count matching is not enforced.
- **Operations:** Python jobs are synchronous and bounded. Resuming interrupted
  runs and asynchronous job management are not implemented. Failed runs remain
  failures rather than being converted into successful fallback results.

## Next Steps by Priority

### Priority 0 Verify the Real Execution Path (Initial Multi-Agent Run Complete)

Select one accessible model and a Docker-capable machine. Start with synthetic
data, the existing adapter, and the same model for all four roles. Check tool-call
compatibility, code execution, historical validation, stage handoffs, and submission.

**Completion criteria:** a real-model run completes without scripted mock actions;
generated code executes in Docker; image identity and resource usage are recorded;
final evaluation finishes without exposing test feedback to agents. A timeout or
invalid submission must produce an explicit failed-run record.

**Status (November 25):** completed for DeepSeek synthetic and CRSP development
four-role runs. Next, freeze the corrected comparison feedback and run both
single-agent and multi-agent conditions with identical data, model, budgets, and
executor settings. Successful integration does not establish comparative performance.

### Priority 0 Finalize and Integrate the Data Contract

Confirm CRSP/WRDS access or another approved source, then define the stock universe,
date range, available fields, adjustment convention, and forecast issuance time.
Define how missing observations, entries, exits, and delistings are handled before
relaxing the balanced-panel restriction. Fix chronological development and final
evaluation windows and the rules for label availability.

**Completion criteria:** a small approved panel runs through the baseline and
evaluator; manually checked 1/3/5-session labels match the source convention;
features and labels respect their information cutoffs; restricted data remain
outside version control.

**Status (November 22):** both windows (development 2005–2014, final 2015–2024)
are fetched from WRDS and built, and each dataset spec records its panel's
fingerprint. Next: check a few stocks' returns by hand against an independent
source, and extend the loader for entries, exits, and covariates.

### Priority 1 Establish the First Real Comparison

Build a versioned environment for the selected ML/DL dependencies. Strengthen role
instructions and evidence-based handoffs using development tasks. Implement the
chosen fixed/non-agent baselines and run single-agent and four-role conditions
on paired tasks with the same model, image, data, and resource settings.

**Completion criteria:** configurations and artifacts reproduce the comparison;
valid and failed runs are both counted; per-horizon prediction errors, baseline
results, actual resource consumption, and run-to-run variation are reported.
Freeze prompts and settings before evaluating reserved final tasks.

### Priority 1 Implement Reliability Experiments

Define risk-score direction, candidate reliability signals, operational abstention
and fallback rules, and validation-only calibration. Add controlled input
corruptions with clean evaluation targets and separately specified shift scenarios.

**Completion criteria:** reliability decisions are submitted before final scoring;
thresholds use development data; clean/stressed forecasting and risk-coverage
results are reported separately. Agent judgment disagreement and predictive-model
disagreement are measured as distinct signals.

### Priority 2 Explain the Results with Ablations

Compare feature engineering inside modeling against a separate feature role, and
compare systems with and without auditing. Finalize repetitions and statistical
comparisons that account for overlapping return horizons and cross-stock
dependence. Add more model families or additional providers when
the experiment requires them.

**Completion criteria:** the results identify which role changes affect accuracy,
reliability, and cost, with uncertainty reported under a documented procedure.

## Suggested Team Workstreams

Owners have not been assigned. The following division supports independent work
once the data and pipeline interfaces are agreed:

| Workstream | Focus | Integration handoff |
| --- | --- | --- |
| Data and task protocol | Access, preprocessing, universe rules, targets, and chronological splits. | A documented panel contract and a small approved test dataset. |
| Agent runtime and modeling | Live backend, Docker environment, role instructions, coding loop, and model dependencies. | One real agent workflow that submits an executable pipeline. |
| Evaluation and reliability | Baselines, scoring, calibration, stress scenarios, aggregation, and ablations. | Reproducible reports and a frozen experimental protocol. |

Update this log when a milestone is verified. Record the date, configuration,
command, outcome, and remaining limitations. Update the design record when an
experimental decision changes and the README when execution instructions change.
