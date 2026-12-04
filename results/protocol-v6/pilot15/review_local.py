"""Review saved trial artifacts offline; never import or execute submitted code."""
import ast
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
OUTPUTS = {'review_pilot.py', 'pilot_review.json'}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(path, python_only=False):
    digest = hashlib.sha256()
    files = (p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and (not python_only or p.suffix == '.py'))
    for p in sorted(files, key=lambda f: f.relative_to(path).as_posix()):
        digest.update(p.relative_to(path).as_posix().encode() + b'\0' + p.read_bytes() + b'\0')
    return digest.hexdigest()


originals = {str(p.relative_to(ROOT)): sha(p) for p in ROOT.rglob('*')
             if p.is_file() and p.name not in OUTPUTS}
comparison, protocol = read(ROOT / 'comparison.json'), read(ROOT / 'protocol.json')
acceptance = read(ROOT.parent / 'crsp-paired-14-protocol-v6-full/protocol.json')
config = read(ROOT / 'protocol/execution_config.json')
acceptance_config = read(ROOT.parent / 'crsp-paired-14-protocol-v6-full/protocol/execution_config.json')
# Dataset bytes are checked separately; each snapshot has its own local path.
config['data'].pop('path')
acceptance_config['data'].pop('path')
checks = {
    'protocol_hash': sha(ROOT / 'protocol.json') == comparison['protocol_sha256'],
    'framework_hash': tree(ROOT / 'protocol/src', True) == protocol['framework_sha256'],
    'driver_hash': sha(ROOT / 'protocol/run_comparison.py') == protocol['driver_sha256'],
    'execution_config_hash': sha(ROOT / 'protocol/execution_config.json') == comparison['execution_config_sha256'],
    'dataset_hash': sha(ROOT / 'private/panel.json') == protocol['dataset']['sha256'],
    'acceptance_framework_driver_match': all(protocol[k] == acceptance[k] for k in
                                             ('framework_sha256', 'driver_sha256')),
    'acceptance_settings_match_except_dataset_path': config == acceptance_config,
    'acceptance_dataset_match': protocol['dataset']['sha256'] == acceptance['dataset']['sha256'],
    'six_attempts_retained': len(comparison['runs']) == 6,
}
results, sample_hashes = [], {}
for entry in comparison['runs']:
    path = ROOT / entry['output']
    run = read(path / 'run.json')
    events = [json.loads(line) for line in (path / 'events.jsonl').read_text().splitlines()]
    label = f"repeat-{entry['repetition']:02d}/{entry['mode']}"
    checks[label + ':status'] = run['status'] == entry['status']
    checks[label + ':image'] = run['execution']['resolved_image'] == comparison['resolved_image']
    checks[label + ':known_usage'] = run['budget']['unknown_usage_calls'] == 0
    checks[label + ':requests_accounted'] = (sum(e['event'] == 'model_request' for e in events)
        == sum(e['event'] in {'model_response', 'model_error'} for e in events))
    result = dict(repetition=entry['repetition'], mode=entry['mode'], status=run['status'],
                  error=run.get('error'), budget=run['budget'], stage_budgets=run['stage_budgets'],
                  mean_relative_mae=None, metrics=None,
                  corrections=sum(e['event'] == 'policy_correction' for e in events),
                  model_errors=sum(e['event'] == 'model_error' for e in events),
                  execution_failure_operations=[e['operation'] for e in events
                                                if e['event'] == 'candidate_execution_failure'])
    if run['status'] != 'completed':
        final = [e for e in events if e['event'] == 'stage_finished'][-1]
        result['failure_stage'] = final['role']
        result['final_status'] = final['handoff']['status']
        result['revision_target'] = final['handoff']['next_role']
        checks[label + ':no_test_metrics'] = (entry['metrics'] is None and 'metrics' not in run
                                              and not (path / 'test_report.json').exists())
        checks[label + ':closed_feature_self_revision'] = (
            final['role'] == final['handoff']['next_role'] == 'features'
            and final['handoff']['status'] == 'revise'
            and run['stage_budgets']['features']['finish_only']
            and run['error'] == 'Revision target features is already finish-only; code work cannot reopen')
        results.append(result)
        continue

    report = read(path / 'test_report.json')
    benchmark = read(path / 'workspace/controller_fit_benchmark.json')
    audit = read(path / 'workspace/controller_audit.json')
    handoff = read(path / 'handoffs.json')[-1]
    digest = run['candidate_hash']
    checks[label + ':source_hash'] = tree(path / 'submission') == digest
    checks[label + ':benchmark_hash'] = (benchmark['passed'] and benchmark['prediction_smoke_passed']
        and benchmark['candidate_hash'] == digest == handoff['controller_evidence']['fit_benchmark']['candidate_hash'])
    checks[label + ':audit_hash'] = audit['passed'] and audit['candidate_hash'] == digest
    checks[label + ':handoff_hash'] = (handoff['controller_evidence']['candidate_hash'] == digest
        and handoff['controller_evidence']['validation']['current_source'])
    progress = read(path / 'evaluation_progress.json')
    checks[label + ':progress'] = (progress['phase'] == 'completed'
        and progress['origins_done'] == progress['origins_total'] == len(report['origins']) == 749)
    checks[label + ':reports_match'] = (run['metrics'] == entry['metrics'] and all(
        all(report['metrics'][h].get(k) == v for k, v in metric.items())
        for h, metric in run['metrics'].items()))
    metrics = {}
    for horizon, metric in run['metrics'].items():
        rows = [r for r in report['rows'] if str(r['horizon']) == horizon]
        n = len(rows)
        mae = math.fsum(abs(r['prediction'] - r['target']) for r in rows) / n
        mse = math.fsum((r['prediction'] - r['target']) ** 2 for r in rows) / n
        zero = math.fsum(abs(r['target']) for r in rows) / n
        zero_mse = math.fsum(r['target'] ** 2 for r in rows) / n
        losses, correct = [], 0
        for r in rows:
            y = int(r['target'] > 0)
            p = min(1 - 1e-15, max(1e-15, r['prob_up']))
            losses.append(-(y * math.log(p) + (1 - y) * math.log(1 - p)))
            correct += int((r['prob_up'] >= 0.5) == bool(y))
        bce, accuracy = math.fsum(losses) / n, correct / n
        checks[label + f':h{horizon}:recomputed_metrics'] = all(
            math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12) for a, b in [
                (mae, metric['raw']['mae']), (mse, metric['raw']['mse']),
                (zero, metric['zero_baseline']['mae']), (zero_mse, metric['zero_baseline']['mse']),
                (bce, metric['direction']['raw']['cross_entropy']),
                (accuracy, metric['direction']['raw']['accuracy'])])
        metrics[horizon] = dict(mae=mae, mse=mse, zero_mae=zero, zero_mse=zero_mse,
            relative_mae=mae / zero, cross_entropy=bce, direction_accuracy=accuracy,
            count=n, coverage=metric['coverage'], fallback_rate=metric['fallback_rate'],
            half_probability_baseline=metric['direction']['half_probability_baseline'],
            zero_prediction_count=sum(r['prediction'] == 0 for r in rows),
            half_probability_count=sum(r['prob_up'] == 0.5 for r in rows),
            unique_predictions=len({r['prediction'] for r in rows}),
            unique_probabilities=len({r['prob_up'] for r in rows}))
    targets = {(r['origin'], r['symbol'], r['horizon']): r['target'] for r in report['rows']}
    checks[label + ':unique_sample_keys'] = len(targets) == len(report['rows']) == 67410
    canonical = [[*key, value] for key, value in sorted(targets.items())]
    sample_hashes[label] = hashlib.sha256(json.dumps(canonical, separators=(',', ':')).encode()).hexdigest()
    imports = set()
    for p in (path / 'submission').rglob('*.py'):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Import):
                imports.update(item.name for item in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
    result.update(candidate_hash=digest, metrics=metrics,
        mean_relative_mae=statistics.mean(m['relative_mae'] for m in metrics.values()),
        fit_benchmark=benchmark, test_evaluation_seconds=report['elapsed_seconds'],
        submission_imports=sorted(imports))
    results.append(result)

checks['all_completed_same_samples_targets'] = len(set(sample_hashes.values())) == 1
checks['all_completed_varying_forecasts'] = all(
    all(m['unique_predictions'] > 1 and m['unique_probabilities'] > 1 for m in r['metrics'].values())
    for r in results if r['metrics'] is not None)
summary = {}
for mode in ('single', 'multi'):
    arms = [r for r in results if r['mode'] == mode]
    scores = [r['mean_relative_mae'] for r in arms if r['metrics'] is not None]
    summary[mode] = dict(attempted=len(arms), completed=len(scores), failed=len(arms) - len(scores),
        completion_rate=len(scores) / len(arms), conditional_mean_relative_mae=statistics.mean(scores),
        conditional_sample_sd=statistics.stdev(scores) if len(scores) > 1 else None,
        all_attempt_tokens=sum(r['budget']['total_tokens'] for r in arms),
        all_attempt_llm_calls=sum(r['budget']['llm_calls'] for r in arms),
        all_attempt_tool_calls=sum(r['budget']['tool_calls'] for r in arms),
        completed_attempt_tokens=sum(r['budget']['total_tokens'] for r in arms if r['metrics'] is not None))
paired = []
for repetition in range(1, 4):
    arms = {r['mode']: r for r in results if r['repetition'] == repetition}
    if all(r['metrics'] is not None for r in arms.values()):
        paired.append(dict(repetition=repetition,
            multi_minus_single_relative_mae=arms['multi']['mean_relative_mae'] - arms['single']['mean_relative_mae'],
            token_ratio_multi_over_single=arms['multi']['budget']['total_tokens'] / arms['single']['budget']['total_tokens']))
checks['original_artifacts_unchanged'] = all(sha(ROOT / path) == value for path, value in originals.items())
assert all(checks.values()), {k: v for k, v in checks.items() if not v}
review = dict(review_date_local='2026-12-02',
    method='Saved-row metric recomputation and static source/event inspection. No API calls, candidate execution, repairs or original-artifact modifications.',
    primary_metric='Mean over 1/3/5-session horizons of all-row MAE / same-row zero MAE; zero=1, lower better.',
    summary=summary, complete_pairs=paired, results=results,
    canonical_sample_target_sha256=sample_hashes,
    findings=[
        'Single completed 3/3; multi completed 1/3. Only repetition 1 permits complete paired forecasting comparison. Preserve failures and report acceptance14 separately.',
        'Both multi failures followed feature smoke failure and a revise request targeting their own already finish-only features role. These are role-budget/closing protocol failures, not exhaustion of the global 600k-token budget.',
        'Rep2 smoke incorrectly expects log(1.01) volatility on constant geometric growth; the helper computes standard deviation, approximately zero. Its warmup check also requires all long features unavailable before 21 closes although MA20 needs 20 and cross-sectional rank5 needs 6 closes per symbol.',
        'Rep3 original smoke uses (rank or -1), rejecting valid rank 0.0. Its saved smoke result records exactly that failure. Two later smoke rewrites were not rerun. Final handoff incorrectly describes list output; the actual helper returns the documented symbol-to-feature dictionary. Do not adopt agent diagnosis as fact.',
        'Rep3 single initially failed preflight with string-date subtraction, repaired the helper and passed new preflight, validation and audit. Final pipeline uses NumPy ridge with sigmoid calibration on in-fit ridge scores, not demonstrated broad ML/DL search or out-of-fold calibration.',
        'All four completed candidates emit varying forecasts and probabilities with full coverage and no evaluator fallback. Single rep3 improves horizon-averaged MAE by about 0.73% over zero, but the three-single average is about 0.087% worse. A best-run result is not stable improvement.',
        'All completed direction accuracies trail the p=0.5 always-up baseline at each horizon. Single BCEs improve on ln(2); completed multi BCE worsens at h1 and improves at h3/h5.',
        'Count failed attempts in operational cost. Comparing the three-single mean with the one successful multi as a matched architecture effect would introduce survivorship bias. No architecture-superiority or statistical-significance claim is supported.',
    ], verification=checks, original_artifact_sha256=originals)
(ROOT / 'pilot_review.json').write_text(json.dumps(review, indent=2) + '\n')
print(json.dumps(dict(checks_passed=len(checks), summary=summary, complete_pairs=paired), indent=2))
