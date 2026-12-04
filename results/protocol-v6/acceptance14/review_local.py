"""Offline review of saved forecasts; does not execute submitted code or APIs."""
import ast
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(path, python_only=False):
    digest = hashlib.sha256()
    files = (p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and (not python_only or p.suffix == '.py'))
    for file in sorted(files, key=lambda p: p.relative_to(path).as_posix()):
        digest.update(file.relative_to(path).as_posix().encode() + b'\0' + file.read_bytes() + b'\0')
    return digest.hexdigest()


originals = {str(p.relative_to(ROOT)): sha(p) for p in ROOT.rglob('*') if p.is_file()
             and p.name not in {'results_review.json', 'review_results.py'}}
comparison = read(ROOT / 'comparison.json')
protocol = read(ROOT / 'protocol.json')
checks = {
    'protocol_hash': sha(ROOT / 'protocol.json') == comparison['protocol_sha256'],
    'framework_hash': tree(ROOT / 'protocol/src', True) == protocol['framework_sha256'],
    'driver_hash': sha(ROOT / 'protocol/run_comparison.py') == protocol['driver_sha256'],
    'dataset_hash': sha(ROOT / 'private/panel.json') == protocol['dataset']['sha256'],
    'execution_config_hash': sha(ROOT / 'protocol/execution_config.json') == comparison['execution_config_sha256'],
}
results, samples = {}, {}
for mode in ['single', 'multi']:
    path = ROOT / f'repeat-01/{mode}'
    run, report = read(path / 'run.json'), read(path / 'test_report.json')
    handoff = read(path / 'handoffs.json')[-1]
    audit = read(path / 'workspace/controller_audit.json')
    benchmark = read(path / 'workspace/controller_fit_benchmark.json')
    events = [json.loads(line) for line in (path / 'events.jsonl').read_text().splitlines()]
    digest = run['candidate_hash']
    checks[mode + '_completed'] = run['status'] == 'completed'
    checks[mode + '_source_hash'] = tree(path / 'submission') == digest
    checks[mode + '_audit_hash'] = audit['passed'] and audit['candidate_hash'] == digest
    checks[mode + '_benchmark_hash'] = (benchmark['passed'] and benchmark['prediction_smoke_passed']
        and benchmark['candidate_hash'] == digest == handoff['controller_evidence']['fit_benchmark']['candidate_hash'])
    checks[mode + '_handoff_hash'] = (handoff['controller_evidence']['candidate_hash'] == digest
                                     and handoff['controller_evidence']['validation']['current_source'])
    checks[mode + '_image'] = run['execution']['resolved_image'] == comparison['resolved_image']
    checks[mode + '_metric_reports_match'] = all(
        all(report['metrics'][h][key] == value for key, value in metric.items())
        for h, metric in run['metrics'].items())
    checks[mode + '_known_usage'] = run['budget']['unknown_usage_calls'] == 0
    checks[mode + '_requests_accounted'] = (sum(e['event'] == 'model_request' for e in events)
        == sum(e['event'] in {'model_response', 'model_error'} for e in events))
    progress = read(path / 'evaluation_progress.json')
    checks[mode + '_progress_complete'] = (progress['phase'] == 'completed'
        and progress['origins_done'] == progress['origins_total'] == len(report['origins']))
    metrics = {}
    for horizon, metric in run['metrics'].items():
        rows = [row for row in report['rows'] if str(row['horizon']) == horizon]
        count = len(rows)
        mae = math.fsum(abs(r['prediction'] - r['target']) for r in rows) / count
        mse = math.fsum((r['prediction'] - r['target']) ** 2 for r in rows) / count
        zero = math.fsum(abs(r['target']) for r in rows) / count
        zero_mse = math.fsum(r['target'] ** 2 for r in rows) / count
        losses, correct = [], 0
        for row in rows:
            label = int(row['target'] > 0)
            prob = max(1e-15, min(1 - 1e-15, row['prob_up']))
            losses.append(-(label * math.log(prob) + (1 - label) * math.log(1 - prob)))
            correct += int((row['prob_up'] >= 0.5) == bool(label))
        bce, accuracy = math.fsum(losses) / count, correct / count
        checks[f'{mode}_{horizon}_recomputed_metrics'] = all(
            math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12) for a, b in [
                (mae, metric['raw']['mae']), (mse, metric['raw']['mse']),
                (zero, metric['zero_baseline']['mae']), (zero_mse, metric['zero_baseline']['mse']),
                (bce, metric['direction']['raw']['cross_entropy']), (accuracy, metric['direction']['raw']['accuracy'])])
        metrics[horizon] = dict(mae=mae, mse=mse, zero_mae=zero, zero_mse=zero_mse,
            relative_mae=mae / zero, mae_improvement_over_zero_pct=100 * (1 - mae / zero),
            cross_entropy=bce, direction_accuracy=accuracy, count=count,
            half_probability_baseline=metric['direction']['half_probability_baseline'],
            coverage=metric['coverage'], fallback_rate=metric['fallback_rate'],
            zero_prediction_count=sum(r['prediction'] == 0 for r in rows),
            half_probability_count=sum(r['prob_up'] == 0.5 for r in rows),
            unique_predictions=len({r['prediction'] for r in rows}),
            unique_probabilities=len({r['prob_up'] for r in rows}))
    # Prediction ordering is candidate-defined. Compare canonical sample keys,
    # never require one pipeline's stock/horizon row ordering to match another.
    targets = {(r['origin'], r['symbol'], r['horizon']): r['target'] for r in report['rows']}
    checks[mode + '_unique_sample_keys'] = len(targets) == len(report['rows'])
    canonical = [[*key, value] for key, value in sorted(targets.items())]
    samples[mode] = hashlib.sha256(json.dumps(canonical, separators=(',', ':')).encode()).hexdigest()
    imports = set()
    for file in (path / 'submission').rglob('*.py'):
        for node in ast.walk(ast.parse(file.read_text())):
            if isinstance(node, ast.Import):
                imports.update(item.name for item in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module)
    results[mode] = dict(status=run['status'], candidate_hash=digest, budget=run['budget'],
        stage_budgets=run['stage_budgets'], metrics=metrics,
        mean_relative_mae=statistics.mean(m['relative_mae'] for m in metrics.values()),
        fit_benchmark=benchmark, review_attestation=handoff.get('review'),
        validation_review=handoff['controller_evidence']['validation']['validation_review'],
        test_evaluation_seconds=report['elapsed_seconds'], test_origins=len(report['origins']),
        origin_range=[report['origins'][0], report['origins'][-1]], submission_imports=sorted(imports),
        corrections=[e for e in events if e['event'] == 'policy_correction'],
        model_errors=[e for e in events if e['event'] == 'model_error'],
        execution_failures=[e for e in events if e['event'] == 'candidate_execution_failure'])

checks['identical_samples_targets'] = samples['single'] == samples['multi']
checks['single_varying_predictions_probabilities'] = all(
    m['unique_predictions'] > 1 and m['unique_probabilities'] > 1 for m in results['single']['metrics'].values())
checks['multi_zero_returns_varying_probabilities'] = all(
    m['zero_prediction_count'] == m['count'] and m['unique_probabilities'] > 1 for m in results['multi']['metrics'].values())
checks['original_artifacts_unchanged'] = all(sha(ROOT / path) == value for path, value in originals.items())
assert all(checks.values()), checks
review = dict(
    review_date_local='2026-12-02',
    method='Offline saved-row metric recomputation and static source inspection. No API, Docker, candidate execution, repairs or original-artifact changes.',
    protocol=protocol, comparison={k: v for k, v in comparison.items() if k != 'runs'},
    primary_metric='Arithmetic mean over 1/3/5-session horizons of all-row MAE / same-row zero MAE; baseline=1, lower better.',
    results=results, canonical_sample_target_sha256=samples,
    token_ratio_multi_over_single=results['multi']['budget']['total_tokens'] / results['single']['budget']['total_tokens'],
    findings=[
        'Both arms completed generation, current-source fit/JSON/predict preflight, validation, fixed audit and independent test scoring. No policy corrections, backend errors or candidate execution failures. Progress reached 749/749 origins in both.',
        'Single emits varying nonzero forecasts and nonconstant probabilities. Static source has numeric-return labels, separate binary direction labels and matching string horizon keys. Earlier feature-unpacking and integer-key default symptoms did not recur; this is not exhaustive semantic proof.',
        'Multi deliberately sets SHRINK=0.0 after its first candidate validation had worse MAE than zero. Revalidation of the new unchanged hash matches zero MAE; the final review explicitly discloses baseline selection. Direction probabilities still vary. This is neither a learned return-forecast improvement nor the earlier state-lookup bug.',
        'Primary relative MAE: single 1.000858, multi 1.000000. Single is 0.0858% worse than zero on the horizon-averaged metric; MAE worsens at 1/3 and improves at 5. Single MSE improves at 3/5 and worsens at 1; multi return losses match zero at all horizons.',
        'Both direction accuracies trail the p=0.5 always-up baseline at every horizon. Both BCEs improve at 3/5 and slightly worsen at 1 versus ln(2). Single has lower BCE than multi at each horizon. Keep validation handoff claims separate from independent test outcomes.',
        'Single used 8 calls / 75,427 tokens; multi 41 calls / 436,350 tokens (5.785x tokens). Token ratio is not a billing ratio because cache pricing differs. The complete pair took about 26 minutes.',
        'One pair cannot establish repeated-run reliability, architecture superiority or cost variance. Both final estimators are hand-written ridge/logistic models; an ML image does not demonstrate broad model-family search. Preserve earlier failures, separate protocol versions and reserve 2015-2024. Freeze v6 before further stability repetitions.',
    ], verification=checks, original_artifact_sha256=originals)
(ROOT / 'results_review.json').write_text(json.dumps(review, indent=2) + '\n')
print(json.dumps(dict(checks_passed=len(checks), relative_mae={m: r['mean_relative_mae'] for m, r in results.items()},
                     token_ratio_multi_over_single=review['token_ratio_multi_over_single'])))
