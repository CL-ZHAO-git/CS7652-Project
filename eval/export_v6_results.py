"""Export the two completed v6 batches without observations or API transcripts.

Reads saved artifacts only. Submitted code is copied as evidence, never executed.
Use --output with a new directory; an existing export is never overwritten.
"""
import argparse
import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
from forecast_agents.tools.privacy import execution_summary

BATCHES = (
    ('acceptance14', 'crsp-paired-14-protocol-v6-full', 'results_review.json', 'review_results.py'),
    ('pilot15', 'crsp-paired-15-protocol-v6-pilot', 'pilot_review.json', 'review_pilot.py'),
)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def pick(value, keys):
    return {k: value[k] for k in keys if k in value}


def relative(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or '\\' in value:
        raise ValueError('Only relative artifact paths can be exported')
    return path.as_posix()


def source_tree(path):
    digest = hashlib.sha256()
    files = (p for p in path.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    for p in sorted(files, key=lambda p: p.relative_to(path).as_posix()):
        digest.update(p.relative_to(path).as_posix().encode() + b'\0' + p.read_bytes() + b'\0')
    return digest.hexdigest()


def metrics(value):
    """Keep pooled losses; coarsen curves to ten coverage targets, without risk thresholds."""
    out = {}
    for h, metric in value.items():
        slim = pick(metric, ('count', 'coverage', 'served_count', 'abstained_count', 'fallback_rate'))
        for name in ('served', 'raw', 'zero_baseline', 'zero_baseline_served'):
            if name in metric:
                slim[name] = pick(metric[name], ('mae', 'mse', 'rmse'))
        if 'direction' in metric:
            slim['direction'] = {name: pick(m, ('count', 'probability_count', 'cross_entropy', 'accuracy'))
                                 for name, m in metric['direction'].items()}
        curve = metric.get('risk_coverage', [])
        if curve:
            points = []
            for target in [i / 10 for i in range(1, 11)]:
                point = next((p for p in curve if p['coverage'] >= target), curve[-1])
                point = pick(point, ('coverage', 'mae', 'mse', 'rmse'))
                if not points or points[-1] != point:
                    points.append(point)
            slim['risk_coverage_coarse'] = points
        out[h] = slim
    return out


def folds(value):
    out = []
    for fold in value:
        item = pick(fold, ('fit_cutoff', 'first_origin', 'last_origin', 'origins'))
        if 'metrics' in fold:
            item['metrics'] = metrics(fold['metrics'])
        out.append(item)
    return out


def benchmark(value):
    return pick(value, ('scope', 'fit_cutoff', 'rows', 'sessions', 'job_limit_seconds',
                       'effective_limit_seconds', 'budget_limited', 'future_runtime_guaranteed',
                       'fit_wall_seconds', 'passed', 'timed_out', 'prediction_smoke_passed',
                       'candidate_hash', 'wall_seconds', 'near_job_limit', 'timing_scope', 'current_source'))


def audit(value):
    out = pick(value, ('candidate_hash', 'passed', 'scope', 'elapsed_seconds'))
    out['probes'] = [pick(p, ('origin', 'fit_cutoff', 'future_rows_changed', 'feature_prefix_invariant',
                             'feature_future_perturbation_invariant', 'prediction_schema_valid',
                             'prediction_repeatable')) for p in value.get('probes', [])]
    return out


def validation_result(value):
    out = pick(value, ('candidate_hash', 'current_source', 'validation_review'))
    if 'metrics' in value:
        out['metrics'] = metrics(value['metrics'])
    if 'folds' in value:
        out['folds'] = folds(value['folds'])
    return out


def handoff(value):
    out = pick(value, ('role', 'finished', 'next_role', 'status', 'artifacts'))
    out['agent_prose_omitted'] = True
    out['review_fields_present'] = sorted(value.get('review', {}))
    evidence = value.get('controller_evidence', {})
    out['controller_evidence'] = pick(evidence, ('candidate_hash',))
    if 'fit_benchmark' in evidence:
        out['controller_evidence']['fit_benchmark'] = benchmark(evidence['fit_benchmark'])
    if 'validation' in evidence:
        out['controller_evidence']['validation'] = validation_result(evidence['validation'])
    return out


def report(value):
    out = pick(value, ('split', 'protocol', 'fit_cutoff', 'elapsed_seconds'))
    out['origin_count'] = len(value['origins'])
    out['origin_range'] = [value['origins'][0], value['origins'][-1]]
    out['prediction_row_count'] = len(value['rows'])
    out['metrics'] = metrics(value['metrics'])
    out['blocks'] = folds(value['blocks'])
    out['row_records_omitted'] = True
    return out


def trace(events, destination):
    """Preserve every event's sequence/type and allowlisted evidence, not message payloads."""
    calls, lines = {}, []
    owned = set()
    for e in events:
        out = pick(e, ('sequence', 'time', 'event', 'role'))
        kind = e['event']
        if kind == 'tool_started':
            call = e['call']
            calls[call['id']] = call['name']
            out.update(call_id=call['id'], tool=call['name'])
            args = call['arguments']
            if 'path' in args:
                out['path'] = relative(args['path'])
            if call['name'] == 'write_file':
                content = args['content'].encode()
                out['content_sha256'] = hashlib.sha256(content).hexdigest()
                out['content_bytes'] = len(content)
                if args['path'].endswith('.py'):
                    owned.add(args['path'])
                    target = destination / 'code_history' / f"event-{e['sequence']:06d}" / relative(args['path'])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
                    out['code_artifact'] = target.relative_to(destination).as_posix()
            if call['name'] == 'finish_stage':
                out['handoff'] = handoff(args)
        elif kind == 'tool_result':
            value = e['result']
            out.update(call_id=e['call_id'], tool=calls[e['call_id']])
            out['result'] = pick(value, ('returncode', 'timed_out', 'elapsed_seconds', 'is_error',
                'error_type', 'diagnostic_code', 'operand_types', 'hint', 'locations',
                'written', 'truncated', 'next_offset', 'output_withheld'))
            if out['tool'] == 'describe_data':
                out['development_profile'] = pick(value, ('scope', 'schema', 'close_semantics',
                    'stocks', 'sessions', 'rows', 'first_date', 'last_date', 'train_end', 'horizons',
                    'protocol', 'balanced_panel', 'quality', 'pooled_daily_returns'))
            elif out['tool'] == 'benchmark_fit':
                out['fit_benchmark'] = benchmark(value)
            elif out['tool'] in ('validate_candidate', 'read_validation_summary'):
                out['validation'] = validation_result(value)
            elif out['tool'] == 'audit_candidate':
                out['audit'] = audit(value)
            elif out['tool'] == 'finish_stage':
                out['handoff'] = handoff(value)
        elif kind == 'model_request':
            out.update(pick(e, ('backend', 'finish_only', 'estimated_input_tokens')))
            out['request_limits'] = pick(e['request'], ('max_output_tokens', 'timeout_seconds',
                                                      'stage', 'turn_index', 'tool_choice'))
            out['context'] = pick(e['context'], ('omitted_exchanges', 'context_chars', 'target_chars', 'over_target'))
        elif kind == 'model_response':
            response = e['response']
            usage = response['usage']
            out['stop_reason'] = response['stop_reason']
            out['usage'] = pick(usage, ('input_tokens', 'output_tokens', 'source'))
            out['usage']['cache_counts'] = pick(usage.get('raw', {}), ('prompt_cache_hit_tokens', 'prompt_cache_miss_tokens'))
        elif kind in ('execution_output', 'candidate_execution_failure'):
            recorded = e['result'] if kind == 'execution_output' else e['execution']
            safe = execution_summary(recorded, sorted(owned))
            out['execution'] = {k: v for k, v in safe.items() if k not in ('stdout', 'stderr')}
            if 'operation' in e:
                out['operation'] = e['operation']
            if 'script' in e:
                out['script'] = relative(e['script'])
        elif kind == 'stage_finished':
            out['handoff'] = handoff(e['handoff'])
        elif kind == 'stage_budget':
            out.update(pick(e, ('enforced', 'limits', 'llm_calls', 'tool_calls', 'total_tokens',
                               'elapsed_seconds', 'finish_only', 'policy_corrections', 'essential_calls_remaining')))
        elif kind == 'fit_benchmark':
            out['fit_benchmark'] = benchmark(e)
        elif kind == 'validation':
            out.update(candidate_hash=e['candidate_hash'], metrics=metrics(e['metrics']))
        elif kind == 'candidate_audit':
            out['audit'] = audit(e)
        elif kind == 'evaluation_progress':
            out.update(pick(e, ('phase', 'block', 'blocks', 'origins_done', 'origins_total')))
        elif kind in ('submission_frozen', 'run_completed'):
            out.update(pick(e, ('candidate_hash',)))
        else:
            out.update(pick(e, ('error_type', 'code', 'protocol_version')))
            out['payload_omitted'] = True
        lines.append(json.dumps(out, allow_nan=False))
    (destination / 'events_summary.jsonl').write_text('\n'.join(lines) + '\n')
    return dict(events=len(events), by_type=dict(collections.Counter(e['event'] for e in events)))


def export_batch(runs, name, original_name, review_name, script_name, output):
    source, destination = runs / original_name, output / name
    comparison, protocol, review = read(source / 'comparison.json'), read(source / 'protocol.json'), read(source / review_name)
    assert all(review['verification'].values())
    # Verify the originals against the independent review before reading/exporting.
    assert all(sha(source / p) == digest for p, digest in review['original_artifact_sha256'].items())
    destination.mkdir(parents=True)
    settings = read(source / 'protocol/execution_config.json')
    settings['data']['path'] = '<LOCAL_CRSP_PANEL>'
    dump(destination / 'execution_config.json', settings)
    public_protocol = {k: v for k, v in protocol.items() if k != 'dataset'}
    public_protocol['dataset'] = pick(protocol['dataset'], ('source', 'seed', 'sha256', 'snapshot'))
    public_protocol['config_path_redacted'] = True
    public_protocol['original_protocol_sha256'] = comparison['protocol_sha256']
    public_protocol['original_execution_config_sha256'] = comparison['execution_config_sha256']
    public_protocol['resolved_image'] = comparison['resolved_image']
    dump(destination / 'protocol.json', public_protocol)
    dump(destination / 'review.json', pick(review, ('review_date_local', 'method', 'primary_metric',
         'findings', 'verification', 'canonical_sample_target_sha256', 'complete_pairs', 'summary')))
    dump(destination / 'original_artifact_sha256.json', review['original_artifact_sha256'])
    review_code = (source / script_name).read_text()
    review_code = review_code.replace('import statistics\n', 'import statistics\nimport sys\n')
    review_code = review_code.replace('ROOT = Path(__file__).resolve().parent',
        'ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent')
    (destination / 'review_local.py').write_text(review_code)
    arms = []
    for entry in comparison['runs']:
        arm = source / entry['output']
        target = destination / entry['output']
        target.mkdir(parents=True)
        run = read(arm / 'run.json')
        events = [json.loads(line) for line in (arm / 'events.jsonl').read_text().splitlines()]
        record = pick(run, ('status', 'mode', 'backend', 'llm_data_access', 'mock', 'python',
                            'started', 'candidate_hash', 'error_type', 'error', 'budget', 'stage_budgets'))
        record['repetition'] = entry['repetition']
        record['execution'] = pick(run['execution'], ('mode', 'resolved_image'))
        record['mean_relative_mae'] = (statistics.mean(m['raw']['mae'] / m['zero_baseline']['mae']
            for m in run['metrics'].values()) if 'metrics' in run else None)
        record['metrics'] = metrics(run['metrics']) if 'metrics' in run else None
        dump(target / 'run_summary.json', record)
        counts = trace(events, target)
        # Final and intermediate source snapshots, not runtime state or fitted weights.
        copied = {}
        for folder in ('submission', 'validation_snapshots', 'workspace'):
            for p in sorted((arm / folder).rglob('*.py')):
                if any(part in p.parts for part in ('__pycache__', '.runtime', 'data')):
                    continue
                path = p.relative_to(arm).as_posix()
                out = target / 'code' / path
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(p.read_bytes())
                copied[path] = sha(p)
        if run['status'] == 'completed':
            assert source_tree(arm / 'submission') == run['candidate_hash']
            assert source_tree(target / 'code/submission') == run['candidate_hash']
        for file in ('test_report.json', 'baseline_report.json', 'workspace/validation.json'):
            if (arm / file).exists():
                dump(target / (Path(file).stem + '_aggregate.json'), report(read(arm / file)))
        for file, transform in (('controller_fit_benchmark.json', benchmark), ('controller_audit.json', audit)):
            if (arm / 'workspace' / file).exists():
                dump(target / file, transform(read(arm / 'workspace' / file)))
        handoffs = [{**handoff(e['handoff']), 'role': e['role']}
                    for e in events if e['event'] == 'stage_finished']
        dump(target / 'handoffs_summary.json', handoffs)
        if (arm / 'evaluation_progress.json').exists():
            dump(target / 'evaluation_progress.json', read(arm / 'evaluation_progress.json'))
        dump(target / 'evidence_index.json', dict(source_artifact_sha256={
            p.relative_to(arm).as_posix(): sha(p) for p in sorted(arm.rglob('*')) if p.is_file()
            and '__pycache__' not in p.parts}, copied_source_sha256=copied, trace=counts))
        arms.append(dict(output=entry['output'], **pick(record, ('repetition', 'mode', 'status',
                         'error', 'candidate_hash', 'budget', 'mean_relative_mae'))))
    assert all(sha(source / p) == digest for p, digest in review['original_artifact_sha256'].items())
    batch = dict(batch=name, original_run=original_name, status=comparison['status'],
                 started=comparison['started'], ended=comparison['ended'], runs=arms,
                 verification_checks_passed=len(review['verification']), original_artifacts_unchanged=True)
    dump(destination / 'comparison.json', batch)
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-root', type=Path, default=REPO / 'runs')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new directory')
    args.output.mkdir(parents=True)
    batches = [export_batch(args.runs_root, *batch, args.output) for batch in BATCHES]
    arms = [arm for batch in batches for arm in batch['runs']]
    assert len(arms) == 8 and sum(a['status'] == 'completed' for a in arms) == 6
    dump(args.output / 'index.json', dict(schema_version=1,
        scope='All eight executed v6 attempts: acceptance14 and pilot15, reported separately.',
        attempted=8, completed=6, failed=2,
        total_observed_tokens=sum(a['budget']['total_tokens'] for a in arms),
        batches=batches, accuracy_not_pooled=True,
        omissions=['Restricted observations and per-observation predictions', 'Runtime/fitted model state',
                   'API message bodies, arbitrary stdout/stderr and free-form agent prose',
                   'Credentials and absolute local dataset paths'],
        curve_policy='At most ten pooled coverage points per horizon; no risk thresholds.'))
    manifest = {p.relative_to(args.output).as_posix(): sha(p)
                for p in sorted(args.output.rglob('*')) if p.is_file()}
    dump(args.output / 'export_manifest.json', manifest)
    print(json.dumps(dict(output=str(args.output), files=len(manifest) + 1,
                          attempts=8, completed=6, failed=2)))


if __name__ == '__main__':
    main()
