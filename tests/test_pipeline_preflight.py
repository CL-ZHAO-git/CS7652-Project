"""Replay hidden training exceptions and closing validation failures offline."""
import importlib.util
import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from forecast_agents.agents.runner import AgentRunner
from forecast_agents.evaluation.evaluator import evaluate
from forecast_agents.runtime.budget import Budget, BudgetLimits
from forecast_agents.runtime.errors import CandidateExecutionError
from forecast_agents.runtime.events import EventLog
from forecast_agents.runtime.executor import ExecutionResult, Executor
from forecast_agents.runtime.scheduling import SchedulingConfig
from forecast_agents.tasks.panel import TaskSpec, synthetic_panel
from forecast_agents.templates import ZERO_CODE
from forecast_agents.tools.workspace import WorkspaceTools
from test_fit_benchmark import FakeExecutor, call
from test_protocol import ReplayBackend, finish


BAD_FEATURES = '''def features_at(history, origin):
    grouped = {}
    for r in history:
        if r['date'] <= origin:
            grouped.setdefault(r['symbol'], []).append((r['date'], r['close']))
    result = {}
    for symbol, records in grouped.items():
        dates, closes = records
        result[symbol] = {'ret_1': closes[-1] / closes[-2] - 1.0}
    return result
'''
GOOD_FEATURES = '''def features_at(history, origin):
    grouped = {}
    for r in history:
        if r['date'] <= origin:
            grouped.setdefault(r['symbol'], []).append((r['date'], r['close']))
    result = {}
    for symbol, records in grouped.items():
        records.sort()
        dates = [r[0] for r in records]
        closes = [r[1] for r in records]
        result[symbol] = {'ret_1': closes[-1] / closes[-2] - 1.0 if len(closes) > 1 else None}
    return result
'''
PIPELINE = '''from features import features_at

def fit(history, horizons):
    try:
        features_at(history, max(r['date'] for r in history))
    except Exception:
        return {}  # Deliberate reproduction of the bad candidate's hidden error.
    by = {}
    for row in history:
        by.setdefault(row['symbol'], []).append(row)
    state = {}
    for h in horizons:
        labels = []
        for rows in by.values():
            rows.sort(key=lambda r: r['date'])
            labels.extend(rows[i+h]['close'] / rows[i]['close'] - 1 for i in range(len(rows)-h))
        state[str(h)] = {'mean': sum(labels)/len(labels), 'prob': sum(y > 0 for y in labels)/len(labels)}
    return state

def predict(history, state, horizons):
    features = features_at(history, max(r['date'] for r in history))
    return [{'symbol': s, 'horizon': h, 'prediction': state[str(h)]['mean'],
             'prob_up': state[str(h)]['prob'], 'risk': 0.01, 'abstain': False, 'fallback': False}
            for s in features for h in horizons]
'''


class PipelinePreflightTests(unittest.TestCase):
    def tools(self, root, executor=None, budget=None):
        panel = synthetic_panel(2, 35)
        task = TaskSpec(panel.dates[14], panel.dates[24])
        workspace = root / 'workspace'
        workspace.mkdir()
        tools = WorkspaceTools(workspace, panel, task, executor or Executor(),
                               budget or Budget(BudgetLimits()), EventLog(root / 'events.jsonl'),
                               summaries_only=True)
        tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': PIPELINE})
        tools.execute('write_file', {'path': 'solution/features.py', 'content': GOOD_FEATURES})
        return tools

    def test_preflight_catches_predict_error_even_when_fit_swallows_the_feature_error(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            tools.execute('write_file', {'path': 'solution/features.py', 'content': BAD_FEATURES})
            result = tools.execute('benchmark_fit', {})
            self.assertFalse(result['passed'])
            self.assertEqual(result['failed_operation'], 'predict')
            self.assertEqual(result['diagnostics']['error_type'], 'ValueError')
            self.assertFalse(result['prediction_smoke_passed'])
            self.assertFalse(tools.benchmark_is_current())
            # A repair made while normal work is allowed can pass the whole path.
            tools.execute('write_file', {'path': 'solution/features.py', 'content': GOOD_FEATURES})
            fixed = tools.execute('benchmark_fit', {})
            self.assertTrue(fixed['prediction_smoke_passed'])
            self.assertNotEqual(fixed['candidate_hash'], result['candidate_hash'])

    def test_repaired_fixture_completes_validation_audit_and_test_with_safe_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            self.assertTrue(tools.execute('benchmark_fit', {})['passed'])
            validation = tools.execute('validate_candidate', {})
            self.assertTrue(validation['current_source'])
            self.assertTrue(tools.execute('audit_candidate', {})['passed'])
            progress = []
            report = evaluate(tools.panel, tools.task, tools.root / 'solution', tools.executor,
                              require_prob_up=True, progress=progress.append)
            self.assertEqual(progress[0]['phase'], 'fit')
            self.assertEqual(progress[-1]['phase'], 'completed')
            self.assertEqual(progress[-1]['origins_done'], len(report['origins']))
            self.assertEqual(progress[-1]['origins_total'], len(report['origins']))
            self.assertTrue(all(set(p) == {'phase', 'block', 'blocks', 'origins_done', 'origins_total'} for p in progress))
            self.assertTrue(any(row['prediction'] != 0 for row in report['rows']))

    def test_one_failed_validation_removes_unchanged_check_from_closing_tools(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory), executor=FakeExecutor())
            tools.execute('benchmark_fit', {})
            backend = ReplayBackend([call('validate_candidate'), finish('rejected')])
            runner = AgentRunner(backend, tools, tools.budget, tools.events,
                                 scheduling=SchedulingConfig(force_tool_choice=True))
            runner.allowance('single').finalizing = True
            failure = CandidateExecutionError('predict', ExecutionResult(1, '', 'ValueError: hidden value', False, 0.1))
            with patch('forecast_agents.tools.workspace.evaluate', side_effect=failure) as evaluate_mock:
                self.assertEqual(runner.run_stage('single', [])['status'], 'rejected')
            self.assertEqual(evaluate_mock.call_count, 1)
            self.assertEqual({t['name'] for t in backend.requests[1].tools}, {'finish_stage'})
            self.assertEqual(tools.completion_state('single')['phase'], 'validation_failed')
            self.assertNotIn('hidden value', str(backend.requests[1].messages))
            self.assertEqual((tools.budget.llm_calls, tools.budget.tool_calls), (2, 2))
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': ZERO_CODE})
            self.assertFalse(tools.validation_failure_view()['current_source'])
            self.assertEqual(tools.completion_state('single')['next_tool'], 'benchmark_fit')

    def test_smoke_schema_error_is_not_a_successful_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            with patch('forecast_agents.tools.workspace.invoke_candidate', side_effect=[{}, []]):
                result = tools.execute('benchmark_fit', {})
            self.assertFalse(result['passed'])
            self.assertEqual(result['failed_operation'], 'predict')
            self.assertIn('stock-horizon coverage', result['diagnostics']['error'])

    def test_smoke_predict_uses_remaining_wall_time_after_fit(self):
        now = [0.0]
        budget = Budget(BudgetLimits(wall_seconds=10), clock=lambda: now[0])
        class AdvancingExecutor(FakeExecutor):
            def execute(self, *args, **kwargs):
                result = super().execute(*args, **kwargs)
                now[0] += 3 if self.payloads[-1]['operation'] == 'fit' else 1
                return result
        with tempfile.TemporaryDirectory() as directory:
            executor = AdvancingExecutor()
            tools = self.tools(Path(directory), executor=executor, budget=budget)
            tools.execution_timeout = 20
            now[0] = 3
            self.assertTrue(tools.execute('benchmark_fit', {})['passed'])
            self.assertEqual(executor.timeouts, [7, 4])

    def test_parent_displays_only_controlled_progress_and_retains_captured_output(self):
        spec = importlib.util.spec_from_file_location('progress_driver', Path(__file__).parents[1] / 'eval/run_comparison.py')
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def completed(*args, **kwargs):
                (root / 'evaluation_progress.json').write_text(json.dumps({
                    'phase': 'predict', 'block': 1, 'blocks': 3, 'origins_done': 50, 'origins_total': 749,
                    'arbitrary_extra': 'PRIVATE_SENTINEL'}))
                return subprocess.CompletedProcess(args[0], 0, '{}', 'PRIVATE_STDERR')
            output = io.StringIO()
            with patch.object(driver.subprocess, 'run', side_effect=completed), redirect_stderr(output):
                result = driver.run_with_progress(['fixture'], root, 'single')
            self.assertIn('origins 50/749', output.getvalue())
            self.assertNotIn('PRIVATE', output.getvalue())
            self.assertEqual(result.stderr, 'PRIVATE_STDERR')


if __name__ == '__main__':
    unittest.main()
