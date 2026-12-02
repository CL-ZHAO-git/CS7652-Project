"""Development-only runtime probes and state-specific closing protocol replays."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from forecast_agents.agents.runner import AgentRunner
from forecast_agents.llm.types import Message, ModelResponse, ToolCall, Usage
from forecast_agents.runtime.budget import Budget, BudgetLimits
from forecast_agents.runtime.events import EventLog
from forecast_agents.runtime.executor import Executor, ExecutionResult
from forecast_agents.runtime.scheduling import SchedulingConfig, StageAllowance
from forecast_agents.tasks.panel import TaskSpec, synthetic_panel
from forecast_agents.templates import ZERO_CODE
from forecast_agents.tools.workspace import WorkspaceTools
from test_protocol import ReplayBackend, finish

PRIVATE = "PRIVATE_STATE_AND_OUTPUT_SENTINEL"


class FakeExecutor:
    def __init__(self, timed_out=False):
        self.timed_out = timed_out
        self.payloads = []
        self.timeouts = []

    def execute(self, root, script, input_text, timeout):
        self.payloads.append(json.loads(input_text))
        self.timeouts.append(timeout)
        if not self.timed_out:
            result = ({'opaque_state': PRIVATE} if self.payloads[-1]['operation'] == 'fit' else [
                {'symbol': symbol, 'horizon': h, 'prediction': 0.0, 'prob_up': 0.5,
                 'risk': 0.0, 'abstain': False, 'fallback': False}
                for symbol in sorted({r['symbol'] for r in self.payloads[-1]['history']})
                for h in self.payloads[-1]['horizons']])
            (root / 'result.json').write_text(json.dumps(result))
        return ExecutionResult(-9 if self.timed_out else 0, PRIVATE, PRIVATE,
                               self.timed_out, timeout if self.timed_out else 0.01)


def call(name):
    return ModelResponse(Message('assistant', tool_calls=(ToolCall(name, name, {}),)), 'tool_calls', Usage(3, 2))


class FitBenchmarkTests(unittest.TestCase):
    def tools(self, root, refit='year', executor=None, budget=None):
        panel = synthetic_panel(2, 50)
        task = TaskSpec(panel.dates[19], panel.dates[39], refit=refit)
        workspace = root / 'workspace'
        workspace.mkdir()
        tools = WorkspaceTools(workspace, panel, task, executor or FakeExecutor(),
                               budget or Budget(BudgetLimits()), EventLog(root / 'events.jsonl'),
                               execution_timeout=20, summaries_only=True)
        tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': ZERO_CODE})
        return tools

    def test_probe_uses_only_longest_development_prefix_and_withholds_state_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            result = tools.execute('benchmark_fit', {})
            payload = tools.executor.payloads[0]
            self.assertEqual(payload['operation'], 'fit')
            self.assertEqual(tools.executor.payloads[1]['operation'], 'predict')
            self.assertEqual(tools.executor.payloads[1]['state'], {'opaque_state': PRIVATE})
            self.assertTrue(result['prediction_smoke_passed'])
            self.assertEqual(len(payload['history']), 80)
            self.assertEqual(max(r['date'] for r in payload['history']), tools.task.validation_end)
            self.assertNotIn(PRIVATE, json.dumps(result))
            self.assertTrue(result['passed'])
            self.assertFalse(result['future_runtime_guaranteed'])
            self.assertTrue(tools.benchmark_is_current())
            self.assertEqual(tools.completion_state('modeling')['phase'], 'needs_validation')

    def test_fixed_fit_probe_stops_at_train_end(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory), refit='none')
            result = tools.execute('benchmark_fit', {})
            self.assertEqual(result['fit_cutoff'], tools.task.train_end)
            self.assertEqual(result['rows'], 40)

    def test_timeout_is_explicit_and_closing_only_allows_revision_or_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory), executor=FakeExecutor(timed_out=True))
            result = tools.execute('benchmark_fit', {})
            self.assertTrue(result['timed_out'])
            self.assertTrue(result['is_error'])
            self.assertFalse(tools.benchmark_is_current())
            self.assertNotIn(PRIVATE, json.dumps(result))
            self.assertIn(PRIVATE, tools.events.path.read_text())  # Full diagnostics stay local.
            runner = AgentRunner(None, tools, tools.budget, tools.events)
            state = tools.completion_state('single')
            self.assertEqual(state['phase'], 'fit_benchmark_failed')
            definitions, allowed = runner._offered_tools(True, state)
            self.assertEqual(allowed, {'finish_stage'})
            self.assertEqual(definitions[0]['parameters']['properties']['status']['enum'], ['revise', 'rejected'])

    def test_source_edit_and_failed_repeat_cannot_reuse_a_successful_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            tools.execute('benchmark_fit', {})
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': ZERO_CODE + '\n# edit\n'})
            self.assertFalse(tools.benchmark_is_current())
            self.assertEqual(tools.completion_state('modeling')['phase'], 'needs_fit_benchmark')
            tools.execute('benchmark_fit', {})
            tools.executor.timed_out = True
            tools.execute('benchmark_fit', {})
            self.assertFalse(tools.benchmark_is_current())

    def test_effective_deadline_respects_remaining_wall_time_and_flags_slow_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            now = [0.0]
            budget = Budget(BudgetLimits(wall_seconds=10), clock=lambda: now[0])
            tools = self.tools(Path(directory), budget=budget)
            now[0] = 3.0
            with patch('forecast_agents.tools.workspace.time.monotonic', side_effect=[10.0, 14.0, 14.5]):
                result = tools.execute('benchmark_fit', {})
            self.assertEqual(tools.executor.timeouts, [7.0, 7.0])
            self.assertTrue(result['budget_limited'])
            self.assertEqual(result['job_limit_seconds'], 20)
            self.assertTrue(result['near_job_limit'])

    def test_trusted_fixture_fits_in_real_isolated_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory), executor=Executor())
            self.assertTrue(tools.execute('benchmark_fit', {})['passed'])
            self.assertTrue(tools.benchmark_is_current())

    def test_dynamic_call_reserve_includes_each_missing_mandatory_check(self):
        shared = Budget(BudgetLimits(max_llm_calls=80, max_total_tokens=600000, max_tool_calls=240))
        stage = StageAllowance('auditing', shared, SchedulingConfig())
        stage.essential_calls_remaining = 4
        stage.llm_calls = 16  # Four calls remain, rather than the old two.
        self.assertTrue(stage.finish_only())
        self.assertEqual(stage.limits.max_llm_calls, 20)
        self.assertEqual(shared.llm_calls, 0)

    def test_closing_walks_pending_checks_then_offers_completed_without_automatic_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            budget = tools.budget
            review = {'return_target': 'Reviewed numeric-return fit path',
                      'direction_target': 'Reviewed independent direction path',
                      'validation_assessment': 'Accept fixture validation with limits', 'accept_warnings': False}
            backend = ReplayBackend([call('benchmark_fit'), call('validate_candidate'), call('audit_candidate'),
                                     finish('completed', review=review)])
            runner = AgentRunner(backend, tools, budget, tools.events,
                                 scheduling=SchedulingConfig(force_tool_choice=True))
            runner.allowance('auditing').finalizing = True
            metrics = {'1': {'count': 20, 'raw': {'mae': 0.01}, 'zero_baseline': {'mae': 0.01}}}
            with patch('forecast_agents.tools.workspace.evaluate', return_value={'metrics': metrics, 'blocks': [], 'rows': []}), \
                    patch('forecast_agents.tools.workspace.audit_candidate', return_value={'passed': True}):
                result = runner.run_stage('auditing', [])
            offered = [{t['name'] for t in r.tools} for r in backend.requests]
            self.assertEqual(offered, [{'benchmark_fit', 'finish_stage'}, {'validate_candidate', 'finish_stage'},
                                       {'audit_candidate', 'finish_stage'}, {'finish_stage'}])
            for request in backend.requests[:-1]:
                schema = next(t for t in request.tools if t['name'] == 'finish_stage')
                self.assertNotIn('completed', schema['parameters']['properties']['status']['enum'])
                self.assertIn('Pending checks have NOT passed', '\n'.join(m.text for m in request.messages))
            self.assertIn('completed', backend.requests[-1].tools[0]['parameters']['properties']['status']['enum'])
            self.assertEqual(result['status'], 'completed')
            self.assertTrue(result['controller_evidence']['fit_benchmark']['passed'])
            self.assertEqual((budget.llm_calls, budget.tool_calls, budget.total_tokens), (4, 4, 20))
            self.assertEqual(runner.allowance('auditing').policy_corrections, 0)

    def test_pilot10_blocked_read_can_be_followed_by_required_checks_without_stale_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            blocked = ModelResponse(Message('assistant', tool_calls=(ToolCall('read', 'read_file',
                {'path': 'solution/pipeline.py'}),)), 'tool_calls', Usage(3, 2))
            backend = ReplayBackend([blocked, call('benchmark_fit'), call('validate_candidate'), finish('completed')])
            runner = AgentRunner(backend, tools, tools.budget, tools.events,
                                 scheduling=SchedulingConfig(force_tool_choice=True))
            runner.allowance('modeling').finalizing = True
            with patch('forecast_agents.tools.workspace.evaluate', return_value={'metrics': {}, 'blocks': [], 'rows': []}):
                result = runner.run_stage('modeling', [])
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(runner.allowance('modeling').policy_corrections, 1)
            self.assertEqual(tools.budget.llm_calls, 4)
            self.assertEqual(tools.budget.tool_calls, 4)


if __name__ == '__main__':
    unittest.main()
