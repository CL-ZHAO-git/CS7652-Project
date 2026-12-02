"""Replay tiny-output admission and stale benchmark diagnostics without APIs."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from forecast_agents.agents.runner import AgentRunner
from forecast_agents.evaluation.evaluator import freeze_solution
from forecast_agents.llm.types import Message, ModelResponse, ToolCall, Usage
from forecast_agents.runtime.budget import Budget, BudgetLimits
from forecast_agents.runtime.events import EventLog
from forecast_agents.runtime.scheduling import SchedulingConfig, StageBudgetExceeded
from forecast_agents.tools.workspace import WorkspaceTools
from test_protocol import ReplayBackend, finish


class ClosingAdmissionTests(unittest.TestCase):
    def runner(self, root, backend):
        shared = Budget(BudgetLimits(max_llm_calls=80, max_total_tokens=600000,
                                    max_tool_calls=240, wall_seconds=7200))
        events = EventLog(root / 'events.jsonl')
        workspace = root / 'workspace'
        workspace.mkdir()
        tools = WorkspaceTools(workspace, None, None, None, shared, events, summaries_only=True)
        return AgentRunner(backend, tools, shared, events,
                           scheduling=SchedulingConfig(force_tool_choice=True)), shared

    def test_diagnosis_and_features_compact_handoff_preserves_evidence_within_original_quota(self):
        for role in ['diagnosis', 'features']:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory:
                backend = ReplayBackend([ModelResponse(finish('completed').message, 'tool_calls', Usage(500, 100))])
                runner, shared = self.runner(Path(directory), backend)
                stage = runner.allowance(role)
                stage.total_tokens = shared.total_tokens = 81208
                stage.llm_calls = shared.llm_calls = 11
                stage.last_input_tokens, stage.last_context_chars = 7457, 26908
                # Exact admission arithmetic from the failed v4 diagnosis request.
                self.assertEqual(stage.remaining_tokens - stage.estimate_input(27797, 0), 14)
                runner.histories[role] = [Message('system', 'Finish the stage honestly'), Message('user', 'Task'),
                    Message('assistant', tool_calls=(ToolCall('stats', 'describe_data', {}),)),
                    Message('tool', json.dumps({'scope': 'development_only', 'rows': 52890}), tool_call_id='stats'),
                    Message('assistant', tool_calls=(ToolCall('page', 'read_file', {'path': 'diagnosis.py'}),)),
                    Message('tool', json.dumps({'text': 'OLD_SOURCE_BULK' * 2000, 'truncated': True}), tool_call_id='page')]
                result = runner.run_stage(role, [])
                self.assertEqual(result['status'], 'completed')
                request = backend.requests[0]
                self.assertGreaterEqual(request.max_output_tokens, 256)
                self.assertEqual(request.max_output_tokens, 1024)
                self.assertEqual(request.tool_choice, 'finish_stage')
                text = '\n'.join(m.text for m in request.messages)
                self.assertNotIn('OLD_SOURCE_BULK', text)
                self.assertIn('52890', text)
                self.assertIn('completion.can_complete=true', text)
                self.assertEqual(stage.total_tokens, 81808)
                self.assertEqual((shared.llm_calls, shared.tool_calls), (12, 1))
                self.assertEqual(stage.limits.max_total_tokens, 90000)

    def test_tiny_closing_output_is_rejected_before_call_or_usage(self):
        for role in ['diagnosis', 'single']:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as directory:
                backend = ReplayBackend([])
                runner, shared = self.runner(Path(directory), backend)
                stage = runner.allowance(role)
                stage.finalizing = True
                with patch.object(stage, 'estimate_input', return_value=stage.remaining_tokens - 14):
                    with self.assertRaisesRegex(StageBudgetExceeded, 'minimum 256 tokens.*no request sent'):
                        runner.run_stage(role, [])
                self.assertEqual(backend.requests, [])
                self.assertEqual((shared.llm_calls, shared.tool_calls, shared.total_tokens), (0, 0, 0))
                events = [json.loads(line) for line in runner.events.path.read_text().splitlines()]
                self.assertFalse(any(e['event'] == 'model_request' for e in events))

    def test_closing_minimum_configuration_is_validated(self):
        for values in [{'finish_min_output_tokens': 0}, {'finish_min_output_tokens': True},
                       {'finish_min_output_tokens': 1025}]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                SchedulingConfig(**values)
        config = SchedulingConfig(finish_output_tokens=128, finish_min_output_tokens=64)
        self.assertEqual(config.finish_min_output_tokens, 64)

    def test_old_failed_benchmark_is_explicitly_stale_after_source_edit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner, _ = self.runner(root, ReplayBackend([]))
            tools = runner.tools
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# old source'})
            digest = freeze_solution(tools.root / 'solution', root / 'snapshot')
            tools.last_benchmark_hash = digest
            tools.last_benchmark_summary = {'candidate_hash': digest, 'passed': False, 'error': 'Historical fit error'}
            self.assertTrue(tools.benchmark_view()['current_source'])
            self.assertEqual(tools.completion_state('single')['phase'], 'fit_benchmark_failed')
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# revised source'})
            state = tools.completion_state('single')
            self.assertFalse(state['fit_benchmark']['current_source'])
            self.assertEqual(state['fit_benchmark']['error'], 'Historical fit error')
            self.assertEqual(state['phase'], 'needs_fit_benchmark')
            self.assertEqual(state['next_tool'], 'benchmark_fit')
            self.assertIn('status is unknown', state['benchmark_guidance'])
            self.assertFalse(state['can_complete'])


if __name__ == '__main__':
    unittest.main()
