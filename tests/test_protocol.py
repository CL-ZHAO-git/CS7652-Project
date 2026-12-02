"""Replay protocol failures offline; no network or generated-code execution."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from forecast_agents.agents.runner import AgentRunner
from forecast_agents.llm.types import BackendError, Message, ModelResponse, ToolCall, Usage
from forecast_agents.runtime.budget import Budget, BudgetExceeded, BudgetLimits
from forecast_agents.runtime.events import EventLog
from forecast_agents.runtime.scheduling import SchedulingConfig, StageBudgetExceeded
from forecast_agents.tools.workspace import WorkspaceTools


def finish(status="rejected", **extra):
    return ModelResponse(Message("assistant", tool_calls=(ToolCall("finish", "finish_stage", {
        "status": status, "artifacts": [], "findings": [], "recommendations": [], **extra}),)),
        "tool_calls", Usage(3, 2))


class ReplayBackend:
    name = "offline-protocol-replay"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class ProtocolTests(unittest.TestCase):
    def runner(self, root, responses, **limits):
        backend = ReplayBackend(responses)
        budget = Budget(BudgetLimits(**limits))
        events = EventLog(root / 'events.jsonl')
        workspace = root / 'workspace'
        workspace.mkdir()
        tools = WorkspaceTools(workspace, None, None, None, budget, events, summaries_only=True)
        runner = AgentRunner(backend, tools, budget, events,
                             scheduling=SchedulingConfig(enabled=False))
        return runner, backend, budget

    def test_normal_plain_text_gets_one_charged_correction_without_forcing_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner, backend, budget = self.runner(root, [
                ModelResponse(Message("assistant", "Let me run a diagnostic"), 'end', Usage(8, 2)),
                finish()])
            result = runner.run_stage('modeling', [])
            self.assertEqual(result['status'], 'rejected')
            self.assertIsNone(backend.requests[0].tool_choice)
            self.assertEqual(backend.requests[1].tool_choice, 'required')
            self.assertIn('write_file', {t['name'] for t in backend.requests[1].tools})
            self.assertEqual((budget.llm_calls, budget.tool_calls, budget.total_tokens), (2, 1, 15))
            self.assertEqual(runner.allowance('modeling').policy_corrections, 1)

    def test_second_plain_response_fails_and_corrections_do_not_reset_on_revision(self):
        text = ModelResponse(Message('assistant', 'Continue'), 'end', Usage(8, 2))
        with tempfile.TemporaryDirectory() as directory:
            runner, backend, budget = self.runner(Path(directory), [text, finish(), text])
            runner.run_stage('diagnosis', [])
            with self.assertRaisesRegex(StageBudgetExceeded, 'correction limit exhausted'):
                runner.run_stage('diagnosis', [])
            self.assertEqual((len(backend.requests), budget.total_tokens), (3, 25))

    def test_recovery_cannot_borrow_an_extra_global_call(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, backend, budget = self.runner(Path(directory), [
                ModelResponse(Message('assistant', 'Continue'), 'end', Usage(8, 2)), finish()], max_llm_calls=1)
            with self.assertRaises(BudgetExceeded):
                runner.run_stage('diagnosis', [])
            self.assertEqual(len(backend.requests), 1)
            self.assertEqual(budget.total_tokens, 10)
            self.assertEqual(budget.tool_calls, 0)

    def test_truncation_discards_whole_batch_and_regenerates_instead_of_continuing_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            partial = ModelResponse(Message('assistant', 'PARTIAL_SENTINEL', tool_calls=(
                ToolCall('bad', 'write_file', {'path': 'bad.py', 'content': 'bad'}),),
                native={'provider': {'partial': 'PARTIAL_SENTINEL'}}), 'length', Usage(11, 100))
            runner, backend, budget = self.runner(root, [partial, finish()])
            runner.run_stage('diagnosis', [])
            self.assertFalse((runner.tools.root / 'bad.py').exists())
            self.assertEqual((budget.llm_calls, budget.tool_calls, budget.total_tokens), (2, 1, 116))
            self.assertNotIn('PARTIAL_SENTINEL', str(backend.requests[1].messages))
            self.assertEqual(backend.requests[1].tool_choice, 'required')

    def test_repeated_truncation_exhausts_same_bounded_correction_pool(self):
        truncated = ModelResponse(Message('assistant'), 'length', Usage(2, 10))
        with tempfile.TemporaryDirectory() as directory:
            runner, backend, budget = self.runner(Path(directory), [truncated, truncated])
            with self.assertRaisesRegex(StageBudgetExceeded, 'truncation.*correction limit exhausted'):
                runner.run_stage('diagnosis', [])
            self.assertEqual((len(backend.requests), budget.total_tokens, budget.tool_calls), (2, 24, 0))

    def test_unconfirmed_parse_error_is_charged_and_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, backend, budget = self.runner(Path(directory), [
                BackendError('Invalid tool JSON', Usage(10, 7), code='invalid_tool_arguments')])
            with self.assertRaises(BackendError):
                runner.run_stage('diagnosis', [])
            self.assertEqual((len(backend.requests), budget.total_tokens, budget.tool_calls), (1, 17, 0))
            events = [json.loads(line) for line in runner.events.path.read_text().splitlines()]
            self.assertEqual(next(e for e in events if e['event'] == 'model_error')['code'], 'invalid_tool_arguments')

    def test_refusal_is_not_retried_or_executed(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, backend, budget = self.runner(Path(directory), [
                ModelResponse(Message('assistant'), 'refusal', Usage(10, 7)), finish()])
            with self.assertRaisesRegex(RuntimeError, 'refusal'):
                runner.run_stage('diagnosis', [])
            self.assertEqual((len(backend.requests), budget.total_tokens, budget.tool_calls), (1, 17, 0))

    def validate(self, tools, mae=0.01):
        metric = {'count': 20, 'raw': {'mae': mae}, 'zero_baseline': {'mae': 0.01}}
        with patch('forecast_agents.tools.workspace.evaluate', return_value={
                'metrics': {'1': metric}, 'blocks': [], 'rows': []}):
            result = tools.execute('validate_candidate', {})
        # Fixture timing evidence; real isolated execution is covered separately.
        tools.last_benchmark_hash = result['candidate_hash']
        tools.last_benchmark_summary = {'candidate_hash': result['candidate_hash'], 'passed': True}
        return result

    def test_old_validation_is_marked_stale_and_modeling_cannot_complete_with_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner, backend, budget = self.runner(root, [finish('completed'), finish()])
            tools = runner.tools
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# old'})
            original = self.validate(tools)
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# new'})
            view = tools.execute('read_validation_summary', {})
            self.assertEqual(view['candidate_hash'], original['candidate_hash'])
            self.assertFalse(view['current_source'])
            self.assertEqual(runner.run_stage('modeling', [])['status'], 'rejected')
            feedback = backend.requests[1].messages[-1]
            self.assertEqual(feedback.role, 'tool')
            self.assertIn('old validation is stale', feedback.text)
            self.validate(tools)
            evidence = tools.completion_evidence('modeling', finish('completed').message.tool_calls[0].arguments)
            self.assertTrue(evidence['validation']['current_source'])
            self.assertNotEqual(evidence['candidate_hash'], original['candidate_hash'])

    def test_completed_handoff_has_controller_metrics_even_if_findings_are_wrong(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, backend, budget = self.runner(Path(directory), [finish('completed', findings=['MAE is zero'])])
            runner.tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# fixture'})
            self.validate(runner.tools, 0.012)
            result = runner.run_stage('modeling', [])
            self.assertEqual(result['controller_evidence']['validation']['metrics']['1']['raw']['mae'], 0.012)

    def test_target_review_and_explicit_warning_acceptance_are_required_but_zero_need_not_be_beaten(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, backend, budget = self.runner(Path(directory), [])
            tools = runner.tools
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# candidate'})
            self.validate(tools)
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# binary target regression bug'})
            view = self.validate(tools, 0.20)
            codes = {w['code'] for w in view['validation_review']['severe_warnings']}
            self.assertEqual(codes, {'mae_gt_2x_zero', 'mae_gt_2x_prior_best'})
            tools.last_audit_hash = tools.last_validation_hash  # Fixed audit fixture, no execution.
            args = finish('completed').message.tool_calls[0].arguments
            with self.assertRaisesRegex(ValueError, 'requires review'):
                tools.completion_evidence('auditing', args)
            review = {'return_target': 'Inspected numeric label path in pipeline.py',
                      'direction_target': 'Inspected separate binary-label path in pipeline.py',
                      'validation_assessment': 'Accept poor development outcome for this experiment; no superiority claim.',
                      'accept_warnings': False}
            with self.assertRaisesRegex(ValueError, 'severe degradation'):
                tools.completion_evidence('auditing', {**args, 'review': review})
            evidence = tools.completion_evidence('auditing', {**args, 'review': {**review, 'accept_warnings': True}})
            self.assertEqual(evidence['candidate_hash'], view['candidate_hash'])
            self.assertTrue(evidence['validation']['validation_review']['severe_warnings'])
            with self.assertRaises(ValueError):
                tools.completion_evidence('single', {**args, 'review': {**review, 'accept_warnings': 'true'}})
            # Modest underperformance is permitted without severe-warning acknowledgment.
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# modest underperformance'})
            self.assertFalse(self.validate(tools, 0.012)['validation_review']['severe_warnings'])
            tools.last_audit_hash = tools.last_validation_hash
            tools.completion_evidence('single', {**args, 'review': review})

    def test_revalidating_a_regressed_candidate_does_not_erase_prior_best_warning(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, backend, budget = self.runner(Path(directory), [])
            tools = runner.tools
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# good'})
            good_hash = self.validate(tools, 0.001)['candidate_hash']
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# degraded but below zero'})
            for _ in range(2):
                warnings = self.validate(tools, 0.003)['validation_review']['severe_warnings']
                self.assertEqual([w['code'] for w in warnings], ['mae_gt_2x_prior_best'])
                self.assertEqual(warnings[0]['reference_candidate_hash'], good_hash)

    def test_compact_finalization_retains_current_quality_warnings(self):
        with tempfile.TemporaryDirectory() as directory:
            runner, backend, budget = self.runner(Path(directory), [finish()])
            tools = runner.tools
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': '# candidate'})
            self.validate(tools, 0.20)
            tools.last_audit_hash = tools.last_validation_hash
            runner.scheduling = SchedulingConfig()  # Exercise compact finish-only path.
            runner.allowance('auditing').finalizing = True
            runner.run_stage('auditing', [])
            text = '\n'.join(m.text for m in backend.requests[0].messages)
            self.assertIn('mae_gt_2x_zero', text)
            self.assertIn('return_target', text)


if __name__ == '__main__':
    unittest.main()
