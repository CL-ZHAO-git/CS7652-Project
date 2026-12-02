"""State-contract and constant-output checks without network or restricted data."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from forecast_agents.agents.runner import AgentRunner
from forecast_agents.evaluation.evaluator import invoke_candidate
from forecast_agents.evaluation.worker import ModelStateContractError, validate_state_keys
from forecast_agents.runtime.budget import Budget, BudgetLimits
from forecast_agents.runtime.errors import CandidateExecutionError
from forecast_agents.runtime.events import EventLog
from forecast_agents.runtime.executor import Executor
from forecast_agents.runtime.scheduling import SchedulingConfig
from forecast_agents.tasks.panel import TaskSpec, synthetic_panel
from forecast_agents.templates import ZERO_CODE
from forecast_agents.tools.workspace import WorkspaceTools
from test_protocol import ReplayBackend, finish

PRIVATE = "PRIVATE_MODEL_VALUE_SENTINEL"


class StateTransportTests(unittest.TestCase):
    def tools(self, root):
        panel = synthetic_panel(2, 40)
        task = TaskSpec(panel.dates[19], panel.dates[29])
        workspace = root / 'workspace'
        workspace.mkdir()
        tools = WorkspaceTools(workspace, panel, task, Executor(),
                               Budget(BudgetLimits()), EventLog(root / 'events.jsonl'), summaries_only=True)
        tools.execute('write_file', {'path': 'solution/pipeline.py', 'content': ZERO_CODE})
        return tools

    def test_nested_nonstring_keys_are_rejected_without_disclosing_keys_or_values(self):
        for key in [1, False, None, 1.25]:
            for state in [{'h': {key: PRIVATE}}, {'models': [{'layers': ({key: PRIVATE},)}]}]:
                with self.subTest(key_type=type(key).__name__), self.assertRaises(ModelStateContractError) as caught:
                    validate_state_keys(state)
                self.assertEqual(str(caught.exception), 'model_state_keys_must_be_strings')
                self.assertNotIn(PRIVATE, str(caught.exception))
        validate_state_keys({'h': {'1': {'weights': [1.0, {'bias': 0.0}], 'ready': True}}, 'empty': None})

    def test_real_worker_rejects_integer_horizon_state_and_returns_safe_repair_hint(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            tools.execute('write_file', {'path': 'solution/pipeline.py', 'content':
                "def fit(history, horizons):\n    return {'h': {1: '" + PRIVATE + "'}}\n"})
            result = tools.execute('benchmark_fit', {})
            self.assertFalse(result['passed'])
            self.assertFalse(tools.benchmark_is_current())
            self.assertEqual(result['diagnostics']['diagnostic_code'], 'non_string_model_state_key')
            self.assertIn('str(h)', result['diagnostics']['hint'])
            self.assertNotIn(PRIVATE, json.dumps(result))
            with self.assertRaises(CandidateExecutionError):
                tools.execute('validate_candidate', {})
            self.assertFalse(tools.validation_is_current())

    def test_valid_string_key_models_reach_predict_through_actual_worker_json_transport(self):
        code = '''def fit(history, horizons):
    learned_return = history[-1]['close'] / history[0]['close'] - 1.0
    return {'h': {str(h): {'coefficient': learned_return} for h in horizons}}

def predict(history, state, horizons):
    return [{'symbol': 'A', 'horizon': h,
             'prediction': state['h'][str(h)]['coefficient']} for h in horizons]
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'pipeline.py').write_text(code)
            history = [{'symbol': 'A', 'date': '2020-01-01', 'close': 10.0},
                       {'symbol': 'A', 'date': '2020-01-02', 'close': 12.0}]
            state = invoke_candidate(root, Executor(), 'fit', history, [1, 3])
            self.assertEqual(set(state['h']), {'1', '3'})
            predictions = invoke_candidate(root, Executor(), 'predict', history, [1, 3], state=state)
            self.assertTrue(all(abs(row['prediction'] - 0.2) < 1e-12 for row in predictions))

    def test_constant_warning_uses_all_raw_rows_and_exact_outputs_per_horizon(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            metrics = {str(h): {'count': 2, 'raw': {'mae': 0.01}, 'zero_baseline': {'mae': 0.01}}
                       for h in [1, 3, 5]}
            rows = [{'horizon': h, 'prediction': 0.0, 'prob_up': 0.5, 'abstain': True}
                    for h in [1, 3, 5] for _ in range(2)]
            rows[2]['prediction'] = 1e-12  # Do not round to zero before checking.
            rows[4]['prob_up'] = 0.500000000001
            warning = tools.validation_review(metrics, rows)['constant_output_warnings']
            self.assertEqual([w['horizon'] for w in warning], ['1'])
            self.assertEqual(warning[0]['count'], 2)
            self.assertNotIn('target', json.dumps(warning))
            self.assertEqual(tools.validation_review(metrics, [])['constant_output_warnings'], [])
            self.assertEqual(tools.validation_review(metrics, rows[:1])['constant_output_warnings'], [])

    def constant_validation(self, tools):
        rows = [{'horizon': 1, 'prediction': 0.0, 'prob_up': 0.5} for _ in range(2)]
        report = {'metrics': {'1': {'count': 2, 'raw': {'mae': 0.01}, 'zero_baseline': {'mae': 0.01}}},
                  'blocks': [], 'rows': rows}
        tools.execute('benchmark_fit', {})
        with patch('forecast_agents.tools.workspace.evaluate', return_value=report):
            result = tools.execute('validate_candidate', {})
        tools.last_audit_hash = tools.last_validation_hash  # Fixed audit fixture.
        return result

    def review(self, **extra):
        return {'return_target': 'Intentional zero-return baseline after checking fit/predict transport',
                'direction_target': 'Intentional probability 0.5 baseline for direction',
                'validation_assessment': 'Uninformative baseline; no learned forecasting claim',
                'accept_warnings': True, **extra}

    def test_final_completion_requires_constant_explanation_and_explicit_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            result = self.constant_validation(tools)
            self.assertTrue(result['validation_review']['constant_output_warnings'])
            self.assertEqual(result['validation_review']['severe_warnings'], [])
            for role in ['single', 'auditing']:
                args = finish('completed', review=self.review()).message.tool_calls[0].arguments
                with self.subTest(role=role), self.assertRaisesRegex(ValueError, 'constant_output_explanation'):
                    tools.completion_evidence(role, args)
                reason = 'Intentional zero/0.5 baseline, checked JSON transport and defaults; no useful learned forecasts.'
                review = self.review(constant_output_explanation=reason, accept_warnings=False)
                with self.assertRaisesRegex(ValueError, 'accept_warnings=true'):
                    tools.completion_evidence(role, {**args, 'review': review})
                evidence = tools.completion_evidence(role, {**args, 'review': {**review, 'accept_warnings': True}})
                self.assertEqual(evidence['candidate_hash'], result['candidate_hash'])
                self.assertTrue(evidence['validation']['validation_review']['constant_output_warnings'])

    def test_compact_closing_preserves_warning_and_requests_explicit_baseline_explanation(self):
        with tempfile.TemporaryDirectory() as directory:
            tools = self.tools(Path(directory))
            self.constant_validation(tools)
            # Same valid zero baseline may be accepted only after an explicit explanation.
            backend = ReplayBackend([finish('completed', review=self.review()), finish('completed', review=self.review(
                constant_output_explanation='Intentional zero baseline; state transport inspected; no useful learned prediction.'))])
            runner = AgentRunner(backend, tools, tools.budget, tools.events,
                                 scheduling=SchedulingConfig(force_tool_choice=True))
            runner.allowance('single').finalizing = True
            result = runner.run_stage('single', [])
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(runner.allowance('single').policy_corrections, 1)
            self.assertEqual(tools.budget.llm_calls, 2)
            self.assertEqual(tools.budget.tool_calls, 2)
            for request in backend.requests:
                text = '\n'.join(m.text for m in request.messages)
                self.assertIn('zero_return_half_probability', text)
                self.assertIn('constant_output_explanation', text)


if __name__ == '__main__':
    unittest.main()
