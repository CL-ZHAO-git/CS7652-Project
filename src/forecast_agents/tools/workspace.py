import json
import hashlib
import tempfile
import ast
import re
import time
from dataclasses import asdict
from pathlib import Path

from forecast_agents.evaluation.evaluator import evaluate, freeze_solution, invoke_candidate, summary_metrics, validate_predictions
from forecast_agents.evaluation.audit import audit_candidate, AuditFailure
from forecast_agents.tools.privacy import DataAccessError, describe_panel, execution_summary, rounded_summary
from forecast_agents.runtime.errors import CandidateExecutionError, PredictionContractError


def _schema(name, description, properties, required):
    return {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties,
                           "required": required, "additionalProperties": False}}


STRING = {"type": "string"}
STRINGS = {"type": "array", "items": STRING}
REVIEW = {"type": "object", "properties": {
    "return_target": {**STRING, "description": "Actual code path/check showing numeric close[t+h]/close[t]-1 regression labels; cite source or check artifacts."},
    "direction_target": {**STRING, "description": "Actual separate direction-label path/check: 1 iff return > 0, else 0."},
    "validation_assessment": {**STRING, "description": "Decision and reason using current-hash validation, baseline and degradation warnings. No test feedback."},
    "accept_warnings": {"type": "boolean", "description": "Explicitly accept current severe or constant-output warnings with an explanation; otherwise revise/reject."},
    "constant_output_explanation": {**STRING, "description": "Required only for zero-return/0.5-probability warnings: explain an intentional baseline or known model/default-path limitation; cite JSON state transport and predict checks. Do not claim useful learned predictions."}},
    "required": ["return_target", "direction_target", "validation_assessment", "accept_warnings"],
    "additionalProperties": False}
PROTECTED_NAMES = {"task.json", "pipeline_contract.md"}
TOOL_DEFINITIONS = (
    _schema("describe_data", "Compute local, rounded development-panel statistics; returns no raw rows or price series.", {}, []),
    _schema("read_validation_summary", "Read controller aggregate validation metrics, current_source hash status and development degradation warnings; no prediction rows.", {}, []),
    _schema("benchmark_fit", "Run fit, JSON state transport and predict-schema smoke checks on the longest development training prefix in the configured executor. Each job uses the same deadline. Returns hash, counts and timing only, never model state or predictions. Run immediately after obtaining a pipeline and repair failures while work is allowed. Required before completed; no guarantee for larger future histories.", {}, []),
    _schema("audit_candidate", "Audit a complete validated pipeline plus features, not features alone. Requires solution/pipeline.py and features.py:features_at(history, origin). Feature-only stages should use local helper tests. Returns aggregate pass/evidence only.", {}, []),
    _schema("list_files", "List relative workspace files.", {}, []),
    _schema("read_file", "Read a text-file preview: offset >= 0 and max_chars from 1 to 8000. "
            "Follow next_offset for subsequent pages; offsets count characters, not lines. "
            "Data previews are capped at 1000 characters; analyze full data using a Python script.",
            {"path": STRING, "offset": {"type": "integer", "minimum": 0},
             "max_chars": {"type": "integer", "minimum": 1, "maximum": 8000}}, ["path"]),
    _schema("write_file", "Create or replace a workspace text file; data/ is read-only.",
            {"path": STRING, "content": STRING}, ["path", "content"]),
    _schema("run_python", "Run a workspace Python script with a bounded deadline.", {"path": STRING}, ["path"]),
    _schema("validate_candidate", "Evaluate solution/ on historical validation only, overall and per "
            "walk-forward fold; no test feedback. Compare raw with zero_baseline (all rows), or served "
            "with zero_baseline_served (identical non-abstained rows). Reports MAE/MSE/RMSE plus direction "
            "cross entropy/accuracy when prob_up exists; compare to the matching half-probability baseline. "
            "raw is not unshrunk predictions.", {}, []),
    _schema("finish_stage", "Finish this stage or request a bounded revision. Call alone. "
            "Omit next_role for completed/rejected; only revise specifies a next_role. "
            "Modeling completed requires current-source validation. Auditing/single completed also requires "
            "review: code-based return/direction target checks and an explicit current-validation assessment. "
            "Keep findings short; use artifact paths instead of embedding reports.",
            {"status": {"type": "string", "enum": ["completed", "revise", "rejected"]},
             "artifacts": STRINGS, "findings": STRINGS, "recommendations": STRINGS,
             "review": REVIEW,
             "next_role": {"type": "string", "enum": ["", "diagnosis", "features", "modeling"],
                           "description": "Revision target only. Omit for completed/rejected."}},
            ["status", "artifacts", "findings", "recommendations"]),
)


def validate_arguments(value, schema):
    kind = schema["type"]
    valid = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str), "integer": type(value) is int,
             "boolean": type(value) is bool}[kind]
    if not valid:
        raise ValueError(f"Expected {kind}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("Unsupported enum value")
    if kind == "integer" and (("minimum" in schema and value < schema["minimum"])
                              or ("maximum" in schema and value > schema["maximum"])):
        # These bounds apply to read_file only. Never echo attempted values or paths.
        raise DataAccessError("read_file requires offset >= 0 and 1 <= max_chars <= 8000. "
                              "Use the returned next_offset to read another page; offsets count characters, not lines.")
    if kind == "object":
        if not set(schema.get("required", ())).issubset(value):
            raise ValueError("Missing required tool arguments")
        if set(value) - set(schema["properties"]):
            raise ValueError("Unexpected tool arguments")
        for key, item in value.items():
            validate_arguments(item, schema["properties"][key])
    elif kind == "array":
        for item in value:
            validate_arguments(item, schema["items"])


class WorkspaceTools:
    definitions = TOOL_DEFINITIONS

    def __init__(self, root, development_panel, task, executor, budget, events,
                 execution_timeout=15.0, summaries_only=False):
        self.root = Path(root).resolve()
        self.panel, self.task = development_panel, task
        self.executor, self.budget, self.events = executor, budget, events
        self.execution_timeout = execution_timeout
        self.validation_count = 0
        self.last_validation_hash = None
        self.last_audit_hash = None
        self.last_benchmark_hash = None
        self.last_benchmark_summary = None
        self.summaries_only = summaries_only
        self.owned_files = {}
        self.owned_keys = {}
        self.trusted_inputs = {name: (self.root / name).read_text(encoding="utf-8")
                               for name in ("task.json", "PIPELINE_CONTRACT.md") if (self.root / name).is_file()}
        self.last_validation_summary = None
        self.last_validation_failure = None
        self.best_validation_metrics = {}
        self.best_validation_hashes = {}
        if summaries_only:
            descriptions = {
                "read_file": "Read only original task/contract text or unchanged agent-written files. offset >= 0, max_chars 1..8000; follow next_offset for pages (character offsets, not line numbers). Raw data/reports are blocked; use describe_data/read_validation_summary.",
                "run_python": "Execute local Python against local data. Returns status and sanitized error type/line only; stdout/stderr and reports stay local. Use write_file for source edits.",
                "list_files": "List known task paths and agent-written paths only; runtime-created names are withheld.",
            }
            self.definitions = tuple({**tool, "description": descriptions.get(tool["name"], tool["description"])}
                                     for tool in TOOL_DEFINITIONS)

    def error_result(self, exc):
        if isinstance(exc, CandidateExecutionError):
            recorded = asdict(exc.execution)
            if self.events is not None:
                self.events.emit("candidate_execution_failure", operation=exc.operation, execution=recorded)
            result = execution_summary(recorded, self.owned_files, self.known_debug_keys())
            result.update(error=str(exc), operation=exc.operation)
            return result
        if not self.summaries_only or isinstance(exc, (DataAccessError, PredictionContractError)):
            return {"is_error": True, "error": str(exc)}
        # Candidate exceptions can contain raw values, source excerpts or printed data.
        return {"is_error": True, "error_type": type(exc).__name__,
                "error": "Local tool failed; details remain in local logs. Use controller summaries and execution status for feedback."}

    def known_debug_keys(self):
        # Only strings already authored by the LLM or declared in the public task.
        keys = {str(h) for h in self.task.horizons} if self.task is not None else set()
        for path, values in self.owned_keys.items():
            source = self.root / path
            if source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == self.owned_files.get(path):
                keys.update(values)
        return keys

    def validation_is_current(self):
        if self.last_validation_hash is None:
            return False
        with tempfile.TemporaryDirectory(prefix="forecast-hash-") as directory:
            try:
                return freeze_solution(self.root / "solution", Path(directory) / "source") == self.last_validation_hash
            except (ValueError, OSError):
                return False

    def audit_is_current(self):
        return (self.last_audit_hash is not None and self.last_audit_hash == self.last_validation_hash
                and self.validation_is_current())

    def benchmark_is_current(self):
        if not self.last_benchmark_hash or not (self.last_benchmark_summary or {}).get("passed"):
            return False
        return self._hash_is_current(self.last_benchmark_hash)

    def benchmark_view(self):
        if self.last_benchmark_summary is None:
            return None
        return {**self.last_benchmark_summary,
                "current_source": bool(self.last_benchmark_hash and self._hash_is_current(self.last_benchmark_hash))}

    def _hash_is_current(self, digest):
        with tempfile.TemporaryDirectory(prefix="forecast-hash-") as directory:
            try:
                return freeze_solution(self.root / "solution", Path(directory) / "source") == digest
            except (ValueError, OSError):
                return False

    def completion_state(self, role):
        if role not in {"modeling", "auditing", "single"}:
            return {"phase": "handoff", "required_calls": 1, "next_tool": "finish_stage",
                    "can_complete": True}
        exists = (self.root / "solution/pipeline.py").is_file()
        validated = self.validation_is_current()
        benchmark = self.benchmark_view()
        benchmarked = bool(benchmark and benchmark["current_source"] and benchmark.get("passed"))
        audited = self.audit_is_current() if role in {"auditing", "single"} else False
        failed_benchmark = bool(benchmark and benchmark["current_source"] and not benchmark.get("passed"))
        validation_failure = self.validation_failure_view()
        failed_validation = bool(validation_failure and validation_failure["current_source"])
        if not exists:
            phase, next_tool = "missing_candidate", None
        elif failed_benchmark:
            phase, next_tool = "fit_benchmark_failed", None
        elif not benchmarked:
            phase, next_tool = "needs_fit_benchmark", "benchmark_fit"
        elif failed_validation:
            phase, next_tool = "validation_failed", None
        elif not validated:
            phase, next_tool = "needs_validation", "validate_candidate"
        elif role in {"auditing", "single"} and not audited:
            phase, next_tool = "needs_audit", "audit_candidate"
        else:
            phase, next_tool = "ready", "finish_stage"
        return {"phase": phase, "next_tool": next_tool, "can_complete": phase == "ready",
                "current_source_validated": validated, "current_source_benchmarked": benchmarked,
                "current_source_audited": audited,
                "fit_benchmark": benchmark,
                "validation_failure": validation_failure,
                "benchmark_guidance": ("Historical benchmark belongs to different source; current benchmark status "
                                       "is unknown. Run benchmark_fit before inferring success/failure from the old diagnostics."
                                       if benchmark and not benchmark["current_source"] else None),
                "required_calls": (1 + int(not benchmarked) + int(not validated)
                                   + int(role in {"auditing", "single"} and not audited))
                                  if exists and not failed_benchmark and not failed_validation else 1}

    def validation_failure_view(self):
        if self.last_validation_failure is None:
            return None
        return {**self.last_validation_failure,
                "current_source": self._hash_is_current(self.last_validation_failure["candidate_hash"])}

    def validation_view(self):
        if self.last_validation_summary is None:
            raise DataAccessError("No validation summary yet; call validate_candidate first")
        return {**self.last_validation_summary, "current_source": self.validation_is_current()}

    def validation_review(self, metrics, rows=()):
        """Development-only warning flags, never a model-quality pass/fail gate."""
        warnings = []
        constant_warnings = []
        rows_by_horizon = {}
        for row in rows:
            if isinstance(row, dict) and "horizon" in row:
                rows_by_horizon.setdefault(str(row["horizon"]), []).append(row)
        for horizon, metric in metrics.items():
            predictions = rows_by_horizon.get(str(horizon), [])
            if (predictions and len(predictions) == metric.get("count")
                    and all(r.get("prediction") == 0.0 and r.get("prob_up") == 0.5 for r in predictions)):
                constant_warnings.append({"horizon": horizon, "code": "zero_return_half_probability",
                                          "count": len(predictions),
                                          "hint": "All raw validation forecasts are zero with prob_up=0.5. Check JSON state transport and missing-model defaults. An intentional baseline is permitted with explicit explanation; this is not proof of a bug or useful learned prediction."})
            mae = metric.get("raw", {}).get("mae")
            zero = metric.get("zero_baseline", {}).get("mae")
            if mae is None:
                continue
            if zero is not None and mae > 2 * zero:
                warnings.append({"horizon": horizon, "code": "mae_gt_2x_zero",
                                 "mae": mae, "reference_mae": zero})
            previous = self.best_validation_metrics.get(horizon, {})
            previous_mae = previous.get("raw", {}).get("mae")
            if (previous_mae is not None and previous.get("count") == metric.get("count")
                    and mae > 2 * previous_mae):
                warnings.append({"horizon": horizon, "code": "mae_gt_2x_prior_best",
                                 "mae": mae, "reference_mae": previous_mae,
                                 "reference_candidate_hash": self.best_validation_hashes[horizon]})
        return {"scope": "Development all-row MAE; >2x zero or best prior successful validation on the same fixed samples. Warnings require explicit review, not baseline superiority.",
                "severe_warnings": warnings, "constant_output_warnings": constant_warnings}

    def completion_evidence(self, role, arguments):
        """Attach controller evidence; semantic review is an agent attestation."""
        validate_arguments(arguments, next(t for t in self.definitions if t["name"] == "finish_stage")["parameters"])
        if arguments.get("status") != "completed" or role not in {"modeling", "auditing", "single"}:
            return {}
        if not self.validation_is_current():
            raise DataAccessError("Completion requires validate_candidate on the current source; old validation is stale")
        if not self.benchmark_is_current():
            raise DataAccessError("Completion requires a successful benchmark_fit on the current source; optimize slow training while work is allowed, or revise/reject")
        if role in {"auditing", "single"}:
            if not self.audit_is_current():
                raise DataAccessError("Final completion requires audit_candidate on the current validated source; incomplete checks must be revised or rejected")
            review = arguments.get("review", {})
            if not all(isinstance(review.get(key), str) and review[key].strip()
                       for key in ("return_target", "direction_target", "validation_assessment")):
                raise DataAccessError("Final completion requires review of actual numeric-return and separate direction-label code paths plus current validation; cite code/check evidence or revise/reject")
            validation_review = (self.last_validation_summary or {}).get("validation_review", {})
            warnings = validation_review.get("severe_warnings", [])
            if warnings and not review.get("accept_warnings", False):
                raise DataAccessError("Current validation has severe degradation warnings. Explicitly accept_warnings with a reason in review.validation_assessment, or revise/reject")
            if validation_review.get("constant_output_warnings"):
                if not review.get("constant_output_explanation", "").strip():
                    raise DataAccessError("Current validation has zero-return/0.5-probability output warnings. Check JSON state transport and defaults, then explicitly explain intentional baseline selection or a known limitation in review.constant_output_explanation; otherwise revise/reject")
                if not review.get("accept_warnings", False):
                    raise DataAccessError("Constant-output warnings require explicit review.accept_warnings=true plus constant_output_explanation, or revise/reject")
        # Do not use findings written by the model as the authoritative metrics.
        view = self.validation_view()
        return {"candidate_hash": self.last_validation_hash,
                "fit_benchmark": self.benchmark_view(),
                "validation": {k: view[k] for k in ("candidate_hash", "current_source", "metrics", "validation_review")
                               if k in view}}

    def path(self, relative, write=False):
        # Forward-slash relative paths only, so tool behavior is identical on every OS.
        if (not isinstance(relative, str) or not relative or Path(relative).is_absolute()
                or relative.startswith("/") or "\\" in relative or ":" in relative):
            raise ValueError("A nonempty relative path with forward slashes is required")
        target = (self.root / relative).resolve()
        if not target.is_relative_to(self.root) or target == self.root:
            raise ValueError("Path escapes the workspace")
        # Case-insensitive, because macOS and Windows file systems usually are.
        parts = [part.casefold() for part in target.relative_to(self.root).parts]
        if write and (parts[0] == "data" or parts[-1] in PROTECTED_NAMES):
            raise ValueError("Task inputs are read-only")
        return target

    def execute(self, name, arguments):
        definitions = {tool["name"]: tool for tool in self.definitions}
        if name not in definitions:
            raise ValueError("Unknown tool")
        validate_arguments(arguments, definitions[name]["parameters"])
        if name == "describe_data":
            return describe_panel(self.panel, self.task)
        if name == "read_validation_summary":
            return self.validation_view()
        if name == "benchmark_fit":
            self.last_benchmark_hash = None
            self.last_benchmark_summary = None
            if self.panel is None or self.task is None:
                raise DataAccessError("benchmark_fit requires a development panel")
            if not (self.root / "solution/pipeline.py").is_file():
                raise DataAccessError("Write solution/pipeline.py before benchmark_fit")
            # Walk-forward final fitting first sees the entire development prefix.
            # Fixed-fit protocols only train through train_end.
            cutoff = self.task.train_end if self.task.refit == "none" else self.task.validation_end
            history = self.panel.history(cutoff)
            limit = min(self.execution_timeout, self.budget.remaining_seconds)
            if limit <= 0:
                raise TimeoutError("No time remains for benchmark_fit")
            summary = {"scope": "development_only", "fit_cutoff": cutoff,
                       "rows": len(history), "sessions": len({r["date"] for r in history}),
                       "job_limit_seconds": self.execution_timeout, "effective_limit_seconds": limit,
                       "budget_limited": limit < self.execution_timeout,
                       "future_runtime_guaranteed": False}
            with tempfile.TemporaryDirectory(prefix="forecast-benchmark-") as directory:
                snapshot = Path(directory) / "solution"
                digest = freeze_solution(self.root / "solution", snapshot)
                started = time.monotonic()
                operation = "fit"
                try:
                    state = invoke_candidate(snapshot, self.executor, "fit", history, self.task.horizons,
                                             timeout_seconds=limit)
                    fit_elapsed = time.monotonic() - started
                    summary["fit_wall_seconds"] = fit_elapsed
                    operation = "predict"
                    predict_limit = min(self.execution_timeout, self.budget.remaining_seconds)
                    if predict_limit <= 0:
                        raise TimeoutError("No time remains for prediction smoke check")
                    # invoke_candidate JSON-encodes state into a separate fresh
                    # worker; no fitted state or prediction rows reach the LLM.
                    predictions = invoke_candidate(snapshot, self.executor, "predict", history,
                                                   self.task.horizons, state=state, timeout_seconds=predict_limit)
                    validate_predictions(predictions, self.panel.symbols, self.task.horizons, require_prob_up=True)
                    summary.update(passed=True, timed_out=False, prediction_smoke_passed=True)
                except CandidateExecutionError as exc:
                    diagnostics = self.error_result(exc)
                    summary.update(passed=False, timed_out=exc.execution.timed_out, is_error=True,
                                   failed_operation=exc.operation, prediction_smoke_passed=False,
                                   error="Pipeline smoke check failed. Repair the feature/fit/predict interface; optimize training if timed out. Do not hide training exceptions or repeat unchanged checks while closing.",
                                   diagnostics=diagnostics)
                except (ValueError, RuntimeError, OSError) as exc:
                    summary.update(passed=False, timed_out=isinstance(exc, TimeoutError), is_error=True,
                                   failed_operation=operation, prediction_smoke_passed=False,
                                   error="Pipeline smoke check failed. Repair source before repeating; revise/reject if closing.",
                                   diagnostics={**self.error_result(exc), "operation": operation})
                elapsed = time.monotonic() - started
            summary.update(candidate_hash=digest, wall_seconds=elapsed,
                           near_job_limit=summary.get("fit_wall_seconds", elapsed) >= 0.5 * limit,
                           timing_scope="Includes isolated fit, JSON transport and predict-schema smoke check; fit_wall_seconds measures the fit portion. Not a CPU profile or forecast-quality guarantee.")
            self.last_benchmark_hash = digest
            self.last_benchmark_summary = rounded_summary(summary) if self.summaries_only else summary
            (self.root / "controller_fit_benchmark.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            if self.events is not None:
                self.events.emit("fit_benchmark", **summary)
            return self.benchmark_view()
        if name == "list_files":
            if self.summaries_only:
                return {"files": sorted(set(self.trusted_inputs) | set(self.owned_files) | {"data/history.json"}),
                        "runtime_files_withheld": True}
            return {"files": sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                                    if p.is_file() and not p.is_symlink())[:1000]}
        if name == "read_file":
            path = self.path(arguments["path"])
            offset, limit = arguments.get("offset", 0), arguments.get("max_chars", 8000)
            if offset < 0 or not 1 <= limit <= 8000:
                raise DataAccessError("read_file requires offset >= 0 and 1 <= max_chars <= 8000. Use next_offset for subsequent pages.")
            if self.summaries_only:
                relative = path.relative_to(self.root).as_posix()
                if relative in self.trusted_inputs:
                    content = self.trusted_inputs[relative]
                elif relative in self.owned_files:
                    raw = path.read_bytes()
                    if hashlib.sha256(raw).hexdigest() != self.owned_files[relative]:
                        raise DataAccessError("Source was modified by local execution. Rewrite code with write_file; runtime-produced content cannot be read into the LLM.")
                    content = raw.decode("utf-8")
                else:
                    raise DataAccessError("Data and runtime-produced reports are local-only. Use describe_data or read_validation_summary; only unchanged agent-written files can be read.")
                text = content[offset:offset + limit]
                truncated = offset + limit < len(content)
                return {"text": text, "truncated": truncated, "next_offset": offset + limit if truncated else None}
            is_data = path.relative_to(self.root).parts[0].casefold() == "data"
            limit = min(limit, 1000) if is_data else limit
            with path.open(encoding="utf-8") as stream:
                # Character offsets, not seek cookies or byte offsets; bound memory.
                remaining = offset
                while remaining:
                    skipped = stream.read(min(remaining, 8192))
                    if not skipped:
                        break
                    remaining -= len(skipped)
                text = stream.read(limit + 1)
            truncated = len(text) > limit
            result = {"text": text[:limit], "truncated": truncated,
                      "next_offset": offset + limit if truncated else None}
            if is_data:
                result["hint"] = "Preview only. Load the complete file in a workspace Python script; print compact statistics."
            return result
        if name == "write_file":
            if len(arguments["content"].encode()) > 1_000_000:
                raise ValueError("Tool write exceeds 1 MB")
            path = self.path(arguments["path"], write=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            # newline="\n": the agent's exact text, not CRLF-translated on Windows.
            path.write_text(arguments["content"], encoding="utf-8", newline="\n")
            self.owned_files[path.relative_to(self.root).as_posix()] = hashlib.sha256(arguments["content"].encode("utf-8")).hexdigest()
            relative = path.relative_to(self.root).as_posix()
            self.owned_keys[relative] = set()
            if path.suffix == ".py":
                try:
                    tree = ast.parse(arguments["content"])
                    self.owned_keys[relative] = {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                        and isinstance(node.value, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}|[0-9]{1,2}", node.value)}
                except (SyntaxError, ValueError, RecursionError):
                    pass
            return {"written": arguments["path"]}
        if name == "run_python":
            path = self.path(arguments["path"])
            if path.suffix != ".py":
                raise ValueError("Only Python scripts can be executed")
            result = self.executor.execute(self.root, str(path.relative_to(self.root)),
                                           timeout=min(self.execution_timeout, self.budget.remaining_seconds))
            recorded = asdict(result)
            if self.events is not None:
                self.events.emit("execution_output", script=arguments["path"], result=recorded)
            if self.summaries_only:
                return execution_summary(recorded, self.owned_files, self.known_debug_keys())
            preview = dict(recorded)
            for field, limit in (("stdout", 4000), ("stderr", 2000)):
                preview[field] = recorded[field][:limit]
                preview[field + "_truncated"] = len(recorded[field]) > limit
            if result.returncode or result.timed_out:
                return {"is_error": True, **preview}
            return preview
        if name == "audit_candidate":
            self.last_audit_hash = None
            if not (self.root / "solution/pipeline.py").is_file():
                raise DataAccessError("audit_candidate requires a complete solution/pipeline.py and current validation. It cannot audit features alone; run local feature smoke checks instead.")
            with tempfile.TemporaryDirectory(prefix="forecast-audit-") as directory:
                snapshot = Path(directory) / "solution"
                digest = freeze_solution(self.root / "solution", snapshot)
                if digest != self.last_validation_hash:
                    raise DataAccessError("Validate the current candidate before audit_candidate")
                try:
                    report = audit_candidate(self.panel, self.task, snapshot, self.executor,
                                             self.execution_timeout, self.budget.remaining_seconds)
                except AuditFailure as exc:
                    raise DataAccessError(str(exc)) from None
            self.last_audit_hash = digest
            result = {"candidate_hash": digest, **report}
            (self.root / "controller_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            self.events.emit("candidate_audit", **result)
            return rounded_summary(result) if self.summaries_only else result
        if name == "validate_candidate":
            self.last_validation_hash = None
            self.last_validation_summary = None
            if not (self.root / "solution/pipeline.py").is_file():
                raise DataAccessError("No solution/pipeline.py exists. Write the fit/predict pipeline before validate_candidate; feature-only checks use run_python.")
            self.validation_count += 1
            snapshot = self.root.parent / "validation_snapshots" / str(self.validation_count)
            digest = freeze_solution(self.root / "solution", snapshot)
            try:
                report = evaluate(self.panel, self.task, snapshot, self.executor, "validation",
                                  self.execution_timeout, self.budget.remaining_seconds, require_prob_up=True)
            except (ValueError, RuntimeError, OSError) as exc:
                self.last_validation_failure = {"candidate_hash": digest,
                                                "error_type": type(exc).__name__,
                                                "operation": getattr(exc, "operation", "validation"),
                                                "guidance": "Validation failed on this source. Repair and recheck while work is allowed; if closing, revise/reject instead of repeating the unchanged failing check."}
                raise
            self.last_validation_failure = None
            target = self.root / "validation.json"
            # Validation targets are historical development data, never final targets.
            target.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
            self.last_validation_hash = digest
            self.events.emit("validation", candidate_hash=digest, metrics=report["metrics"])
            result = {"report": "validation.json", "candidate_hash": digest,
                      "metrics": summary_metrics(report["metrics"]), "folds": report["blocks"],
                      "validation_review": self.validation_review(report["metrics"], report["rows"])}
            self.last_validation_summary = rounded_summary(result) if self.summaries_only else result
            for horizon, metric in report["metrics"].items():
                mae = metric.get("raw", {}).get("mae")
                previous = self.best_validation_metrics.get(horizon, {})
                previous_mae = previous.get("raw", {}).get("mae")
                if mae is not None and (previous_mae is None or previous.get("count") != metric.get("count")
                                        or mae < previous_mae):
                    self.best_validation_metrics[horizon] = metric
                    self.best_validation_hashes[horizon] = digest
            return self.validation_view()
        if name == "finish_stage":
            arguments = {"next_role": "", **arguments}
            for artifact in arguments["artifacts"]:
                if not self.path(artifact).is_file():
                    raise ValueError(f"Missing declared artifact: {artifact}")
            if arguments["status"] == "revise" and not arguments["next_role"]:
                raise ValueError("Revision requires next_role")
            if arguments["status"] != "revise" and arguments["next_role"]:
                raise ValueError("next_role is only valid for revisions")
            return {"finished": True, **arguments}
        raise AssertionError("Unreachable tool")
