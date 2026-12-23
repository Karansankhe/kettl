import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TextIO

from jsonschema.validators import validator_for

from ..config.schemas import EvalConfig
from ..core import BaseEvaluator, BaseInferenceEngine
from ..data_workflows import _atomic_jsonl
from ..diagnostics import emit
from ..limits import WorkLimitExceeded, enforce_limit
from .judge import InvalidJudgeVerdict
from ..inference.local import TransformersEngine

Metric = Callable[[Mapping[str, Any]], float]


def exact_match(row: Mapping[str, Any]) -> float:
    return float(row["prediction"] == row["reference"])


class EvaluationRunner(BaseEvaluator):
    def __init__(
        self, config: EvalConfig, metrics: Mapping[str, Metric] | None = None,
        prediction_engine: BaseInferenceEngine | None = None,
    ) -> None:
        self.config = config
        self.prediction_engine = prediction_engine if prediction_engine is not None else (
            TransformersEngine(config.prediction_model) if config.prediction_model else None
        )
        self.criteria_scorer = None
        if config.metric == "json_schema":
            if config.schema_file is None:
                raise ValueError("json_schema requires schema_file")
            schema = json.loads(Path(config.schema_file).read_text(encoding="utf-8"))
            if not isinstance(schema, (dict, bool)):
                raise ValueError("Expected a JSON Schema object or boolean")
            validator_class = validator_for(schema)
            validator_class.check_schema(schema)
            validator = validator_class(schema)
            self.score: Metric = lambda row: float(validator.is_valid(row["prediction"]))
        elif config.metric == "exact_match":
            self.score = exact_match
        elif config.judge is not None:
            from .judge import LLMJudge

            judge = LLMJudge(config.judge)
            self.score = judge
            if config.judge.criteria:
                self.criteria_scorer = judge.score_criteria
        elif metrics is not None and config.metric in metrics:
            self.score = metrics[config.metric]
        else:
            raise ValueError(f"Unknown metric: {config.metric}")

    def _fill_prediction(self, row: dict[str, Any]) -> None:
        if self.prediction_engine is None or "prediction" in row:
            return
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A missing prediction requires a nonempty prompt.")
        row["prediction"] = self.prediction_engine.generate(prompt)

    def evaluate(self) -> dict[str, str | int | float | dict[str, float]]:
        output = self.config.predictions_file
        if output is None:
            return self._evaluate()
        inputs = [self.config.dataset, self.config.schema_file]
        if any(path and Path(path).resolve() == Path(output).resolve() for path in inputs):
            raise ValueError("Use a distinct predictions_file to preserve evaluation inputs.")
        with _atomic_jsonl(output) as stream:
            return self._evaluate(stream)

    def _evaluate(self, predictions: TextIO | None = None) -> dict[str, str | int | float | dict[str, float]]:
        total = 0.0
        count = failed = invalid_verdicts = attempted = 0
        criterion_totals: dict[str, float] = {}
        agreement: dict[str, float] = {}
        path = Path(self.config.dataset)
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                attempted += 1
                enforce_limit("Evaluation record count", attempted, self.config.max_records)
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                    self._fill_prediction(row)
                    criteria = self.criteria_scorer(row) if self.criteria_scorer else {}
                    score = sum(criteria.values()) / len(criteria) if criteria else self.score(row)
                    matches = self._compare_labels(row, criteria or {"rubric": score}) if self.config.calibrate else {}
                    if not math.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError("metric score must be finite and in [0, 1]")
                    if predictions is not None:
                        artifact = {key: row[key] for key in ("prediction", "reference") if key in row}
                        artifact["id"] = row.get("id", str(number))
                        artifact_line = json.dumps(artifact, ensure_ascii=False, allow_nan=False)
                except WorkLimitExceeded:
                    raise
                except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
                    invalid = isinstance(exc, InvalidJudgeVerdict)
                    invalid_verdicts += int(invalid)
                    emit("evaluation_row", "invalid_judge_verdict" if invalid else "failed",
                         row=number, error_type=type(exc).__name__)
                    if self.config.error_policy == "skip":
                        failed += 1
                        continue
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                if predictions is not None:
                    predictions.write(artifact_line + "\n")
                for name, matched in matches.items():
                    agreement[name] = agreement.get(name, 0.0) + matched
                for name, value in criteria.items():
                    criterion_totals[name] = criterion_totals.get(name, 0.0) + value
                total += score
                count += 1
        if failed and count == 0:
            raise ValueError(f"{path}: all {failed} evaluation rows failed")
        if count == 0:
            raise ValueError(f"{path}: no evaluation rows")
        report: dict[str, str | int | float | dict[str, float]] = {
            "metric": self.config.metric, "count": count, "score": total / count,
        }
        if self.config.error_policy == "skip":
            report["failed"] = failed
            if self.config.judge is not None:
                report["invalid_judge_verdicts"] = invalid_verdicts
                report["invalid_judge_verdict_rate"] = invalid_verdicts / attempted
        if criterion_totals:
            report["criteria"] = {name: value / count for name, value in criterion_totals.items()}
        if agreement:
            report["human_agreement"] = {name: value / count for name, value in agreement.items()}
        return report

    @staticmethod
    def _compare_labels(row: dict[str, Any], scores: dict[str, float]) -> dict[str, float]:
        label = row.get("human_labels")
        if not isinstance(label, dict) or label.keys() != scores.keys():
            raise ValueError("human_labels must contain the exact criterion names, or rubric for a single rubric.")
        if any(type(value) is not int or value not in (0, 1) for value in label.values()):
            raise ValueError("Human labels must be integer 0 or 1.")
        return {name: float(score == label[name]) for name, score in scores.items()}
