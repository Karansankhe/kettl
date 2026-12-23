import json
import math
from decimal import Decimal
from pathlib import Path
from typing import Any

from ..config.gates import CheckConfig


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _number(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite JSON number: {value}")
    return number


def read_report(path: str) -> dict[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_object,
                             parse_float=_number, parse_constant=_number)
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object.")
        return payload
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _field(report: dict[str, Any], path: str, source: str) -> Any:
    value: Any = report
    for part in path.split("."):
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isascii() and part.isdecimal() and len(part) <= 10:
            index = int(part)
            if index >= len(value):
                raise ValueError(f"{source} is missing field {path}.")
            value = value[index]
        else:
            raise ValueError(f"{source} is missing field {path}.")
    if value is None or value == "" or value == [] or value == {}:
        raise ValueError(f"{source} field {path} is empty.")
    return value


def metric_value(report: dict[str, Any], path: str, source: str) -> float:
    value = _field(report, path, source)
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{source} metric {path} must be a finite JSON number.")


def _same(left: Any, right: Any) -> bool:
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def check_release(config: CheckConfig) -> dict[str, Any]:
    candidate = read_report(config.report)
    baseline = read_report(config.baseline) if config.baseline is not None else None
    return evaluate_gate(config, candidate, baseline)


def evaluate_gate(config: CheckConfig, candidate: dict, baseline: dict | None) -> dict[str, Any]:
    for path, expected in config.expected.items():
        if not _same(_field(candidate, path, "candidate"), expected):
            raise ValueError(f"Candidate field {path} does not match the pinned value.")
        if baseline is not None and not _same(_field(baseline, path, "baseline"), expected):
            raise ValueError(f"Baseline field {path} does not match the pinned value.")
    if baseline is not None:
        for path in config.match:
            if not _same(_field(candidate, path, "candidate"), _field(baseline, path, "baseline")):
                raise ValueError(f"Reports are incompatible at {path}.")
    checks = []
    for rule in config.rules:
        value = metric_value(candidate, rule.metric, "candidate")
        reference = None
        measured = value
        if rule.op in {"min_gain", "max_drop", "max_increase"}:
            assert baseline is not None  # The configuration requires a baseline for regression rules.
            reference = metric_value(baseline, rule.metric, "baseline")
            delta = Decimal(str(value)) - Decimal(str(reference))
            measured = float(-delta if rule.op == "max_drop" else delta)
            if not math.isfinite(measured):
                raise ValueError(f"Regression for {rule.metric} exceeds the numeric range.")
        passed = measured >= rule.limit if rule.op in {"min", "min_gain"} else measured <= rule.limit
        checks.append({"metric": rule.metric, "op": rule.op, "limit": rule.limit,
                       "candidate": value, "baseline": reference, "measured": measured, "passed": passed})
    return {"passed": all(check["passed"] for check in checks), "checks": checks}
