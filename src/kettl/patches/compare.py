import json
import math
from pathlib import Path

from ..artifacts.files import publish_bundle
from ..config import load_config
from ..config.gates import CheckConfig
from ..config.patches import PatchCompareConfig
from ..evals.gates import evaluate_gate, metric_value, read_report

_MATCH = (
    "protocol", "metric", "suite.dataset_sha256", "suite.slices_sha256", "quantization", "base_identity",
    "runtime.max_new_tokens", "runtime.max_input_chars", "endpoint.runtime_profile",
    "endpoint.expected_artifact",
)


def _measurements(report: dict, name: str) -> dict[str, float]:
    values = {
        "target_score": metric_value(report, "results.served.slices.target.score", name),
        "unrelated_score": metric_value(report, "results.served.slices.unrelated.score", name),
        "score": metric_value(report, "results.served.score", name),
        "invalid_rate": metric_value(report, "results.served.invalid_rate", name),
        "p95_prediction_ms": metric_value(report, "results.served.p95_prediction_ms", name),
    }
    if any(not 0 <= value <= 1 for key, value in values.items() if key != "p95_prediction_ms"):
        raise ValueError(f"{name} scores and invalid rates must be in [0, 1].")
    if values["p95_prediction_ms"] < 0:
        raise ValueError(f"{name} p95 latency must be nonnegative.")
    return values


def _totals(attempts: list[dict]) -> dict[str, float]:
    try:
        return {name: math.fsum(row[name] for row in attempts) for name in ("elapsed_seconds", "cost")}
    except OverflowError as exc:
        raise ValueError("Cumulative time or cost exceeds the supported numeric range.") from exc


def compare_patches(config: PatchCompareConfig) -> dict:
    policy = load_config(config.gate)
    if not isinstance(policy, CheckConfig) or policy.baseline is None:
        raise ValueError("The comparison gate must be a task: check recipe with a baseline report.")
    baseline = read_report(policy.baseline)
    original = baseline.get("export_source")
    if not isinstance(original, dict) or original.get("kind") != "full_checkpoint" or original.get("is_base") is not True:
        raise ValueError("The comparison baseline must export the original local base checkpoint.")
    baseline_metrics = _measurements(baseline, "baseline")
    metric = baseline.get("metric")
    if metric not in {"label_exact_match", "json_schema"}:
        raise ValueError("Patch comparisons require a label or JSON Schema suite to measure invalid outputs.")
    metric_input = "suite.labels_sha256" if metric == "label_exact_match" else "suite.schema_sha256"
    matched = list(dict.fromkeys([*policy.match, *_MATCH, metric_input]))
    policy = policy.model_copy(update={"match": matched})
    candidates = {}
    for candidate in config.candidates:
        attempts = []
        first_pass = None
        for attempt in candidate.attempts:
            record = attempt.model_dump(mode="json", exclude_none=True)
            if attempt.report is None:
                record["passed"] = False
            else:
                report = read_report(attempt.report)
                expected_source = {"lora": "peft_adapter", "weight_patch": "weight_patch"}.get(candidate.method)
                source = report.get("export_source")
                if expected_source and (not isinstance(source, dict) or source.get("kind") != expected_source):
                    raise ValueError(f"The {candidate.method} report requires export source {expected_source}.")
                gate = evaluate_gate(policy, report, baseline)
                if candidate.method == "prompt":
                    if not report.get("prompt_prefix_sha256"):
                        raise ValueError("The prompt arm requires a report with an explicit prompt prefix.")
                    if report["endpoint"].get("expected_artifact_sha256") != baseline["endpoint"].get(
                        "expected_artifact_sha256"
                    ) or not report["endpoint"].get("expected_artifact_sha256"):
                        raise ValueError("The prompt arm must serve the same artifact as the baseline.")
                metrics = _measurements(report, candidate.method)
                record.update(
                    passed=gate["passed"], checks=gate["checks"], metrics=metrics,
                    delta_vs_baseline={name: value - baseline_metrics[name] for name, value in metrics.items()},
                )
                if gate["passed"] and first_pass is None:
                    first_pass = len(attempts) + 1
            attempts.append(record)
        candidates[candidate.method] = {
            "attempts": attempts, "totals": _totals(attempts), "first_passing_attempt": first_pass,
            "totals_to_first_pass": _totals(attempts[:first_pass]) if first_pass is not None else None,
        }
    comparison = {
        "protocol": "weight-patch-comparison-v1", "baseline_report": policy.baseline,
        "baseline_metrics": baseline_metrics, "currency": config.currency, "candidates": candidates,
    }
    with publish_bundle(config.output_dir) as output:
        (output / "comparison.json").write_text(
            json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    return {"output_dir": str(Path(config.output_dir)), **comparison}
