import csv
import hashlib
import json
from pathlib import Path

from ..evals.runner import Metric
from ..config.artifacts import ValidateArtifactsConfig
from .suite import normalized_label


def score_slices(work: Path, predictions: Path, score: Metric, labels: set[str], metric: str) -> dict:
    slices = json.loads((work / "slices.json").read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in map(json.loads, predictions.read_text(encoding="utf-8").splitlines())}
    results = {}
    for name, ids in slices.items():
        count = len(ids)
        accuracy = sum(score(rows[row_id]) for row_id in ids) / count
        invalid = None
        if labels:
            invalid = sum(normalized_label(rows[row_id]["prediction"]) not in labels for row_id in ids) / count
        elif metric == "json_schema":
            invalid = 1 - accuracy
        results[name] = {"rows": count, "score": accuracy, "invalid_rate": invalid}
    return results


def publish_report(output: Path, report: dict) -> None:
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    results = report["results"]
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["artifact", *next(iter(results.values()))])
        writer.writeheader()
        for name, metrics in results.items():
            row = {"artifact": name, **metrics}
            if "slices" in row:
                row["slices"] = json.dumps(row["slices"], sort_keys=True)
            writer.writerow(row)


def base_identity(base: dict) -> dict:
    if base.get("revision") is not None:
        return {"model": base["model"].casefold(), "revision": base["revision"].casefold()}
    digest = base.get("comparison_sha256", base.get("sha256"))
    if not isinstance(digest, str) or not digest:
        raise ValueError("The export manifest is missing the local base identity.")
    return {"local_sha256": digest}


def request_metadata(config: ValidateArtifactsConfig, manifest: dict) -> dict:
    metadata = {}
    endpoint = config.endpoint
    if endpoint is not None:
        metadata["endpoint"] = {
            "model": endpoint.model, "reported_model": endpoint.reported_model or endpoint.model,
            "expected_artifact": endpoint.artifact,
            "expected_artifact_sha256": manifest["artifacts"][endpoint.artifact]["sha256"],
            "runtime_profile": endpoint.runtime_profile,
        }
    if config.prompt_prefix is not None:
        metadata["prompt_prefix_sha256"] = hashlib.sha256(config.prompt_prefix.encode()).hexdigest()
    return metadata
