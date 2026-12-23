import json
import shutil
from pathlib import Path

from ..config.artifacts import ValidateArtifactsConfig
from ..limits import enforce_limit
from ..trainers.provenance import fingerprint


def normalized_label(value: str) -> str:
    return value.strip().casefold()


def _capture(path: str, destination: Path) -> str:
    shutil.copyfile(path, destination)
    digest = fingerprint(destination)
    assert digest is not None
    return digest


def prepare_suite(config: ValidateArtifactsConfig, work: Path) -> tuple[dict, set[str]]:
    captured = work / "source.jsonl"
    dataset_digest = _capture(config.dataset, captured)
    if config.dataset_sha256 and config.dataset_sha256 != dataset_digest:
        raise ValueError("Held-out dataset digest does not match dataset_sha256.")
    labels: set[str] = set()
    labels_digest = schema_digest = None
    if config.labels_file:
        path = work / "labels.json"
        labels_digest = _capture(config.labels_file, path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data or not all(
            isinstance(label, str) and normalized_label(label) for label in data
        ):
            raise ValueError("labels_file must contain a nonempty JSON array of label strings.")
        labels = {normalized_label(label) for label in data}
        if len(labels) != len(data):
            raise ValueError("labels_file contains duplicate normalized labels.")
    if config.schema_file:
        schema_digest = _capture(config.schema_file, work / "schema.json")
    seen = set()
    with captured.open(encoding="utf-8") as source, (work / "suite.jsonl").open("w", encoding="utf-8") as target:
        for line, raw in enumerate(source, 1):
            if not raw.strip():
                continue
            enforce_limit("Artifact validation row count", len(seen) + 1, config.max_records)
            row = json.loads(raw)
            if not isinstance(row, dict) or "prediction" in row:
                raise ValueError(f"Suite line {line} must be an object without a precomputed prediction.")
            prompt, identifier = row.get("prompt"), row.get("id", str(line))
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Suite line {line} requires a nonempty prompt.")
            if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
                raise ValueError(f"Suite line {line} requires a unique string id.")
            enforce_limit("Prompt characters", len(prompt), config.max_input_chars)
            seen.add(identifier)
            reference = row.get("reference", row.get("completion"))
            if config.metric != "json_schema" and not isinstance(reference, str):
                raise ValueError(f"Suite line {line} requires a string reference or completion.")
            if labels and normalized_label(reference) not in labels:
                raise ValueError(f"Suite line {line} has a reference outside labels_file.")
            target.write(json.dumps({"id": identifier, "prompt": prompt, "reference": reference},
                                    allow_nan=False, ensure_ascii=False) + "\n")
    if not seen:
        raise ValueError("The held-out suite is empty.")
    suite = {"dataset_sha256": dataset_digest, "labels_sha256": labels_digest,
             "schema_sha256": schema_digest, "rows": len(seen)}
    if config.slices_file is not None:
        path = work / "slices.json"
        suite["slices_sha256"] = _capture(config.slices_file, path)
        slices = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(slices, dict) or set(slices) != {"target", "unrelated"}:
            raise ValueError("slices_file must contain target and unrelated arrays of held-out row IDs.")
        assigned = set()
        for name, ids in slices.items():
            if (not isinstance(ids, list) or not ids or any(not isinstance(row_id, str) for row_id in ids)
                    or len(set(ids)) != len(ids) or assigned.intersection(ids)):
                raise ValueError(f"Slice {name} must be nonempty and use unique, disjoint row IDs.")
            assigned.update(ids)
        if assigned != seen:
            raise ValueError("Slices must cover every held-out row exactly once.")
    return suite, labels
