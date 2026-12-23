import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..config.improve import ImproveConfig
from ..limits import enforce_limit


@dataclass(frozen=True)
class Example:
    id: str
    prompt: str
    completion: str
    text: str
    label: str


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def read_rows(path: str, limit: int, digests: dict[str, str], name: str) -> Iterator[tuple[str, dict]]:
    digest = hashlib.sha256()
    ids = set()
    with Path(path).open("rb") as stream:
        for line_no, line in enumerate(stream, 1):
            digest.update(line)
            if not line.strip():
                continue
            enforce_limit(f"{name} row count", len(ids) + 1, limit)
            try:
                row = json.loads(line.decode("utf-8"))
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                row_id = row.get("id", str(line_no))
                if type(row_id) is not str or not row_id.strip() or row_id in ids:
                    raise ValueError("each row must have a unique nonempty string id")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            ids.add(row_id)
            yield row_id, row
    if not ids:
        raise ValueError(f"{path}: no rows")
    digests[name] = digest.hexdigest()


def unpack_prompt(prompt: str, config: ImproveConfig) -> tuple[str, str, str]:
    if config.text_marker is None:
        return "", prompt, ""
    head, marker, tail = prompt.partition(config.text_marker)
    suffix = config.text_suffix
    assert suffix is not None
    if not marker or not tail.endswith(suffix):
        raise ValueError("A prompt does not match text_marker and text_suffix.")
    return head + marker, tail.removesuffix(suffix), suffix


def examples(rows: Iterator[tuple[str, dict]], config: ImproveConfig) -> list[Example]:
    result = []
    for row_id, row in rows:
        prompt = row.get("prompt")
        completion = row.get("completion", row.get("reference"))
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise ValueError(f"Row {row_id}: expected a string prompt and completion or reference.")
        _, text, _ = unpack_prompt(prompt, config)
        label = completion.strip().casefold()
        if not normalized(text) or not label or len(label.splitlines()) != 1:
            raise ValueError(f"Row {row_id}: expected nonempty text and a single-line label.")
        result.append(Example(row_id, prompt, completion, text, label))
    return result


def failure_patterns(predictions: Iterator[tuple[str, dict]], held_out: list[Example],
                     labels: set[str]) -> tuple[list[dict], int]:
    references = {row.id: row.label for row in held_out}
    seen = set()
    counts: Counter[tuple[str, str | None]] = Counter()
    for row_id, row in predictions:
        if row_id not in references:
            raise ValueError(f"Unknown held-out prediction id: {row_id}.")
        label = references[row_id]
        claimed = row.get("reference", label)
        prediction = row.get("prediction")
        if not isinstance(claimed, str) or claimed.strip().casefold() != label:
            raise ValueError(f"Prediction reference disagrees with held-out row {row_id}.")
        if not isinstance(prediction, str):
            raise ValueError(f"Prediction {row_id} must be a string.")
        seen.add(row_id)
        predicted = prediction.strip().casefold()
        if predicted != label:
            counts[label, predicted if predicted in labels else None] += 1
    if seen != references.keys():
        raise ValueError("Predictions must cover every held-out row exactly once.")
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1] or ""))
    return [
        {"label": label, "confused_with": other, "count": count,
         "kind": "invalid_label" if other is None else "confusion"}
        for (label, other), count in ranked
    ], sum(counts.values())


def prepare_training(training: list[Example], held_out: list[Example]) -> tuple[dict, list[dict], set[str]]:
    excluded = {normalized(row.text) for row in held_out}
    groups = defaultdict(list)
    for row in training:
        groups[normalized(row.text)].append(row)
    pools = defaultdict(list)
    flags = []
    for key, group in groups.items():
        labels = sorted({row.label for row in group})
        if key in excluded or len(labels) > 1:
            flags.append({"reason": "held_out_overlap" if key in excluded else "conflicting_labels",
                          "training_ids": [row.id for row in group], "labels": labels})
        else:
            row = group[0]
            pools[row.label].append(row)
    return pools, flags, excluded | groups.keys()
