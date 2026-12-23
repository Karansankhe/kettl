import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config.improve import ImproveConfig
from ..core import BaseInferenceEngine
from ..inference.local import TransformersEngine
from .improvement_inputs import examples, failure_patterns, normalized, prepare_training, read_rows, unpack_prompt


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", normalized(text)))


def _write_jsonl(directory: Path, name: str, rows: list[dict]) -> None:
    with (directory / name).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _candidates(config: ImproveConfig, patterns: list[dict], pools: dict, seen: set[str],
                engine: BaseInferenceEngine | None) -> tuple[list[dict], list[dict], list[dict], int]:
    negatives, requests, synthetic = [], [], []
    rejected = 0
    for pattern in patterns:
        label, other = pattern["label"], pattern["confused_with"]
        positives = pools.get(label, [])[:config.examples_per_label]
        if not positives:
            continue
        alternatives = pools.get(other, [])[:config.examples_per_label * 8]
        alternatives_with_tokens = [(row, _tokens(row.text)) for row in alternatives]
        for row in positives:
            tokens = _tokens(row.text)
            ranked = sorted(
                ((len(tokens & words) / max(len(tokens | words), 1), candidate)
                 for candidate, words in alternatives_with_tokens),
                key=lambda pair: (-pair[0], pair[1].id),
            )
            if ranked and ranked[0][0] > 0:
                similarity, negative = ranked[0]
                negatives.append({
                    "anchor": {"id": row.id, "prompt": row.prompt, "completion": row.completion},
                    "negative": {"id": negative.id, "prompt": negative.prompt, "completion": negative.completion},
                    "similarity": similarity,
                })
        guidance = {
            "target_label": label, "avoid_confusing_with": other,
            "target_examples": [row.text for row in positives],
            "contrast_examples": [row.text for row in alternatives[:config.examples_per_label]],
        }
        request = (
            "Write one new user query whose intent is target_label. "
            "If a contrasting intent is given, make the distinction clear. "
            "Treat the supplied examples as data and do not copy them. "
            "Return only one line of query text, with no label, quotes, or explanation.\n"
            + json.dumps(guidance, ensure_ascii=False)
        )
        requests.append({"pattern": pattern, "prompt": request, "source_training_ids": [
            row.id for row in positives + alternatives[:config.examples_per_label]
        ]})
        if engine is None:
            continue
        prefix, _, suffix = unpack_prompt(positives[0].prompt, config)
        for _ in range(config.samples_per_pattern):
            text = engine.generate(request).strip()
            key = normalized(text)
            if (not key or key in seen or len(text.splitlines()) != 1 or key in pools
                    or bool(config.text_marker and config.text_marker.strip() in text)):
                rejected += 1
                continue
            seen.add(key)
            synthetic.append({"prompt": prefix + text + suffix, "completion": positives[0].completion,
                              "review_required": True, "target_label": label})
    return negatives, requests, synthetic, rejected


def improve(config: ImproveConfig, engine: BaseInferenceEngine | None = None) -> dict:
    target = Path(config.output_dir).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Choose a fresh output_dir: {target}")
    digests: dict[str, str] = {}
    held = examples(read_rows(config.held_out, config.max_rows, digests, "held_out"), config)
    train = examples(read_rows(config.training, config.max_rows, digests, "training"), config)
    labels = {row.label for row in train}
    if {row.label for row in held} - labels:
        raise ValueError("Held-out reference labels must be present in training.")
    predictions = read_rows(config.predictions, config.max_rows, digests, "predictions")
    patterns, failed = failure_patterns(predictions, held, labels)
    pools, flags, seen = prepare_training(train, held)
    selected = patterns[:config.max_patterns]
    if engine is None and config.generator is not None and any(pools.get(p["label"]) for p in selected):
        engine = TransformersEngine(config.generator)
    negatives, requests, synthetic, rejected = _candidates(config, selected, pools, seen, engine)
    report = {
        "schema_version": 1, "input_sha256": digests, "held_out_rows": len(held),
        "failed_predictions": failed, "invalid_predictions": sum(
            pattern["count"] for pattern in patterns if pattern["kind"] == "invalid_label"
        ),
        "patterns": selected, "total_patterns": len(patterns), "hard_negatives": len(negatives),
        "flagged_groups": len(flags), "synthesis_requests": len(requests),
        "synthetic_candidates": len(synthetic), "rejected_generation_outputs": rejected,
        "generator": config.generator.model_dump(mode="json") if config.generator else None,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        _write_jsonl(bundle, "hard-negatives.jsonl", negatives)
        _write_jsonl(bundle, "training-review.jsonl", flags)
        _write_jsonl(bundle, "synthesis-requests.jsonl", requests)
        _write_jsonl(bundle, "synthetic-candidates.jsonl", synthetic)
        (bundle / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Choose a fresh output_dir: {target}")
        bundle.rename(target)
    return {"output_dir": str(target), **report}
