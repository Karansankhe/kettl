import json

import pytest
import yaml
from typer.testing import CliRunner

from kettl.cli import app
from kettl.config.improve import ImproveConfig
from kettl.evals.improve import improve


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train = [
        ("a1", "card arrival status", "arrival"),
        ("b1", "card cancellation status", "cancel"),
        ("a2", "conflicting card", "arrival"),
        ("b2", "Conflicting  card", "cancel"),
        ("a3", "held-out private card", "arrival"),
    ]
    held = [("x1", "HELD-OUT private card", "arrival"), ("x2", "private stop", "cancel")]
    for name, data in (("training", train), ("held_out", held)):
        write(tmp_path / f"{name}.jsonl", [
            {"id": row_id, "prompt": f"Pick an intent.\nQuery: {text}\nIntent:", "completion": f" {label}"}
            for row_id, text, label in data
        ])
    write(tmp_path / "predictions.jsonl", [
        {"id": "x2", "prediction": "made_up"},
        {"id": "x1", "prediction": "cancel", "reference": "arrival"},
    ])
    payload = dict(task="improve", training="training.jsonl", held_out="held_out.jsonl",
                   predictions="predictions.jsonl", output_dir="out", text_marker="\nQuery: ",
                   text_suffix="\nIntent:", samples_per_pattern=2)
    (tmp_path / "improve.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    return tmp_path, payload


def test_improvement_bundle(inputs):
    path, _ = inputs
    result = CliRunner().invoke(app, ["improve", "-c", "improve.yaml"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["hard_negatives"] == 1
    assert report["invalid_predictions"] == 1
    assert report["flagged_groups"] == 2
    assert len(report["input_sha256"]["held_out"]) == 64
    requests = (path / "out/synthesis-requests.jsonl").read_text()
    assert "card arrival status" in requests
    assert "private" not in requests and "made_up" not in requests
    reasons = {row["reason"] for row in map(json.loads, (path / "out/training-review.jsonl").read_text().splitlines())}
    assert reasons == {"conflicting_labels", "held_out_overlap"}
    again = CliRunner().invoke(app, ["improve", "-c", "improve.yaml"])
    assert again.exit_code == 1 and "fresh output_dir" in again.output


def test_synthesis_filters_wrapped_split_overlap_and_duplicates(inputs):
    path, payload = inputs
    replies = iter(["held-out private card", "new arrival query", "New arrival query", ""])

    class Engine:
        def generate(self, prompt):
            assert "private" not in prompt
            return next(replies)

    report = improve(ImproveConfig(**payload), Engine())
    draft = json.loads((path / "out/synthetic-candidates.jsonl").read_text())
    assert draft["prompt"] == "Pick an intent.\nQuery: new arrival query\nIntent:"
    assert draft["review_required"] is True
    assert report["synthetic_candidates"] == 1
    assert report["rejected_generation_outputs"] == 3


@pytest.mark.parametrize("id, reference", [("x1", "arrival"), ("x1", "cancel"), ("unknown", "arrival")])
def test_incomplete_or_untrusted_predictions_do_not_publish(inputs, id, reference):
    path, payload = inputs
    write(path / "predictions.jsonl", [{"id": id, "prediction": "cancel", "reference": reference}])
    with pytest.raises(ValueError):
        improve(ImproveConfig(**payload))
    assert not (path / "out").exists()


def test_eval_exports_scored_predictions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write(tmp_path / "eval.jsonl", [{"id": "row-1", "prediction": "cancel", "reference": "arrival"}])
    (tmp_path / "eval.yaml").write_text(
        "task: eval\ndataset: eval.jsonl\npredictions_file: scored.jsonl\n", encoding="utf-8",
    )
    result = CliRunner().invoke(app, ["eval", "-c", "eval.yaml"])
    assert result.exit_code == 0, result.output
    assert json.loads((tmp_path / "scored.jsonl").read_text()) == {
        "id": "row-1", "prediction": "cancel", "reference": "arrival",
    }
