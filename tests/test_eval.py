import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from open_stack_llm.cli import app
from open_stack_llm.config.schemas import EvalConfig
from open_stack_llm.evals.runner import EvaluationRunner

ROOT = Path(__file__).resolve().parents[1]


def test_exact_match_cli(monkeypatch):
    monkeypatch.chdir(ROOT)
    result = CliRunner().invoke(app, ["eval", "-c", "configs/eval.yaml"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"metric": "exact_match", "count": 2, "score": 0.5}


def test_json_schema(tmp_path):
    dataset = tmp_path / "rows.jsonl"
    dataset.write_text('{"prediction":3}\n{"prediction":"3"}\n', encoding="utf-8")
    schema = tmp_path / "schema.json"
    schema.write_text('{"type":"integer"}', encoding="utf-8")
    config = EvalConfig(
        task="eval", dataset=str(dataset), metric="json_schema", schema_file=str(schema),
    )
    assert EvaluationRunner(config).evaluate()["score"] == 0.5


def test_custom_metric():
    config = EvalConfig(
        task="eval", dataset=str(ROOT / "configs/tiny-eval.jsonl"), metric="half",
    )
    assert EvaluationRunner(config, metrics={"half": lambda row: 0.25}).evaluate() == {
        "metric": "half", "count": 2, "score": 0.25,
    }


@pytest.mark.parametrize("rows, error", [("", "no evaluation rows"), ("{}\n", r":1:")])
def test_bad_rows(tmp_path, rows, error):
    dataset = tmp_path / "rows.jsonl"
    dataset.write_text(rows, encoding="utf-8")
    config = EvalConfig(task="eval", dataset=str(dataset))
    with pytest.raises(ValueError, match=error):
        EvaluationRunner(config).evaluate()

