import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from open_stack_llm.cli import app
from open_stack_llm.config.schemas import EvalConfig, GenerationConfig, JudgeConfig, SynthConfig
from open_stack_llm.evals.runner import EvaluationRunner
from open_stack_llm.synth import synthesize_report

runner = CliRunner()


def test_evaluation_generates_missing_predictions_and_skips_bad_rows(tmp_path, monkeypatch):
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"prompt":"two plus two","reference":"four"}\n'
        '{"prediction":"already","reference":"already"}\n'
        '{"reference":"missing prompt"}\n',
        encoding="utf-8",
    )
    engine = Mock()
    engine.generate.return_value = "four"
    monkeypatch.setattr("open_stack_llm.evals.runner.TransformersEngine", Mock(return_value=engine))
    config = EvalConfig(
        task="eval", dataset=str(path), prediction_model=GenerationConfig(model="tiny"),
        error_policy="skip",
    )
    assert EvaluationRunner(config).evaluate() == {
        "metric": "exact_match", "count": 2, "score": 1.0, "failed": 1,
    }
    engine.generate.assert_called_once_with("two plus two")


def test_local_judge_aggregates_criteria(tmp_path, monkeypatch):
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"prediction": "four"}) + "\n", encoding="utf-8")
    engine = Mock()
    engine.generate.side_effect = ["1", "0"]
    monkeypatch.setattr("open_stack_llm.evals.judge.TransformersEngine", Mock(return_value=engine))
    config = EvalConfig(
        task="eval", dataset=str(rows), metric="llm_judge",
        judge=JudgeConfig(model="tiny", criteria={"accuracy": "Correct", "detail": "Detailed"}),
    )
    assert EvaluationRunner(config).evaluate() == {
        "metric": "llm_judge", "count": 1, "score": 0.5,
        "criteria": {"accuracy": 1.0, "detail": 0.0},
    }


def test_synthesis_publishes_only_successes(tmp_path):
    path = tmp_path / "out.jsonl"
    config = SynthConfig(
        task="synth", model="tiny", prompt="Hello", count=2,
        output_file=str(path), error_policy="skip",
    )
    engine = Mock()
    engine.generate.side_effect = [RuntimeError("failed"), "generated"]
    assert synthesize_report(config, engine) == (path, 1, 1)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "prompt": "Hello", "completion": "generated",
    }
    engine.generate.side_effect = RuntimeError("failed again")
    with pytest.raises(ValueError, match="All synthesis attempts failed"):
        synthesize_report(config, engine)
    assert json.loads(path.read_text(encoding="utf-8"))["completion"] == "generated"


def test_interactive_inference_recovers_from_failed_prompt(tmp_path, monkeypatch):
    recipe = tmp_path / "infer.yaml"
    recipe.write_text(
        "task: infer\nmodel: tiny\nprompt: default\nerror_policy: skip\n", encoding="utf-8",
    )
    engine = Mock()
    engine.generate.side_effect = [RuntimeError("bad input"), "four"]
    factory = Mock(return_value=engine)
    monkeypatch.setattr("open_stack_llm.inference.local.TransformersEngine", factory)
    result = runner.invoke(app, ["infer", "--interactive", "-c", str(recipe)],
                           input="bad\nTwo plus two?\n/exit\n")
    assert result.exit_code == 0, result.output
    assert "Prompt failed" in result.output
    assert "four" in result.output
    factory.assert_called_once()


def test_synthesis_generates_each_prompt(tmp_path):
    path = tmp_path / "out.jsonl"
    config = SynthConfig(
        task="synth", model="tiny", prompts=["First", "Second"], count=2,
        output_file=str(path),
    )
    engine = Mock()
    engine.generate.return_value = "completion"
    assert synthesize_report(config, engine) == (path, 4, 0)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row["prompt"] for row in rows] == ["First", "First", "Second", "Second"]
