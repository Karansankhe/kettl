import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from kettl.cli import app
from kettl.config.schemas import EvalConfig, GenerationConfig, JudgeConfig, TrainConfig
from kettl.evals import benchmark
from kettl.evals.runner import EvaluationRunner
from kettl.trainers import extended
from kettl.trainers.sft import TRLTrainer

runner = CliRunner()


@pytest.mark.parametrize("method,modality,trainer_name", [
    ("grpo", "text", "GRPO"), ("distill", "text", "SFT"), ("sft", "vision", "SFT"),
])
def test_advanced_training_adapters(monkeypatch, method, modality, trainer_name):
    raw = Mock()
    processed = object()
    trainer = Mock()
    config_factory = Mock()
    trainer_factory = Mock(return_value=trainer)
    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(**{
        f"{trainer_name}Config": config_factory, f"{trainer_name}Trainer": trainer_factory,
    }))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=Mock(return_value=raw)))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=Mock()))
    monkeypatch.setattr(extended, "validate_reference_rows", Mock())
    monkeypatch.setattr(extended, "prepare_vision_dataset", Mock(return_value=processed))
    monkeypatch.setattr(extended, "distill_responses", Mock(return_value=processed))
    config = TrainConfig(
        task="train", model="tiny", dataset="demo", method=method, modality=modality,
        teacher=GenerationConfig(model="teacher") if method == "distill" else None,
    )

    TRLTrainer(config).train()

    assert trainer_factory.call_args.kwargs["train_dataset"] is (raw if method == "grpo" else processed)
    if method == "grpo":
        assert trainer_factory.call_args.kwargs["reward_funcs"](["yes", "no"], ["yes", "yes"]) == [1, 0]
        assert config_factory.call_args.kwargs["num_generations"] == 2
    if modality == "vision":
        assert config_factory.call_args.kwargs["max_length"] is None
    trainer.train.assert_called_once_with()


def test_distillation_uses_teacher_responses(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(set_seed=Mock()))
    engine = Mock()
    engine.generate.return_value = "teacher answer"
    monkeypatch.setattr(extended, "TransformersEngine", Mock(return_value=engine))
    dataset = Mock(column_names=["prompt", "old_answer"])
    dataset.map.side_effect = lambda callback, **kwargs: callback({"prompt": "question"})
    config = TrainConfig(
        task="train", model="student", dataset="demo", method="distill",
        teacher=GenerationConfig(model="teacher"),
    )
    assert extended.distill_responses(config, dataset) == {
        "prompt": "question", "completion": "teacher answer",
    }


def test_benchmark_cli(tmp_path, monkeypatch):
    path = tmp_path / "benchmark.yaml"
    path.write_text("task: benchmark\nmodel: tiny\ntasks: [arc_easy]\nlimit: 2\n", encoding="utf-8")
    monkeypatch.setattr(benchmark.shutil, "which", Mock(return_value="lm-eval"))
    process = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(benchmark.subprocess, "run", process)
    args = ["benchmark", "-c", str(path)]
    assert runner.invoke(app, args + ["--dry-run"]).exit_code == 0
    process.assert_not_called()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    process.assert_called_once_with(
        ["lm-eval", "run", "--model", "hf", "--model_args", "pretrained=tiny",
         "--tasks", "arc_easy", "--device", "cpu", "--batch_size", "1",
         "--output_path=outputs/benchmark", "--limit", "2"], check=False,
    )


def test_judge_calibration_against_binary_labels(tmp_path, monkeypatch):
    path = tmp_path / "labeled.jsonl"
    path.write_text(
        '{"prediction":"a","human_labels":{"accuracy":1,"detail":1}}\n'
        '{"prediction":"b","human_labels":{"accuracy":0,"detail":0}}\n',
        encoding="utf-8",
    )
    engine = Mock()
    engine.generate.side_effect = ["1", "1", "0", "1"]
    monkeypatch.setattr("kettl.evals.judge.TransformersEngine", Mock(return_value=engine))
    config = EvalConfig(
        task="eval", dataset=str(path), metric="llm_judge", calibrate=True,
        judge=JudgeConfig(model="tiny", criteria={"accuracy": "Correct", "detail": "Complete"}),
    )
    assert EvaluationRunner(config).evaluate()["human_agreement"] == {
        "accuracy": 1.0, "detail": 0.5,
    }


def test_tool_synthesis_and_curation_cli(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = tmp_path / "synth.yaml"
    recipe.write_text(
        "task: synth-tools\nmodel: tiny\noutput_file: raw.jsonl\n"
        'turns:\n- user: "Add 1 and 2"\n  tool: {name: add, left: 1, right: 2}\n'
        '- user: "Uppercase hi"\n  tool: {name: uppercase, text: hi}\n',
        encoding="utf-8",
    )
    engine = Mock()
    engine.generate.side_effect = ["Three.", "HI."]
    monkeypatch.setattr("kettl.inference.local.TransformersEngine", Mock(return_value=engine))
    result = runner.invoke(app, ["synth-tools", "-c", str(recipe)])
    assert result.exit_code == 0, result.output
    raw = tmp_path / "raw.jsonl"
    first = raw.read_text(encoding="utf-8")
    row = json.loads(first)
    assert [m["content"] for m in row["messages"] if m["role"] == "tool"] == ["3.0", '"HI"']
    assert "Three." in engine.generate.call_args_list[1].args[0]
    raw.write_text(first * 2 + "{}\ninvalid\n", encoding="utf-8")
    recipe.write_text(
        "task: curate\ndataset: raw.jsonl\noutput_file: curated.jsonl\nrequired_fields: [messages]\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["curate", "-c", str(recipe)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {
        "output_file": "curated.jsonl", "count": 1, "rejected": 2, "duplicates": 1,
    }
