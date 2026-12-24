import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

import kettl
from kettl.cli import app
from kettl.config.schemas import InferConfig, TrainConfig

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("recipe", ["configs/eval.yaml", "configs/check-example.yaml"])
def test_public_api_and_cli_share_results(monkeypatch, recipe):
    monkeypatch.chdir(ROOT)
    public = kettl.evaluate if "eval" in recipe else kettl.check
    task = kettl.load_config(recipe).task
    result = CliRunner().invoke(app, [task, "-c", recipe])
    assert result.exit_code == 0, result.output
    assert public(recipe) == public(kettl.load_config(recipe)) == json.loads(result.stdout)


def test_train_returns_published_paths(monkeypatch, tmp_path):
    publish = Mock(return_value=tmp_path / "trained")
    monkeypatch.setattr("kettl.trainers.publication.publish_training", publish)
    config = TrainConfig(task="train", model="org/model", dataset="data.jsonl")
    result = kettl.train(config)
    assert result.path == tmp_path / "trained"
    assert result.manifest_path == result.path / "run-manifest.json"
    publish.assert_called_once_with(config)
    with pytest.raises(ValueError):
        kettl.train(config.model_copy(update={"batch_size": 0}))
    with pytest.raises(ValueError, match="TrainConfig"):
        kettl.train(ROOT / "configs/eval.yaml")


def test_infer_returns_text_without_cli_output(monkeypatch, capsys):
    engine = Mock()
    engine.return_value.generate.return_value = "decoded"
    monkeypatch.setattr("kettl.inference.local.TransformersEngine", engine)
    config = InferConfig(task="infer", model="org/model", prompt="Hello")
    assert kettl.infer(config) == "decoded"
    engine.return_value.generate.assert_called_once_with("Hello")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(("name", "recipe", "backend"), [
    ("benchmark", "configs/benchmark.yaml", "kettl.evals.benchmark.benchmark"),
    ("curate", "configs/curate.yaml", "kettl.data_workflows.curate"),
    ("deploy", "configs/deploy-hf.yaml", "kettl.inference.serving.deploy"),
    ("export", "configs/export.yaml", "kettl.artifacts.export.export_artifact"),
    ("improve", "configs/improve.yaml", "kettl.evals.improve.improve"),
    ("serve", "configs/serve-gguf.yaml", "kettl.inference.serving.serve"),
    ("validate_artifacts", "configs/validate-artifacts.yaml", "kettl.artifacts.validate.validate_artifacts"),
    ("patch.apply", "configs/patch.yaml", "kettl.patches.workflow.apply_patch"),
    ("patch.inspect", "configs/patch.yaml", "kettl.patches.workflow.inspect_patch"),
    ("patch.compare", "configs/weight-patch/compare.yaml", "kettl.patches.compare.compare_patches"),
])
def test_sdk_routes_paths_and_typed_configs(monkeypatch, name, recipe, backend):
    workflow = kettl
    for component in name.split("."):
        workflow = getattr(workflow, component)
    recipe = ROOT / recipe
    config = kettl.load_config(recipe)
    run = Mock()
    monkeypatch.setattr(backend, run)
    assert workflow(recipe) is run.return_value
    assert workflow(config) is run.return_value
    assert [call.args for call in run.call_args_list] == [(config,), (config,)]


def test_sdk_launch_and_recovery_use_existing_backends(monkeypatch, tmp_path):
    launch = Mock(return_value=0)
    recover = Mock(return_value=None)
    monkeypatch.setattr("kettl.trainers.launch.launch_training", launch)
    monkeypatch.setattr("kettl.trainers.recovery.recover", recover)
    recipe = ROOT / "configs/launch-ddp-cpu.yaml"
    assert kettl.launch(recipe, events=True) == 0
    launch.assert_called_once_with(kettl.load_config(recipe), recipe, events=True)
    assert kettl.recover(tmp_path) is None
    recover.assert_called_once_with(tmp_path)


@pytest.mark.parametrize(("name", "recipe", "backend"), [
    ("synthesize", "configs/synth.yaml", "kettl.synth.synthesize_report"),
    ("synthesize_tools", "configs/synth-tools.yaml", "kettl.data_workflows.synthesize_tools"),
])
def test_sdk_synthesis_builds_the_configured_engine(monkeypatch, name, recipe, backend):
    engine = Mock()
    run = Mock()
    monkeypatch.setattr("kettl.inference.local.TransformersEngine", engine)
    monkeypatch.setattr(backend, run)
    config = kettl.load_config(ROOT / recipe)
    assert getattr(kettl, name)(config) is run.return_value
    engine.assert_called_once_with(config)
    run.assert_called_once_with(config, engine.return_value)
