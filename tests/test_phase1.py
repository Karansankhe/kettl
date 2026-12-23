from pathlib import Path

import pytest
from typer.testing import CliRunner

from open_stack_llm.cli import app
from open_stack_llm.config import load_config
from open_stack_llm.config.schemas import TrainConfig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
runner = CliRunner()


@pytest.mark.parametrize("task", ["train", "eval", "infer", "synth"])
def test_examples(task):
    path = CONFIGS / f"{task}.yaml"
    assert load_config(path).task == task
    result = runner.invoke(app, [task, "-c", str(path), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert f"Valid {task} configuration" in result.output


def test_defaults():
    config = load_config(CONFIGS / "train.yaml")
    assert isinstance(config, TrainConfig)
    assert config.epochs == 1


@pytest.mark.parametrize("extra", [
    "epochs: 0", "batch_size: true", "typo: 1", "learning_rate: .nan",
    "adapter: invalid", "epochs: [", "!!python/object:foo {}",
])
def test_invalid_yaml(tmp_path, extra):
    path = tmp_path / "invalid.yaml"
    path.write_text(f"task: train\nmodel: tiny\ndataset: sample\n{extra}\n")
    result = runner.invoke(app, ["train", "--config", str(path), "--dry-run"])
    assert result.exit_code == 2
    assert "Traceback" not in result.output


def test_wrong_command():
    result = runner.invoke(app, ["eval", "-c", str(CONFIGS / "train.yaml"), "--dry-run"])
    assert result.exit_code == 2
    assert "Expected task eval" in result.output


