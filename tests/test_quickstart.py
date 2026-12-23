import json

from typer.testing import CliRunner

from open_stack_llm import load_config
from open_stack_llm.cli import app

runner = CliRunner()


def test_bundled_quickstart_works_outside_repository(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "kit"])
    assert result.exit_code == 0, result.output
    monkeypatch.chdir(tmp_path / "kit")
    for task in ("train", "eval", "infer", "synth"):
        assert load_config(f"{task}.yaml").task == task
    result = runner.invoke(app, ["eval", "-c", "eval.yaml"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["score"] == 0.5


def test_init_preserves_a_conflicting_file(tmp_path):
    target = tmp_path / "eval.yaml"
    target.write_text("user config", encoding="utf-8")
    result = runner.invoke(app, ["init", str(tmp_path)])
    assert result.exit_code == 1
    assert target.read_text(encoding="utf-8") == "user config"
    assert list(tmp_path.iterdir()) == [target]
