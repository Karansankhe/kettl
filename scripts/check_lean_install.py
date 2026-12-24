"""Verify evaluation and release gates without importing the model stack."""
import argparse
import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

OPTIONAL = {"torch", "transformers", "datasets", "peft", "trl", "safetensors"}
ROOT = Path(__file__).resolve().parents[1]


class BlockModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in OPTIONAL:
            raise AssertionError(f"The lightweight workflow imported {fullname}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-installed", action="store_true")
    args = parser.parse_args()
    if not args.allow_installed:
        installed = sorted(name for name in OPTIONAL if importlib.util.find_spec(name) is not None)
        assert not installed, f"Unexpected model dependencies in base install: {installed}"
    sys.meta_path.insert(0, BlockModels())
    from typer.testing import CliRunner

    from kettl.cli import app

    runner = CliRunner()
    with TemporaryDirectory() as directory:
        quickstart = Path(directory) / "quickstart"
        result = runner.invoke(app, ["init", str(quickstart)], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        result = runner.invoke(app, ["eval", "-c", str(ROOT / "configs/eval.yaml")], catch_exceptions=False)
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["score"] == 0.5
    result = runner.invoke(app, ["check", "-c", str(ROOT / "configs/check-example.yaml")], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["passed"] is True
    print("Lightweight evaluation and saved-baseline release gate passed.")


if __name__ == "__main__":
    main()
