import json

import pytest
import yaml
from typer.testing import CliRunner

from kettl.cli import app


@pytest.fixture
def gate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report = {"dataset": {"sha": "pinned", "split_digest": "same"}, "gpu": "T4",
              "quality": {"accuracy": 0.875, "invalid": 0.02, "p95": 100, "vram": 1000},
              "ci": [0.01, 0.05]}
    for name in ("current", "previous"):
        (tmp_path / f"{name}.json").write_text(json.dumps(report), encoding="utf-8")
    config = {
        "task": "check", "report": "current.json", "baseline": "previous.json",
        "expected": {"dataset.sha": "pinned"}, "match": ["dataset.split_digest", "gpu"],
        "rules": [
            {"metric": "quality.accuracy", "op": "min", "limit": 0.85},
            {"metric": "quality.invalid", "op": "max", "limit": 0.02},
            {"metric": "quality.accuracy", "op": "max_drop", "limit": 0.125},
            {"metric": "quality.p95", "op": "max_increase", "limit": 25},
            {"metric": "quality.vram", "op": "max_increase", "limit": 128},
            {"metric": "ci.0", "op": "min", "limit": 0},
        ],
    }
    (tmp_path / "check.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return tmp_path / "current.json", report


def run(*args):
    return CliRunner().invoke(app, ["check", "-c", "check.yaml", *args])


def test_gate_passes_at_inclusive_limit(gate):
    path, report = gate
    report["quality"]["p95"] = 125
    path.write_text(json.dumps(report), encoding="utf-8")
    result = run()
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["passed"] is True


def test_gate_reports_every_threshold_breach(gate):
    path, report = gate
    report["quality"].update(accuracy=0.625, invalid=0.03, p95=126, vram=1129)
    path.write_text(json.dumps(report), encoding="utf-8")
    result = run()
    assert result.exit_code == 1
    assert [check["passed"] for check in json.loads(result.stdout)["checks"]] == [False] * 5 + [True]


@pytest.mark.parametrize("scenario", ["missing", "mismatch", "revision", "boolean", "nan", "duplicate"])
def test_gate_rejects_invalid_artifacts(gate, scenario):
    path, report = gate
    if scenario == "missing":
        del report["quality"]["p95"]
    elif scenario == "mismatch":
        report["gpu"] = "L4"
    elif scenario == "revision":
        report["dataset"]["sha"] = "other"
    elif scenario == "boolean":
        report["quality"]["accuracy"] = True
    elif scenario == "nan":
        report["quality"]["p95"] = float("nan")
    payload = json.dumps(report)
    if scenario == "duplicate":
        payload = payload.replace('"gpu": "T4"', '"gpu": "L4", "gpu": "T4"')
    path.write_text(payload, encoding="utf-8")
    result = run()
    assert result.exit_code == 2, result.output
    assert "Invalid value" in result.output


def test_gate_dry_run_does_not_read_report(gate):
    path, _ = gate
    path.unlink()
    assert run("--dry-run").exit_code == 0
