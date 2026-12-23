import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import torch
import yaml
from safetensors.torch import save_file
from typer.testing import CliRunner

from kettl.artifacts import export
from kettl.artifacts.inspection import inspect_artifacts
from kettl.artifacts.validate import validate_artifacts
from kettl.cli import app
from kettl.config.artifacts import ExportConfig, ValidateArtifactsConfig
from kettl.config.endpoints import ValidationEndpointConfig
from kettl.config.patches import PatchCandidate, PatchCompareConfig, PatchConfig
from kettl.patches.checkpoint import checkpoint_fingerprint
from kettl.patches.compare import compare_patches
from kettl.patches.workflow import apply_patch
from kettl.trainers.provenance import fingerprint

ROOT = Path(__file__).resolve().parents[1]
GGUF = b"GGUF" + bytes(32)


@pytest.fixture
def patched_export(tmp_path, monkeypatch):
    base, patch, checkpoint = (tmp_path / name for name in ("base", "patch", "patched"))
    base.mkdir()
    patch.mkdir()
    (base / "config.json").write_text("{}")
    save_file({"layer.weight": torch.tensor([1.])}, str(base / "model.safetensors"))
    payload = patch / "tensors.safetensors"
    save_file({"layer.weight": torch.tensor([0.25])}, str(payload))
    (patch / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "operation": "add", "base_sha256": checkpoint_fingerprint(base),
        "tensors_sha256": fingerprint(payload), "provenance": {"editor": "external", "objective": "test"},
    }))
    apply_patch(PatchConfig(task="patch", base=str(base), patch=str(patch), output_dir=str(checkpoint)))
    converter = tmp_path / "converter.py"
    converter.touch()
    monkeypatch.setattr(export, "_executable", lambda command: Path(command))
    monkeypatch.setattr(export, "_merge", Mock(side_effect=AssertionError("PEFT merge was invoked")))

    def tool(command, *_):
        path = command[command.index("--outfile") + 1] if "--outfile" in command else command[2]
        Path(path).write_bytes(GGUF)

    monkeypatch.setattr(export, "_tool", tool)
    config = ExportConfig(
        task="export", checkpoint=str(checkpoint), base_model=str(base),
        converter=str(converter), output_dir=str(tmp_path / "export"),
    )
    return config


def test_patched_checkpoint_exports_and_scores_served_slices(patched_export, tmp_path, monkeypatch):
    report = export.export_artifact(patched_export)
    bundle = Path(patched_export.output_dir)
    assert report["source"]["kind"] == "weight_patch"
    assert inspect_artifacts(bundle)[0]["source"]["patch_receipt_sha256"] == fingerprint(
        bundle / "merged/weight-patch.json"
    )
    suite, labels, slices = (tmp_path / name for name in ("test.jsonl", "labels.json", "slices.json"))
    suite.write_text('{"id":"a","prompt":"example A","reference":"target"}\n'
                     '{"id":"b","prompt":"example B","reference":"other"}\n')
    labels.write_text('["target","other"]')
    slices.write_text('{"target":["a"],"unrelated":["b"]}')
    request = httpx.Request("POST", "http://127.0.0.1:8080/v1/completions")
    responses = [
        httpx.Response(200, request=request, json={"model": "candidate", "choices": [{"text": text}]})
        for text in (" target", "invalid")
    ]
    post = Mock(side_effect=responses)
    monkeypatch.setattr("kettl.inference.remote.httpx.post", post)
    settings = ValidateArtifactsConfig(
        task="validate-artifacts", bundle=str(bundle), dataset=str(suite), labels_file=str(labels),
        slices_file=str(slices), metric="label_exact_match", output_dir=str(tmp_path / "served"),
        endpoint_only=True, prompt_prefix="Respond with a label.",
        endpoint=ValidationEndpointConfig(base_url="http://127.0.0.1:8080/v1", model="candidate"),
    )
    observed = validate_artifacts(settings)
    assert observed["results"]["served"]["slices"] == {
        "target": {"rows": 1, "score": 1.0, "invalid_rate": 0.0},
        "unrelated": {"rows": 1, "score": 0.0, "invalid_rate": 1.0},
    }
    assert observed["export_source"]["kind"] == "weight_patch"
    assert post.call_args_list[0].kwargs["json"]["prompt"] == "Respond with a label.\n\nexample A"
    assert observed["prompt_prefix_sha256"]
    slices.write_text('{"target":["a"],"unrelated":["a"]}')
    with pytest.raises(ValueError, match="unique, disjoint"):
        validate_artifacts(settings.model_copy(update={"output_dir": str(tmp_path / "rejected")}))
    assert post.call_count == 2


def test_export_rejects_tampered_patch_receipt(patched_export):
    receipt = Path(patched_export.checkpoint) / "weight-patch.json"
    data = json.loads(receipt.read_text())
    data["output_sha256"] = "0" * 64
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="receipt does not match"):
        export.export_artifact(patched_export)
    assert not Path(patched_export.output_dir).exists()


def test_original_checkpoint_is_marked_as_the_base(patched_export, tmp_path):
    config = patched_export.model_copy(update={"checkpoint": patched_export.base_model,
                                              "output_dir": str(tmp_path / "baseline-export")})
    report = export.export_artifact(config)
    assert report["source"]["kind"] == "full_checkpoint"
    assert report["source"]["is_base"] is True


def _served_report(path, kind, target, unrelated, holdout="same"):
    path.write_text(json.dumps({
        "protocol": "artifact-validation-v1", "metric": "label_exact_match",
        "quantization": "Q4_K_M", "base_identity": {"local_sha256": "same-base"},
        "suite": {"dataset_sha256": holdout, "labels_sha256": "labels", "slices_sha256": "slices"},
        "runtime": {"max_new_tokens": 16, "max_input_chars": 8192},
        "endpoint": {"runtime_profile": "same-runtime", "expected_artifact": "gguf_quantized",
                     "expected_artifact_sha256": kind},
        "export_source": {"kind": kind, "is_base": kind == "full_checkpoint"},
        "results": {"served": {"score": (target + unrelated) / 2, "invalid_rate": 0.01,
                              "p95_prediction_ms": 60, "slices": {
                                  "target": {"score": target}, "unrelated": {"score": unrelated},
                              }}},
    }))


def test_comparison_counts_failed_attempts_and_requires_identical_holdout(tmp_path):
    baseline, lora, patched, gate, out = (tmp_path / name for name in ("base", "lora", "patch", "gate", "out"))
    _served_report(baseline, "full_checkpoint", 0.5, 0.9)
    _served_report(lora, "peft_adapter", 0.6, 0.85)
    _served_report(patched, "weight_patch", 0.55, 0.9)
    gate.write_text(yaml.safe_dump({
        "task": "check", "report": str(patched), "baseline": str(baseline),
        "expected": {"metric": "label_exact_match"}, "match": ["suite.dataset_sha256"],
        "rules": [
            {"metric": "results.served.slices.target.score", "op": "min_gain", "limit": 0.05},
            {"metric": "results.served.slices.unrelated.score", "op": "max_drop", "limit": 0.02},
        ],
    }))
    config = PatchCompareConfig.model_validate({
        "task": "compare-patches", "currency": "USD", "gate": str(gate), "output_dir": str(out),
        "candidates": [
            {"method": "lora", "attempts": [{"report": str(lora), "elapsed_seconds": 50, "cost": 0.2}]},
            {"method": "weight_patch", "attempts": [
                {"failure": "editor produced no candidate", "elapsed_seconds": 10, "cost": 0.2},
                {"report": str(patched), "elapsed_seconds": 5, "cost": 0.1},
            ]},
        ],
    })
    report = compare_patches(config)
    assert report["candidates"]["lora"]["first_passing_attempt"] is None
    assert report["candidates"]["weight_patch"]["first_passing_attempt"] == 2
    assert report["candidates"]["weight_patch"]["totals_to_first_pass"] == {
        "elapsed_seconds": 15, "cost": pytest.approx(0.3),
    }
    assert (out / "comparison.json").is_file()
    _served_report(patched, "weight_patch", 0.6, 0.95, holdout="different")
    with pytest.raises(ValueError, match="Reports are incompatible"):
        compare_patches(config.model_copy(update={"output_dir": str(tmp_path / "rejected")}))

    _served_report(patched, "weight_patch", 0.6, 0.95)
    prompt_report = tmp_path / "prompt"
    prompt_report.write_text(json.dumps({**json.loads(patched.read_text()), "prompt_prefix_sha256": "prefix"}))
    extra = PatchCandidate.model_validate({
        "method": "prompt", "attempts": [{"report": str(prompt_report), "elapsed_seconds": 5, "cost": 0}],
    })
    with pytest.raises(ValueError, match="same artifact"):
        compare_patches(config.model_copy(update={"output_dir": str(tmp_path / "wrong-prompt"),
                                                  "candidates": [extra, *config.candidates]}))


def test_patch_comparison_cli_dry_run(monkeypatch):
    monkeypatch.chdir(ROOT)
    result = CliRunner().invoke(app, ["patch", "compare", "-c", "configs/weight-patch/compare.yaml", "--dry-run"])
    assert result.exit_code == 0, result.output
