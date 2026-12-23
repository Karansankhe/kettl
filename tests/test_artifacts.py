import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import httpx
from typer.testing import CliRunner

from kettl.artifacts import export, validate
from kettl.cli import app
from kettl.config.artifacts import ExportConfig, ValidateArtifactsConfig
from kettl.config.endpoints import ValidationEndpointConfig
from kettl.inference.gguf import GGUFEngine

GGUF = b"GGUF" + bytes(32)


@pytest.fixture
def export_setup(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    base = tmp_path / "base"
    adapter.mkdir()
    base.mkdir()
    (base / "config.json").write_text("{}")
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "base_model_name_or_path": str(base),
    }))
    converter = tmp_path / "converter.py"
    converter.touch()
    quantizer = tmp_path / "llama-quantize.exe"
    quantizer.touch()
    monkeypatch.setattr(export, "_executable", lambda value: Path(value))

    def merge(adapter_path, model, revision, destination):
        assert model == str(base) and revision is None and adapter_path == adapter
        destination.mkdir()
        (destination / "config.json").write_text("{}")
        (destination / "model.safetensors").write_bytes(b"test weights")

    def tool(args, **kwargs):
        output = args[args.index("--outfile") + 1] if "--outfile" in args else args[2]
        Path(output).write_bytes(GGUF)

    run = Mock(side_effect=tool)
    monkeypatch.setattr(export, "_merge", merge)
    monkeypatch.setattr(export, "run_process", run)
    config = ExportConfig(task="export", adapter=str(adapter), converter=str(converter),
                          quantizer=str(quantizer), output_dir=str(tmp_path / "bundle"))
    return config, run


def test_export_wraps_llama_cpp_and_records_digests(export_setup):
    config, run = export_setup
    result = export.export_artifact(config)
    assert run.call_count == 2
    assert run.call_args_list[0].args[0][-2:] == ["--outtype", "f16"]
    assert run.call_args_list[1].args[0][-1] == "Q4_K_M"
    assert all(call.kwargs["check"] for call in run.call_args_list)
    bundle = Path(config.output_dir)
    assert (bundle / "model-Q4_K_M.gguf").read_bytes() == GGUF
    assert json.loads((bundle / "manifest.json").read_text())["artifacts"] == result["artifacts"]
    with pytest.raises(FileExistsError):
        export.export_artifact(config)


def test_invalid_gguf_does_not_publish(export_setup):
    config, run = export_setup
    run.side_effect = lambda cmd, **kwargs: Path(cmd[cmd.index("--outfile") + 1]).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Invalid GGUF"):
        export.export_artifact(config)
    assert not Path(config.output_dir).exists()


def test_validation_compares_the_same_suite_and_rejects_tampering(export_setup, monkeypatch, tmp_path):
    config, _ = export_setup
    export.export_artifact(config)
    dataset, labels, results = tmp_path / "test.jsonl", tmp_path / "labels.json", tmp_path / "results"
    dataset.write_text('{"prompt":"a","reference":"go"}\n{"prompt":"b","completion":" stop"}\n')
    labels.write_text('["go","stop"]')
    predictions = {}

    class Engine:
        def __init__(self, name):
            self.name = name

        def generate(self, prompt):
            predictions.setdefault(self.name, []).append(prompt)
            return " GO" if prompt == "a" else ("invalid" if "Q4_K_M" in self.name else "stop")

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        get_num_threads=lambda: 1, set_num_threads=Mock(), __version__="mock",
    ))
    monkeypatch.setattr(validate, "version", lambda name: "mock")
    monkeypatch.setattr(validate, "TransformersEngine", lambda settings: Engine(settings.model))
    monkeypatch.setattr(validate, "GGUFEngine", lambda path, settings: Engine(str(path)))
    suite = ValidateArtifactsConfig(
        task="validate-artifacts", bundle=config.output_dir, dataset=str(dataset),
        labels_file=str(labels), metric="label_exact_match", output_dir=str(results),
    )
    report = validate.validate_artifacts(suite)
    assert len(predictions) == 4 and all(prompts == ["a", "b"] for prompts in predictions.values())
    quantized = report["results"]["gguf_quantized"]
    assert quantized["score_delta_vs_gguf_f16"] == -0.5
    assert quantized["invalid_rate"] == 0.5 and quantized["p95_prediction_ms"] is not None
    assert (results / "results.csv").is_file()
    assert (results / "gguf_quantized.jsonl").is_file()
    (Path(config.output_dir) / "model-Q4_K_M.gguf").write_bytes(GGUF + b"tampered")
    with pytest.raises(ValueError, match="Artifact digest mismatch"):
        validate.validate_artifacts(suite.model_copy(update={"output_dir": str(tmp_path / "rejected")}))
    assert not (tmp_path / "rejected").exists()


def test_gguf_wrapper_uses_greedy_generation_and_limits(monkeypatch):
    llama = Mock()
    llama.tokenize.return_value = [1, 2]
    llama.create_completion.return_value = {"choices": [{"text": "test"}]}
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(
        Llama=Mock(return_value=llama), llama_supports_gpu_offload=lambda: False,
    ))
    config = ValidateArtifactsConfig(
        task="validate-artifacts", bundle="bundle", dataset="test.jsonl", output_dir="outputs",
        max_new_tokens=16,
    )
    engine = GGUFEngine(Path("model.gguf"), config)
    assert engine.generate("prompt") == "test"
    llama.create_completion.assert_called_once_with(prompt=[1, 2], temperature=0.0, max_tokens=16)
    with pytest.raises(RuntimeError, match="cannot offload GPU layers"):
        GGUFEngine(Path("model.gguf"), config.model_copy(update={"llama_gpu_layers": -1}))


def test_json_schema_checks_decoded_json(tmp_path):
    (tmp_path / "schema.json").write_text('{"type":"object","required":["label"]}')
    config = ValidateArtifactsConfig(task="validate-artifacts", bundle="bundle", dataset="test.jsonl",
                                     output_dir="out", metric="json_schema", schema_file="schema.json")
    name, metrics = validate._suite_metrics(config, tmp_path)
    score = metrics[name]
    assert score({"prediction": '{"label":"x"}'}) == 1.0
    assert score({"prediction": '{"label":NaN}'}) == 0.0
    assert score({"prediction": '{"label":1e666}'}) == 0.0
    assert score({"prediction": "[] trailing text"}) == 0.0


def test_endpoint_only_scores_deployed_responses_without_local_engines(export_setup, monkeypatch, tmp_path):
    config, _ = export_setup
    exported = export.export_artifact(config)
    bundle = Path(config.output_dir)
    (bundle / "model-f16.gguf").unlink()
    dataset = tmp_path / "endpoint-test.jsonl"
    dataset.write_text('{"prompt":"a","reference":"go"}\n{"prompt":"b","reference":"go"}\n')
    target = tmp_path / "endpoint-results"
    endpoint = ValidationEndpointConfig(base_url="https://example.test/v1", model="candidate", api_key_env="TEST_TOKEN")
    monkeypatch.setenv("TEST_TOKEN", "unit-test-token")
    request = httpx.Request("POST", "https://example.test/v1/completions")
    correct = httpx.Response(200, request=request, json={"model": "candidate", "choices": [{"text": "go"}]})
    post = Mock(return_value=correct)
    monkeypatch.setattr("kettl.inference.remote.httpx.post", post)
    monkeypatch.setattr(validate, "TransformersEngine", Mock(side_effect=AssertionError("loaded model")))
    settings = ValidateArtifactsConfig(
        task="validate-artifacts", bundle=str(bundle), dataset=str(dataset), output_dir=str(target),
        endpoint_only=True, endpoint=endpoint,
    )
    report = validate.validate_artifacts(settings)
    assert list(report["results"]) == ["served"]
    assert report["results"]["served"]["score"] == 1.0
    assert report["endpoint"]["expected_artifact_sha256"] == exported["artifacts"]["gguf_quantized"]["sha256"]
    assert "unit-test-token" not in (target / "report.json").read_text()
    assert post.call_args_list[0].kwargs["json"] == {
        "model": "candidate", "prompt": "a", "max_tokens": 64, "temperature": 0, "stream": False,
    }
    assert post.call_args_list[0].kwargs["follow_redirects"] is False
    post.return_value = httpx.Response(200, request=request, json={"model": "old-model", "choices": [{"text": "go"}]})
    blocked = tmp_path / "wrong-model"
    with pytest.raises(ValueError, match="reported a different model"):
        validate.validate_artifacts(settings.model_copy(update={"output_dir": str(blocked)}))
    assert not blocked.exists()


@pytest.mark.parametrize("command", ["export", "validate-artifacts"])
def test_artifact_cli_dry_runs(command):
    result = CliRunner().invoke(app, [command, "-c", f"configs/{command}.yaml", "--dry-run"])
    assert result.exit_code == 0, result.output
