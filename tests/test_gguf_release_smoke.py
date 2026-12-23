"""Opt-in CPU integration test using real llama.cpp conversion and serving."""
import json
import os
import socket
import subprocess
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import httpx
import pytest

from kettl.artifacts.export import export_artifact
from kettl.artifacts.validate import validate_artifacts
from kettl.config.artifacts import ExportConfig, ValidateArtifactsConfig
from kettl.config.endpoints import ValidationEndpointConfig
from kettl.config.gates import CheckConfig, GateRule
from kettl.config.schemas import ServeConfig
from kettl.evals.gates import check_release
from kettl.inference.serving import serving_command

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "15acfc495bf4459836ca87439ab02f2827868c77"


def _launch_and_score(artifact, path, digest, bundle, suite, output, tmp_path):
    alias = f"kettl-smoke-{uuid4().hex}"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    config = ServeConfig(task="serve", engine="llama.cpp", model=str(path), alias=alias,
                         port=port, gpu_layers=0, context_size=512, gguf_sha256=digest)
    log_path = tmp_path / f"server-{output.name}.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(serving_command(config), stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = monotonic() + 90
            while monotonic() < deadline and process.poll() is None:
                try:
                    if httpx.get(base_url + "/health", timeout=2).status_code == 200:
                        break
                except httpx.RequestError:
                    pass
                sleep(0.25)
            else:
                pytest.fail(log_path.read_text(encoding="utf-8", errors="replace"))
            return validate_artifacts(ValidateArtifactsConfig(
                task="validate-artifacts", bundle=str(bundle), dataset=str(suite), output_dir=str(output),
                max_new_tokens=4, endpoint_only=True,
                endpoint=ValidationEndpointConfig(base_url=base_url + "/v1", model=alias, artifact=artifact),
            ))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


@pytest.mark.skipif(os.environ.get("KETTL_GGUF_SMOKE") != "1", reason="opt-in real llama.cpp smoke")
def test_export_quantize_serve_score_and_gate(tmp_path):
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from kettl.config.patches import PatchConfig
    from kettl.patches.checkpoint import checkpoint_fingerprint
    from kettl.patches.workflow import apply_patch
    from kettl.trainers.provenance import fingerprint

    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    local_base = tmp_path / "local-base"
    model.save_pretrained(local_base, safe_serialization=True)
    tokenizer.save_pretrained(local_base)
    patch = tmp_path / "external-patch"
    patch.mkdir()
    payload = patch / "tensors.safetensors"
    name = "model.layers.0.self_attn.q_proj.weight"
    save_file({name: torch.full_like(model.state_dict()[name], 0.0001)}, str(payload))
    (patch / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "base_sha256": checkpoint_fingerprint(local_base),
        "tensors_sha256": fingerprint(payload), "operation": "add",
        "provenance": {"editor": "fixture", "objective": "verify direct-edit interoperability"},
    }))
    patched = tmp_path / "patched"
    apply_patch(PatchConfig(task="patch", base=str(local_base), patch=str(patch), output_dir=str(patched)))
    adapter = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=4, revision=REVISION))
    with torch.no_grad():
        for name, parameter in adapter.named_parameters():
            if "lora_B" in name:
                parameter.fill_(0.001)
    seed_adapter = tmp_path / "adapter"
    adapter.save_pretrained(seed_adapter)
    tokenizer.save_pretrained(seed_adapter)
    del model, adapter
    bundle = tmp_path / "bundle"
    result = export_artifact(ExportConfig(
        task="export", adapter=str(seed_adapter), converter=os.environ["KETTL_GGUF_CONVERTER"],
        converter_python=os.environ.get("KETTL_GGUF_CONVERTER_PYTHON"),
        quantizer=os.environ["KETTL_GGUF_QUANTIZER"], output_dir=str(bundle),
    ))
    f16 = bundle / "model-f16.gguf"
    quantized = bundle / "model-Q4_K_M.gguf"
    assert 0 < quantized.stat().st_size < f16.stat().st_size
    suite = tmp_path / "suite.jsonl"
    suite.write_text('{"prompt":"Two plus two equals","reference":" four"}\n'
                     '{"prompt":"The sky is usually","reference":" blue"}\n', encoding="utf-8")
    versions = {"gguf_f16": f16, "gguf_quantized": quantized}
    reports = {}
    for name, path in versions.items():
        out = tmp_path / f"{name}-validation"
        digest = result["artifacts"][name]["sha256"]
        reports[name] = _launch_and_score(name, path, digest, bundle, suite, out, tmp_path)
        assert reports[name]["results"]["served"]["rows"] == 2
        assert reports[name]["results"]["served"]["p95_prediction_ms"] > 0
        assert (out / "served.jsonl").is_file()
    gate = check_release(CheckConfig(
        task="check", report=str(tmp_path / "gguf_quantized-validation/report.json"),
        expected={"endpoint.expected_artifact_sha256": result["artifacts"]["gguf_quantized"]["sha256"]},
        rules=[GateRule(metric="results.served.score", op="min", limit=0)],
    ))
    assert gate["passed"]
    patch_bundle = tmp_path / "patch-bundle"
    patch_export = export_artifact(ExportConfig(
        task="export", checkpoint=str(patched), base_model=str(local_base),
        converter=os.environ["KETTL_GGUF_CONVERTER"], converter_python=os.environ.get("KETTL_GGUF_CONVERTER_PYTHON"),
        quantizer=os.environ["KETTL_GGUF_QUANTIZER"], output_dir=str(patch_bundle),
    ))
    patch_digest = patch_export["artifacts"]["gguf_quantized"]["sha256"]
    patch_path = patch_bundle / "model-Q4_K_M.gguf"
    patch_report = _launch_and_score(
        "gguf_quantized", patch_path, patch_digest, patch_bundle, suite, tmp_path / "patched-validation", tmp_path,
    )
    assert patch_report["export_source"]["kind"] == "weight_patch"
    assert check_release(CheckConfig(
        task="check", report=str(tmp_path / "patched-validation/report.json"),
        expected={"endpoint.expected_artifact_sha256": patch_digest, "export_source.kind": "weight_patch"},
        rules=[GateRule(metric="results.served.score", op="min", limit=0)],
    ))["passed"]
    comparison = {
        name: {**reports[name]["results"]["served"], "artifact_bytes": path.stat().st_size}
        for name, path in versions.items()
    }
    comparison["patched_gguf_quantized"] = {
        **patch_report["results"]["served"], "artifact_bytes": patch_path.stat().st_size,
    }
    (tmp_path / "gguf-comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
