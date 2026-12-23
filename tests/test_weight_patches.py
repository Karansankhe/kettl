import json
from pathlib import Path

import pytest
import torch
import yaml
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from typer.testing import CliRunner

from kettl.cli import app
from kettl.config.patches import PatchConfig
from kettl.patches.checkpoint import checkpoint_fingerprint
from kettl.patches.workflow import apply_patch, inspect_patch
from kettl.trainers.provenance import fingerprint


@pytest.fixture
def inputs(tmp_path):
    base = tmp_path / "base"
    patch = tmp_path / "patch"
    output = tmp_path / "output"
    base.mkdir()
    patch.mkdir()
    (base / "config.json").write_text('{"model_type":"llama"}')
    (base / "tokenizer.json").write_text("{}")
    (base / "additional_chat_templates").mkdir()
    (base / "additional_chat_templates/custom.jinja").write_text("{{ messages }}")
    save_file({"layer.weight": torch.tensor([1., 2.]), "untouched": torch.tensor([9.])},
              str(base / "model.safetensors"), metadata={"format": "pt"})
    payload = patch / "tensors.safetensors"
    save_file({"layer.weight": torch.tensor([0.5, 0.])}, str(payload))
    manifest = {
        "schema_version": 1, "operation": "add",
        "base_sha256": checkpoint_fingerprint(base), "tensors_sha256": fingerprint(payload),
        "provenance": {"editor": "external-test", "objective": "change one toy weight"},
    }
    (patch / "manifest.json").write_text(json.dumps(manifest))
    return PatchConfig(task="patch", base=str(base), patch=str(patch), output_dir=str(output))


def test_cli_inspects_and_publishes_patch_without_modifying_inputs(inputs, tmp_path):
    recipe = tmp_path / "patch.yaml"
    recipe.write_text(yaml.safe_dump(inputs.model_dump()))
    base, patch, output = map(Path, (inputs.base, inputs.patch, inputs.output_dir))
    raw_base, raw_patch = (base / "model.safetensors").read_bytes(), (patch / "tensors.safetensors").read_bytes()
    runner = CliRunner()
    digest = runner.invoke(app, ["patch", "fingerprint", inputs.base])
    assert digest.exit_code == 0 and digest.stdout.strip() == checkpoint_fingerprint(base)
    inspected = runner.invoke(app, ["patch", "inspect", "-c", str(recipe)])
    assert inspected.exit_code == 0, inspected.output
    report = json.loads(inspected.stdout)
    assert report["changed_elements"] == 1
    assert report["tensors"][0]["max_absolute_change"] == 0.5
    dry = runner.invoke(app, ["patch", "apply", "-c", str(recipe), "--dry-run"])
    assert dry.exit_code == 0 and json.loads(dry.stdout) == report
    assert not output.exists()
    applied = runner.invoke(app, ["patch", "apply", "-c", str(recipe)])
    assert applied.exit_code == 0, applied.output
    assert load_file(str(output / "model.safetensors"))["layer.weight"].tolist() == [1.5, 2.]
    assert load_file(str(output / "model.safetensors"))["untouched"].tolist() == [9.]
    assert (output / "tokenizer.json").read_bytes() == (base / "tokenizer.json").read_bytes()
    assert (output / "additional_chat_templates/custom.jinja").read_text() == "{{ messages }}"
    with safe_open(str(output / "model.safetensors"), framework="pt") as handle:
        assert handle.metadata() == {"format": "pt"}
    receipt = json.loads((output / "weight-patch.json").read_text())
    assert receipt["output_sha256"] == checkpoint_fingerprint(output)
    assert (base / "model.safetensors").read_bytes() == raw_base
    assert (patch / "tensors.safetensors").read_bytes() == raw_patch
    assert runner.invoke(app, ["patch", "apply", "-c", str(recipe)]).exit_code == 2


def test_sharded_replacement_preserves_index_and_untouched_shard(inputs):
    base, patch, output = map(Path, (inputs.base, inputs.patch, inputs.output_dir))
    (base / "model.safetensors").unlink()
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    save_file({"layer.weight": torch.tensor([1., 2.])}, str(base / first))
    save_file({"untouched": torch.tensor([9.])}, str(base / second))
    index = "model.safetensors.index.json"
    (base / index).write_text(json.dumps({"weight_map": {"layer.weight": first, "untouched": second}}))
    manifest = json.loads((patch / "manifest.json").read_text())
    manifest.update(base_sha256=checkpoint_fingerprint(base), operation="replace")
    (patch / "manifest.json").write_text(json.dumps(manifest))
    apply_patch(inputs)
    assert load_file(str(output / first))["layer.weight"].tolist() == [0.5, 0.]
    for name in (index, second):
        assert (base / name).read_bytes() == (output / name).read_bytes()


@pytest.mark.parametrize("kind, match", [
    ("base", "Base checkpoint digest"), ("payload", "payload digest"), ("missing", "absent"),
    ("dtype", "shape or dtype"), ("shape", "shape or dtype"), ("nan", "nonfinite"),
    ("overflow", "would produce nonfinite weights"),
])
def test_incompatible_patch_fails_without_publication(inputs, kind, match):
    base, patch, output = map(Path, (inputs.base, inputs.patch, inputs.output_dir))
    manifest_path, payload = patch / "manifest.json", patch / "tensors.safetensors"
    manifest = json.loads(manifest_path.read_text())
    if kind == "base":
        (base / "tokenizer.json").write_text('{"changed":true}')
    elif kind == "payload":
        payload.write_bytes(b"changed")
    else:
        key = "missing.weight" if kind == "missing" else "layer.weight"
        value = {
            "dtype": torch.tensor([0.5, 0.], dtype=torch.float64),
            "shape": torch.tensor([0.5]),
            "nan": torch.tensor([float("nan"), 0.]),
            "overflow": torch.full((2,), torch.finfo(torch.float32).max),
        }.get(kind, torch.tensor([1., 2.]))
        if kind == "overflow":
            save_file({key: value}, str(base / "model.safetensors"))
            manifest["base_sha256"] = checkpoint_fingerprint(base)
        save_file({key: value}, str(payload))
        manifest["tensors_sha256"] = fingerprint(payload)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=match):
        apply_patch(inputs)
    assert not output.exists()


def test_rejects_index_entries_outside_the_checkpoint(inputs):
    base = Path(inputs.base)
    (base / "model.safetensors").unlink()
    (base / "model.safetensors.index.json").write_text(
        '{"weight_map":{"layer.weight":"../model.safetensors"}}'
    )
    with pytest.raises(ValueError, match="by filename"):
        inspect_patch(inputs)


def test_patched_weights_reload_in_transformers(tmp_path):
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    base, patch, output = (tmp_path / name for name in ("base", "patch", "output"))
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    ))
    name = "model.layers.0.self_attn.q_proj.weight"
    before = model.state_dict()[name].clone()
    model.save_pretrained(base, safe_serialization=True)
    patch.mkdir()
    payload = patch / "tensors.safetensors"
    save_file({name: torch.full_like(before, 0.125)}, str(payload))
    (patch / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "operation": "add", "base_sha256": checkpoint_fingerprint(base),
        "tensors_sha256": fingerprint(payload), "provenance": {"editor": "test", "objective": "check reload"},
    }))
    apply_patch(PatchConfig(task="patch", base=str(base), patch=str(patch), output_dir=str(output)))
    reloaded = AutoModelForCausalLM.from_pretrained(output)
    torch.testing.assert_close(reloaded.state_dict()[name], before + 0.125, atol=0, rtol=0)
