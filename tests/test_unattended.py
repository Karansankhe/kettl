import json
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest
import yaml
from typer.testing import CliRunner

from open_stack_llm.cli import app
from open_stack_llm.config.schemas import TrainConfig
from open_stack_llm.trainers import provenance, publication, recovery

runner = CliRunner()


def test_resolves_hub_refs_to_immutable_commits(monkeypatch):
    api = Mock()
    api.model_info.return_value = SimpleNamespace(sha="a" * 40)
    api.dataset_info.return_value = SimpleNamespace(sha="b" * 40)
    monkeypatch.setattr(provenance, "HfApi", Mock(return_value=api))
    config = TrainConfig(
        task="train", model="org/model", model_revision="release", dataset="org/data",
    )
    result = provenance.pin_training_inputs(config)
    assert result.model_revision == "a" * 40
    assert result.dataset_revision == "b" * 40
    api.model_info.assert_called_once_with("org/model", revision="release", timeout=15)
    api.dataset_info.assert_called_once_with("org/data", revision=None, timeout=15)


def test_hub_training_loads_exact_revisions(monkeypatch):
    import sys
    from open_stack_llm.trainers.sft import TRLTrainer

    base, tokenizer, dataset_loader, factory = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(SFTConfig=Mock(), SFTTrainer=factory))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=dataset_loader))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(LoraConfig=Mock()))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForCausalLM=base, AutoModelForImageTextToText=Mock(),
        AutoTokenizer=tokenizer, AutoProcessor=Mock(),
    ))
    config = TrainConfig(
        task="train", model="org/model", model_revision="a" * 40, seed=123,
        dataset="org/data", dataset_revision="b" * 40,
    )
    TRLTrainer(config).train()
    base.from_pretrained.assert_called_once_with("org/model", revision="a" * 40)
    tokenizer.from_pretrained.assert_called_once_with("org/model", revision="a" * 40)
    dataset_loader.assert_called_once_with("org/data", split="train", revision="b" * 40)
    assert factory.call_args.kwargs["processing_class"] is tokenizer.from_pretrained.return_value


def test_stale_reservation_requires_exited_same_host_process(tmp_path, monkeypatch):
    target = tmp_path / "artifact"
    run = "1" * 32
    lock = tmp_path / ".artifact.publish-lock"
    lock.mkdir()
    owner = lock / "owner.json"
    local = {"pid": 123, "host": socket.gethostname(), "process_started": 321.0, "run_id": run}
    owner.write_text(json.dumps(dict(local, host="other-host")), encoding="utf-8")
    with pytest.raises(ValueError, match="host that created"):
        recovery.recover(target)
    owner.write_text(json.dumps(local), encoding="utf-8")
    monkeypatch.setattr(recovery.psutil, "Process", Mock(return_value=SimpleNamespace(create_time=lambda: 321.0)))
    with pytest.raises(RuntimeError, match="still running"):
        recovery.recover(target)
    staging = tmp_path / f".artifact.{run}.staging"
    staging.mkdir()
    recovery.write_manifest(staging, {"run_id": run, "status": "running"})
    monkeypatch.setattr(recovery.psutil, "Process", Mock(side_effect=psutil.NoSuchProcess(123)))
    assert recovery.recover(target) == staging
    assert not lock.exists()
    assert recovery.read_object(staging / "run-manifest.json")["status"] == "interrupted"


def test_interrupt_preserves_staging_and_reserve_releases(tmp_path, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    dataset = tmp_path / "data.jsonl"
    dataset.write_text('{"text":"hi"}\n', encoding="utf-8")
    config = TrainConfig(task="train", model=str(model), dataset=str(dataset),
                         output_dir=str(tmp_path / "artifact"))
    trainer = Mock()
    trainer.return_value.train.side_effect = KeyboardInterrupt
    monkeypatch.setattr(publication, "TRLTrainer", trainer)
    with pytest.raises(KeyboardInterrupt):
        publication.publish_training(config)
    staging = next(tmp_path.glob(".artifact.*/run-manifest.json"))
    assert recovery.read_object(staging)["status"] == "interrupted"
    assert not Path(config.output_dir).exists()
    assert not (tmp_path / ".artifact.publish-lock").exists()


def test_resume_rejects_incomplete_and_incompatible_checkpoints(tmp_path):
    path = tmp_path / "checkpoint-1"
    path.mkdir()
    manifest = {
        "compatibility": {"seed": 42}, "dependencies": {}, "python": "3.11",
        "dataset_sha256": "abc", "requested_device": "cpu", "local_model_digests": {},
    }
    with pytest.raises(ValueError, match="missing trainer"):
        recovery.validate_resume(path, manifest)
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth", "model.safetensors"):
        (path / name).touch()
    (path / "trainer_state.json").write_text('{"global_step":1,"max_steps":2}', encoding="utf-8")
    old = dict(manifest, schema_version=2, status="interrupted", device="cpu")
    recovery.write_manifest(tmp_path, old)
    assert recovery.validate_resume(path, manifest) == (1, "cpu")
    with pytest.raises(ValueError, match="dataset_sha256"):
        recovery.validate_resume(path, dict(manifest, dataset_sha256="changed"))


def test_eval_reports_invalid_verdicts_separately(tmp_path, monkeypatch):
    dataset = tmp_path / "eval.jsonl"
    dataset.write_text('invalid\n{"prediction":"invalid verdict"}\n{"prediction":"valid verdict"}\n',
                       encoding="utf-8")
    engine = Mock()
    engine.generate.side_effect = ["ambiguous", "1"]
    monkeypatch.setattr("open_stack_llm.evals.judge.TransformersEngine", Mock(return_value=engine))
    config = tmp_path / "eval.yaml"
    config.write_text(yaml.safe_dump({
        "task": "eval", "dataset": str(dataset), "metric": "llm_judge", "error_policy": "skip",
        "judge": {"model": "tiny", "rubric": "pass if correct"},
    }), encoding="utf-8")
    result = runner.invoke(app, ["--events", "eval", "-c", str(config)])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["failed"] == 2
    assert report["invalid_judge_verdicts"] == 1
    events = [json.loads(line) for line in result.stderr.splitlines()]
    assert len({event["run_id"] for event in events}) == 1
    assert [event["outcome"] for event in events] == ["failed", "invalid_judge_verdict", "completed"]
    assert "ambiguous" not in result.stderr


def test_hard_row_limit_counts_failed_rows(tmp_path):
    dataset = tmp_path / "eval.jsonl"
    dataset.write_text('invalid\n{"prediction":1,"reference":1}\n', encoding="utf-8")
    config = tmp_path / "eval.yaml"
    config.write_text(yaml.safe_dump({
        "task": "eval", "dataset": str(dataset), "max_records": 1, "error_policy": "skip",
    }), encoding="utf-8")
    result = runner.invoke(app, ["eval", "-c", str(config)])
    assert result.exit_code == 1
    assert "Evaluation record count exceeds" in result.output


def test_remote_prompt_limit_blocks_request(monkeypatch):
    from open_stack_llm.config.schemas import ChatEndpointConfig, InferConfig
    from open_stack_llm.inference.remote import ChatEndpointEngine

    post = Mock()
    monkeypatch.setattr("open_stack_llm.inference.remote.httpx.post", post)
    config = InferConfig(
        task="infer", model="tiny", prompt="too long", max_input_chars=3,
        endpoint=ChatEndpointConfig(base_url="http://127.0.0.1:8000/v1"),
    )
    with pytest.raises(ValueError, match="Prompt characters"):
        ChatEndpointEngine(config).generate(config.prompt)
    post.assert_not_called()


def test_synthesis_limit_preserves_existing_output(tmp_path):
    from open_stack_llm.config.schemas import SynthConfig
    from open_stack_llm.synth import synthesize_report

    target = tmp_path / "out.jsonl"
    target.write_text("existing", encoding="utf-8")
    config = SynthConfig(
        task="synth", model="tiny", prompts=["first", "second"], count=2,
        max_records=3, output_file=str(target), error_policy="skip",
    )
    engine = Mock()
    with pytest.raises(ValueError, match="Synthesis record count"):
        synthesize_report(config, engine)
    assert target.read_text(encoding="utf-8") == "existing"
    engine.generate.assert_not_called()
