import hashlib
import json
from unittest.mock import Mock

import pytest

from open_stack_llm.config.schemas import TrainConfig
from open_stack_llm.trainers import publication


def test_publish_training(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, "pin_training_inputs", lambda config: config)
    target = tmp_path / "artifact"
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_bytes(b'{"text":"hello"}\n')
    config = TrainConfig(task="train", model="org/base", dataset=str(dataset), output_dir=str(target))
    verification = Mock()
    monkeypatch.setattr(publication, "TransformersEngine", verification)

    def train(staged_config):
        from pathlib import Path

        assert not target.exists()
        stage = Path(staged_config.output_dir)
        assert stage.parent == target.parent
        (stage / "weights").write_text("trained", encoding="utf-8")

    trainer = Mock()
    trainer.return_value.train.side_effect = lambda: train(trainer.call_args.args[0])
    monkeypatch.setattr(publication, "TRLTrainer", trainer)

    assert publication.publish_training(config) == target
    assert (target / "weights").is_file()
    manifest = json.loads((target / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    assert manifest["config"]["model"] == "org/base"
    assert manifest["dataset_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    verification.return_value.generate.assert_called_once_with("Hello")
    with pytest.raises(FileExistsError, match="already exists"):
        publication.publish_training(config)
    trainer.assert_called_once()


def test_failed_reload_keeps_stage_unpublished(tmp_path, monkeypatch):
    monkeypatch.setattr(publication, "pin_training_inputs", lambda config: config)
    target = tmp_path / "artifact"
    config = TrainConfig(task="train", model="tiny", dataset="data", output_dir=str(target))
    monkeypatch.setattr(publication, "TRLTrainer", Mock())
    monkeypatch.setattr(
        publication, "TransformersEngine", Mock(side_effect=ValueError("bad artifact")),
    )
    with pytest.raises(RuntimeError, match="bad artifact"):
        publication.publish_training(config)
    assert not target.exists()
    assert not (tmp_path / ".artifact.publish-lock").exists()
    manifests = list(tmp_path.glob(".artifact.*/run-manifest.json"))
    assert len(manifests) == 1
    assert json.loads(manifests[0].read_text(encoding="utf-8"))["status"] == "failed"


def test_reserved_destination_is_untouched(tmp_path, monkeypatch):
    lock = tmp_path / ".artifact.publish-lock"
    lock.mkdir()
    trainer = Mock()
    monkeypatch.setattr(publication, "TRLTrainer", trainer)
    config = TrainConfig(
        task="train", model="tiny", dataset="data", output_dir=str(tmp_path / "artifact"),
    )
    with pytest.raises(FileExistsError, match="reserved"):
        publication.publish_training(config)
    assert lock.is_dir()
    trainer.assert_not_called()


