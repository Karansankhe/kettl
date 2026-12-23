import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from typer.testing import CliRunner

from kettl.cli import app
from kettl.config.distributed import LaunchConfig
from kettl.config.schemas import TrainConfig
from kettl.trainers import distributed, launch, publication

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["ddp-cpu", "fsdp", "deepspeed", "multinode"])
def test_launch_recipe_dry_run(name):
    result = CliRunner().invoke(app, ["launch", "-c", str(ROOT / f"configs/launch-{name}.yaml"), "--dry-run"])
    assert result.exit_code == 0, result.output


def test_multi_node_launch_passes_scheduler_rank(monkeypatch, tmp_path):
    (tmp_path / "train.yaml").write_text(yaml.safe_dump({
        "task": "train", "model": "org/model", "dataset": "org/dataset", "use_cpu": True,
    }))
    monkeypatch.setenv("SLURM_NODEID", "1")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    run = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(launch, "subprocess", SimpleNamespace(run=run))
    config = LaunchConfig(
        task="launch", recipe="train.yaml", processes_per_node=2, nodes=2,
        master_addr="trainer-0.internal", node_rank_env="SLURM_NODEID",
    )
    assert launch.launch_training(config, tmp_path / "launch.yaml") == 0
    command = run.call_args.args[0]
    assert command[command.index("--node-rank") + 1] == "1"
    assert command[command.index("--nnodes") + 1] == "2"
    assert command[command.index("--max-restarts") + 1] == "0"
    assert command[-2] == "kettl.trainers.distributed"
    assert run.call_args.kwargs["check"] is False


def test_sharded_training_options_require_full_final_export():
    fsdp = LaunchConfig(task="launch", recipe="train.yaml", processes_per_node=2,
                        strategy="fsdp", fsdp_layer="LlamaDecoderLayer")
    zero = LaunchConfig(task="launch", recipe="train.yaml", processes_per_node=2,
                        strategy="deepspeed", zero_stage=3)
    assert launch.trainer_arguments(fsdp)["fsdp"] == "full_shard auto_wrap"
    assert launch.trainer_arguments(fsdp)["fsdp_config"]["transformer_layer_cls_to_wrap"] == ["LlamaDecoderLayer"]
    assert launch.trainer_arguments(zero)["deepspeed"]["zero_optimization"] == {
        "stage": 3, "stage3_gather_16bit_weights_on_model_save": True,
    }
    assert launch.trainer_arguments(zero)["save_strategy"] == "no"


def test_publication_and_peers_use_the_same_resolved_staging_recipe(monkeypatch, tmp_path):
    class Group:
        message = None
        phases = []

        def get_backend(self):
            return "gloo"

        def broadcast_object_list(self, message, src):
            assert src == 0
            if message[0] is None:
                message[0] = self.message
            else:
                self.message = message[0]

        def barrier(self):
            self.phases.append("barrier")

        def destroy_process_group(self):
            self.phases.append("destroy")

    group = Group()
    launch_config = LaunchConfig(task="launch", recipe="train.yaml", processes_per_node=2)
    target = tmp_path / "output"
    received = []

    class Trainer:
        def __init__(self, config, training_options):
            received.append(config)

        def train(self):
            if self.on_device is not None:
                self.on_device("cpu")
                assert not target.exists()
                distributed_run.train_peer()

    monkeypatch.setattr(distributed, "TRLTrainer", Trainer)
    monkeypatch.setattr(publication, "TransformersEngine", Mock())
    monkeypatch.setattr(publication, "pin_training_inputs",
                        lambda config: config.model_copy(update={"model_revision": "a" * 40}))
    config = TrainConfig(task="train", model="org/model", dataset="org/dataset",
                         output_dir=str(target), use_cpu=True)
    distributed_run = distributed.DistributedTraining(launch_config, group)
    publication.publish_training(config, distributed=distributed_run)
    assert len(received) == 2 and received[0] == received[1]
    assert received[0].model_revision == "a" * 40 and received[0].output_dir != str(target)
    assert group.phases == ["barrier", "destroy", "barrier", "destroy"]
    report = json.loads((target / "run-manifest.json").read_text())
    assert report["status"] == "completed"
    assert report["distributed"]["world_size"] == 2
    assert report["distributed"]["collective_backend"] == "gloo"


def test_peers_reject_mismatched_recipe():
    def mismatched(digests, digest):
        digests[:] = [digest, "different"]

    group = SimpleNamespace(get_world_size=lambda: 2, all_gather_object=mismatched)
    config = TrainConfig(task="train", model="org/model", dataset="org/dataset")
    with pytest.raises(ValueError, match="Workers disagree"):
        distributed._check_shared_recipe(group, LaunchConfig(
            task="launch", recipe="train.yaml", processes_per_node=2,
        ), config)
