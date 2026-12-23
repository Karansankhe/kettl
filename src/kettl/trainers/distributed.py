import argparse
import hashlib
import json
import os
from collections.abc import Callable
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path

from ..config import load_config
from ..config.distributed import LaunchConfig
from ..config.schemas import TrainConfig
from ..diagnostics import observe
from .launch import load_training_recipe, trainer_arguments
from .publication import publish_training
from .sft import TRLTrainer


class DistributedTraining:
    def __init__(self, config: LaunchConfig, group) -> None:
        self.config = config
        self.group = group

    @property
    def metadata(self) -> dict:
        return {
            "strategy": self.config.strategy, "world_size": self.config.world_size,
            "nodes": self.config.nodes, "processes_per_node": self.config.processes_per_node,
            "collective_backend": self.group.get_backend(),
            "fsdp_layer": self.config.fsdp_layer,
            "zero_stage": (self.config.zero_stage or 2) if self.config.strategy == "deepspeed" else None,
        }

    def _train_rank(self, recipe: TrainConfig, on_device: Callable[[str], None] | None = None) -> None:
        if not Path(recipe.output_dir).is_dir():
            raise ValueError("The training staging directory must be visible to every node at the same path.")
        trainer = TRLTrainer(recipe, training_options=trainer_arguments(self.config))
        trainer.on_device = on_device
        trainer.train()
        self.group.barrier()
        del trainer
        self.group.destroy_process_group()
        if self.config.strategy == "deepspeed":
            from transformers.integrations.deepspeed import unset_hf_deepspeed_config

            unset_hf_deepspeed_config()
        os.environ.pop("ACCELERATE_USE_FSDP", None)
        os.environ.pop("ACCELERATE_USE_DEEPSPEED", None)

    def train_primary(self, recipe: TrainConfig, on_device: Callable[[str], None]) -> None:
        self.group.broadcast_object_list([recipe.model_dump(mode="json")], src=0)
        self._train_rank(recipe, on_device)

    def train_peer(self) -> None:
        message = [None]
        self.group.broadcast_object_list(message, src=0)
        self._train_rank(TrainConfig.model_validate(message[0]))


def _check_shared_recipe(group, launch: LaunchConfig, recipe: TrainConfig) -> None:
    topology = launch.model_dump(mode="json", exclude={"node_rank", "node_rank_env"})
    fields = {"launch": topology, "train": recipe.model_dump(mode="json"), "cwd": str(Path.cwd())}
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    digests = [None] * group.get_world_size()
    group.all_gather_object(digests, digest)
    if any(peer != digest for peer in digests):
        raise ValueError("Workers disagree on the launch recipe, training recipe, or working directory.")


def worker(source: Path, *, events: bool = False) -> None:
    import torch
    from torch import distributed as group

    launch = load_config(source)
    if not isinstance(launch, LaunchConfig):
        raise ValueError("The distributed worker requires a launch config.")
    recipe = load_training_recipe(launch, source)
    if int(os.environ.get("WORLD_SIZE", "1")) != launch.world_size:
        raise ValueError("The worker count does not match the launch recipe. Start with kettl launch.")
    if launch.strategy == "deepspeed" and find_spec("deepspeed") is None:
        raise RuntimeError("Install DeepSpeed in the training environment before selecting it.")
    os.environ["ACCELERATE_USE_CPU"] = str(recipe.use_cpu).lower()
    for name in ("ACCELERATE_USE_FSDP", "ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_MEGATRON_LM"):
        os.environ.pop(name, None)
    if launch.strategy == "fsdp":
        os.environ["FSDP_VERSION"] = "1"
        os.environ["FSDP_STATE_DICT_TYPE"] = "FULL_STATE_DICT"
    local_rank = int(os.environ["LOCAL_RANK"])
    if recipe.use_cpu:
        collective = "gloo"
    else:
        if local_rank >= torch.cuda.device_count() or not group.is_nccl_available():
            raise RuntimeError("CUDA distributed training requires an NCCL-enabled build and one GPU per local worker.")
        torch.cuda.set_device(local_rank)
        collective = "nccl"
    group.init_process_group(backend=collective, timeout=timedelta(seconds=launch.timeout_seconds))
    try:
        _check_shared_recipe(group, launch, recipe)
        run = DistributedTraining(launch, group)
        if group.get_rank() == 0:
            with observe("train", events):
                target = publish_training(recipe, distributed=run)
            print(f"Saved distributed training output to {target}")
        else:
            run.train_peer()
    finally:
        if group.is_initialized():
            group.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--events", action="store_true")
    args = parser.parse_args()
    worker(args.config, events=args.events)
