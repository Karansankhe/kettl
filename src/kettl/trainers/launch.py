import os
import subprocess
import sys
from pathlib import Path

from ..config import load_config
from ..config.distributed import LaunchConfig
from ..config.schemas import TrainConfig


def load_training_recipe(launch: LaunchConfig, source: Path) -> TrainConfig:
    path = source.resolve().parent / launch.recipe
    recipe = load_config(path)
    if not isinstance(recipe, TrainConfig):
        raise ValueError("recipe must point to a train YAML file.")
    if recipe.backend != "trl" or recipe.modality != "text" or recipe.method not in {"sft", "pretrain"}:
        raise ValueError("Distributed launch currently supports TRL text SFT and pre-training.")
    if recipe.resume_from is not None or recipe.save_steps is not None:
        raise ValueError("Distributed launch does not support intermediate checkpoint save or resume.")
    if recipe.adapter == "qlora":
        raise ValueError("Distributed launch does not support QLoRA.")
    if launch.strategy != "ddp" and (recipe.use_cpu or recipe.adapter != "none"):
        raise ValueError("FSDP and DeepSpeed recipes require CUDA and full-weight training (adapter: none).")
    return recipe


def _node_rank(config: LaunchConfig) -> int:
    if config.node_rank is not None:
        return config.node_rank
    if config.node_rank_env is None:
        return 0
    raw = os.environ.get(config.node_rank_env, "")
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 9 or int(raw) >= config.nodes:
        raise ValueError(f"{config.node_rank_env} must be a node rank from 0 through {config.nodes - 1}.")
    return int(raw)


def launch_training(config: LaunchConfig, source: Path, *, events: bool = False) -> int:
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Run kettl launch once per node, outside any torchrun worker group.")
    load_training_recipe(config, source)
    command = [
        sys.executable, "-m", "torch.distributed.run", "--nnodes", str(config.nodes),
        "--nproc-per-node", str(config.processes_per_node), "--max-restarts", "0",
    ]
    if config.nodes == 1:
        # Bind the rendezvous only to loopback and allocate a free port.
        command += ["--rdzv-backend", "c10d", "--rdzv-endpoint", "127.0.0.1:0", "--local-addr", "127.0.0.1",
                    "--rdzv-conf", f"join_timeout={config.timeout_seconds}"]
    else:
        assert config.master_addr is not None
        command += ["--node-rank", str(_node_rank(config)), "--master-addr", config.master_addr,
                    "--master-port", str(config.master_port),
                    "--rdzv-conf", f"timeout={config.timeout_seconds}"]
    command += ["--module", "kettl.trainers.distributed", str(source.resolve())]
    if events:
        command.append("--events")
    env = os.environ.copy()
    if os.name == "nt":
        env.setdefault("USE_LIBUV", "0")
    code = subprocess.run(command, env=env, check=False).returncode
    return code if code >= 0 else 128 - code


def trainer_arguments(config: LaunchConfig) -> dict:
    options = {"ddp_timeout": config.timeout_seconds, "save_strategy": "no", "save_on_each_node": False}
    if config.strategy == "fsdp":
        options.update(fsdp="full_shard auto_wrap", fsdp_config={
            "transformer_layer_cls_to_wrap": [config.fsdp_layer], "use_orig_params": True,
        })
    elif config.strategy == "deepspeed":
        options["deepspeed"] = {
            "train_batch_size": "auto", "train_micro_batch_size_per_gpu": "auto",
            "gradient_accumulation_steps": "auto", "gradient_clipping": "auto",
            "fp16": {"enabled": "auto"},
            "zero_optimization": {"stage": config.zero_stage or 2,
                                  "stage3_gather_16bit_weights_on_model_save": True},
        }
    return options
