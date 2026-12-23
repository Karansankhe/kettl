from typing import Literal

from pydantic import Field, model_validator

from .base import Config


class LaunchConfig(Config):
    task: Literal["launch"]
    recipe: str
    strategy: Literal["ddp", "fsdp", "deepspeed"] = "ddp"
    processes_per_node: int = Field(ge=1)
    nodes: int = Field(default=1, ge=1)
    node_rank: int | None = Field(default=None, ge=0)
    node_rank_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    master_addr: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9.-]*$")
    master_port: int = Field(default=29500, ge=1, le=65535)
    timeout_seconds: int = Field(default=600, ge=1)
    fsdp_layer: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    zero_stage: Literal[2, 3] | None = None

    @model_validator(mode="after")
    def validate_topology(self) -> "LaunchConfig":
        if self.world_size < 2:
            raise ValueError("Distributed training requires at least two processes.")
        if self.nodes > 1:
            if self.master_addr is None or (self.node_rank is None) == (self.node_rank_env is None):
                raise ValueError("Multi-node launch requires master_addr and exactly one node rank source.")
        elif self.node_rank is not None or self.node_rank_env is not None or self.master_addr is not None:
            raise ValueError("A single-node launch uses its own rendezvous and does not take node settings.")
        if self.node_rank is not None and self.node_rank >= self.nodes:
            raise ValueError("node_rank must be smaller than nodes.")
        if (self.strategy == "fsdp") != (self.fsdp_layer is not None):
            raise ValueError("Set fsdp_layer to the decoder layer class exactly when strategy is fsdp.")
        if self.zero_stage is not None and self.strategy != "deepspeed":
            raise ValueError("zero_stage applies only to DeepSpeed.")
        return self

    @property
    def world_size(self) -> int:
        return self.nodes * self.processes_per_node
