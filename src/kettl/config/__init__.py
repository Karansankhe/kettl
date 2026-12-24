from pathlib import Path

import yaml
from pydantic import TypeAdapter

from .artifacts import ExportConfig, ValidateArtifactsConfig
from .distributed import LaunchConfig
from .endpoints import ChatEndpointConfig, ValidationEndpointConfig
from .gates import CheckConfig, GateRule
from .improve import ImproveConfig
from .patches import PatchCompareConfig, PatchConfig
from .schemas import DeployConfig, EvalConfig, InferConfig, ServeConfig, SynthConfig, TaskConfig, TrainConfig
from .workflows import BenchmarkConfig, CurateConfig, ToolSynthConfig

__all__ = [
    "BenchmarkConfig", "ChatEndpointConfig", "CheckConfig", "CurateConfig", "DeployConfig", "EvalConfig",
    "ExportConfig", "GateRule", "ImproveConfig", "InferConfig", "LaunchConfig", "PatchCompareConfig",
    "PatchConfig", "ServeConfig", "SynthConfig", "TaskConfig", "ToolSynthConfig", "TrainConfig",
    "ValidateArtifactsConfig", "ValidationEndpointConfig", "load_config",
]

_adapter = TypeAdapter(TaskConfig)


def load_config(path: str | Path) -> TaskConfig:
    """Validate a single YAML document without accessing model or dataset resources."""
    with Path(path).open(encoding="utf-8") as stream:
        return _adapter.validate_python(yaml.safe_load(stream))
