from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib.metadata import entry_points

from ..config.schemas import TrainConfig
from ..core import BaseTrainer
from .sft import TRLTrainer

ENTRY_POINT_GROUP = "kettl.training_backends"


@dataclass(frozen=True)
class TrainingBackend:
    """A registered factory for trainers that write into Kettl's staging directory."""

    create_trainer: Callable[[TrainConfig], BaseTrainer]
    dependencies: tuple[str, ...] = ()
    fuses_adapter: bool = False
    implementation: str | None = None

    def artifact_kind(self, config: TrainConfig) -> str:
        return "model" if self.fuses_adapter or config.adapter == "none" else "peft_adapter"


def resolve_backend(name: str) -> TrainingBackend:
    if name == "trl":
        return TrainingBackend(TRLTrainer, implementation="kettl.trainers.sft:TRLTrainer")
    if name == "unsloth":
        from .unsloth import UnslothTrainer

        return TrainingBackend(UnslothTrainer, ("unsloth", "unsloth-zoo"),
                               implementation="kettl.trainers.unsloth:UnslothTrainer")
    if name == "mlx":
        from .mlx import MLXTrainer

        return TrainingBackend(MLXTrainer, ("mlx", "mlx-lm"), fuses_adapter=True,
                               implementation="kettl.trainers.mlx:MLXTrainer")
    matches = list(entry_points(group=ENTRY_POINT_GROUP, name=name))
    if len(matches) != 1:
        problem = "is not installed" if not matches else "has multiple registrations"
        raise ValueError(f"Training backend {name!r} {problem} in {ENTRY_POINT_GROUP}.")
    entry = matches[0]
    try:
        backend = entry.load()
    except Exception as exc:
        raise RuntimeError(f"Could not load training backend {name!r}: {exc}") from exc
    if not isinstance(backend, TrainingBackend) or not callable(backend.create_trainer):
        raise ValueError(f"Training backend {name!r} must register a TrainingBackend instance.")
    dependencies = backend.dependencies
    if entry.dist is not None:
        dependencies = (*dependencies, entry.dist.name)
    return replace(backend, dependencies=dependencies, implementation=entry.value)
