"""Public Python workflows shared with the CLI."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, TypeVar

from .config import load_config
from .config.artifacts import ExportConfig, ValidateArtifactsConfig
from .config.base import Config
from .config.distributed import LaunchConfig
from .config.gates import CheckConfig
from .config.improve import ImproveConfig
from .config.schemas import DeployConfig, EvalConfig, InferConfig, ServeConfig, SynthConfig, TrainConfig
from .config.workflows import BenchmarkConfig, CurateConfig, ToolSynthConfig
from .core import BaseInferenceEngine

_Config = TypeVar("_Config", bound=Config)
Metric = Callable[[Mapping[str, Any]], float]


def _settings(config: _Config | str | Path, expected: type[_Config]) -> _Config:
    value = load_config(config) if isinstance(config, (str, Path)) else config
    if not isinstance(value, expected):
        raise ValueError(f"Expected a {expected.__name__} recipe.")
    return expected.model_validate(value.model_dump(mode="python"))


@dataclass(frozen=True)
class TrainingResult:
    """Paths to the published artifact and its run manifest."""

    path: Path
    manifest_path: Path


def train(config: TrainConfig | str | Path) -> TrainingResult:
    """Train and publish a reload-checked model or adapter."""
    from .trainers.publication import publish_training

    settings = _settings(config, TrainConfig)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("Use kettl launch for distributed training.")
    path = publish_training(settings)
    return TrainingResult(path=path, manifest_path=path / "run-manifest.json")


def evaluate(config: EvalConfig | str | Path, *, metrics: Mapping[str, Metric] | None = None) -> dict[str, Any]:
    """Evaluate predictions using the recipe and return the JSON-compatible report."""
    from .evals.runner import EvaluationRunner

    settings = _settings(config, EvalConfig)
    runner = EvaluationRunner(settings) if metrics is None else EvaluationRunner(settings, metrics=metrics)
    return runner.evaluate()


def _inference_engine(settings: InferConfig) -> BaseInferenceEngine:
    if settings.endpoint is not None:
        from .inference.remote import ChatEndpointEngine

        return ChatEndpointEngine(settings)
    from .inference.local import TransformersEngine

    return TransformersEngine(settings)


def infer(config: InferConfig | str | Path) -> str:
    """Generate a single completion from the recipe prompt."""
    settings = _settings(config, InferConfig)
    return _inference_engine(settings).generate(settings.prompt)


def inference_engine(config: InferConfig | str | Path) -> BaseInferenceEngine:
    """Open an inference engine for repeated calls to generate."""
    return _inference_engine(_settings(config, InferConfig))


def check(config: CheckConfig | str | Path) -> dict[str, Any]:
    """Return the gate verdict. A policy breach is returned as a failed verdict."""
    from .evals.gates import check_release

    return check_release(_settings(config, CheckConfig))


def init(destination: str | Path = "quickstart") -> int:
    """Write bundled starter recipes and return the number of files."""
    from .quickstart import write_examples

    return write_examples(Path(destination))


def launch(config: str | Path, *, events: bool = False) -> int:
    """Run a distributed launch recipe from disk and return its exit status."""
    from .trainers.launch import launch_training

    path = Path(config)
    return launch_training(_settings(path, LaunchConfig), path, events=events)


def synthesize(config: SynthConfig | str | Path) -> tuple[Path, int, int]:
    """Write generated examples and return the path, success count, and failure count."""
    from .inference.local import TransformersEngine
    from .synth import synthesize_report

    settings = _settings(config, SynthConfig)
    return synthesize_report(settings, TransformersEngine(settings))


def synthesize_tools(config: ToolSynthConfig | str | Path) -> dict[str, int | str]:
    """Generate scripted tool conversations and return the output report."""
    from .data_workflows import synthesize_tools as run
    from .inference.local import TransformersEngine

    settings = _settings(config, ToolSynthConfig)
    return run(settings, TransformersEngine(settings))


def curate(config: CurateConfig | str | Path) -> dict[str, int | str]:
    """Filter and deduplicate JSONL rows and return the curation report."""
    from .data_workflows import curate as run

    return run(_settings(config, CurateConfig))


def improve(config: ImproveConfig | str | Path) -> dict[str, Any]:
    """Mine failures and publish the data-improvement report."""
    from .evals.improve import improve as run

    return run(_settings(config, ImproveConfig))


def benchmark(config: BenchmarkConfig | str | Path) -> int:
    """Run LM Evaluation Harness and return its exit status."""
    from .evals.benchmark import benchmark as run

    return run(_settings(config, BenchmarkConfig))


def export(config: ExportConfig | str | Path) -> dict[str, Any]:
    """Export a checkpoint or adapter and return the artifact manifest."""
    from .artifacts.export import export_artifact

    return export_artifact(_settings(config, ExportConfig))


def validate_artifacts(config: ValidateArtifactsConfig | str | Path) -> dict[str, Any]:
    """Score local artifacts or served responses and return the validation report."""
    from .artifacts.validate import validate_artifacts as run

    return run(_settings(config, ValidateArtifactsConfig))


def serve(config: ServeConfig | str | Path) -> int:
    """Run a loopback inference server in the foreground and return its exit status."""
    from .inference.serving import serve as run

    return run(_settings(config, ServeConfig))


def deploy(config: DeployConfig | str | Path) -> dict[str, str | None]:
    """Submit a protected managed endpoint and return its status."""
    from .inference.serving import deploy as run

    return run(_settings(config, DeployConfig))


def recover(output_dir: str | Path) -> Path | None:
    """Release a verifiably stale reservation and return its staging path if present."""
    from .trainers.recovery import recover as run

    return run(Path(output_dir))
