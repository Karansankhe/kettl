import json
from pathlib import Path

import typer
import yaml
from jsonschema.exceptions import SchemaError

from . import sdk
from .config.artifacts import ExportConfig, ValidateArtifactsConfig
from .config.distributed import LaunchConfig
from .config.improve import ImproveConfig
from .config.workflows import BenchmarkConfig, CurateConfig, ToolSynthConfig


Workflow = BenchmarkConfig | CurateConfig | ExportConfig | ImproveConfig | ToolSynthConfig | ValidateArtifactsConfig


def run_launch(settings: LaunchConfig, path: Path, dry_run: bool, events: bool) -> None:
    from .trainers.launch import load_training_recipe

    try:
        if dry_run:
            load_training_recipe(settings, path)
            typer.echo("Valid launch configuration and training recipe")
            return
        status = sdk.launch(path, events=events)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--config") from exc
    if status:
        raise typer.Exit(code=status)


def run_workflow(settings: Workflow) -> None:
    try:
        if settings.task == "benchmark":
            status = sdk.benchmark(settings)
            if status:
                raise typer.Exit(code=status)
            return
        if settings.task == "export":
            report = sdk.export(settings)
        elif settings.task == "validate-artifacts":
            report = sdk.validate_artifacts(settings)
        elif settings.task == "improve":
            report = sdk.improve(settings)
        elif settings.task == "curate":
            report = sdk.curate(settings)
        else:
            report = sdk.synthesize_tools(settings)
    except (OSError, ValueError, RuntimeError, SchemaError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, sort_keys=True))
