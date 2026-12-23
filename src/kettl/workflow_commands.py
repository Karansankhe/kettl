import json

import typer
from jsonschema.exceptions import SchemaError

from .config.artifacts import ExportConfig, ValidateArtifactsConfig
from .config.improve import ImproveConfig
from .config.workflows import BenchmarkConfig, CurateConfig, ToolSynthConfig


Workflow = BenchmarkConfig | CurateConfig | ExportConfig | ImproveConfig | ToolSynthConfig | ValidateArtifactsConfig


def run_workflow(settings: Workflow) -> None:
    try:
        if settings.task == "benchmark":
            from .evals.benchmark import benchmark

            status = benchmark(settings)
            if status:
                raise typer.Exit(code=status)
            return
        if settings.task == "export":
            from .artifacts.export import export_artifact

            report = export_artifact(settings)
        elif settings.task == "validate-artifacts":
            from .artifacts.validate import validate_artifacts

            report = validate_artifacts(settings)
        elif settings.task == "improve":
            from .evals.improve import improve

            report = improve(settings)
        elif settings.task == "curate":
            from .data_workflows import curate

            report = curate(settings)
        else:
            from .data_workflows import synthesize_tools
            from .inference.local import TransformersEngine

            report = synthesize_tools(settings, TransformersEngine(settings))
    except (OSError, ValueError, RuntimeError, SchemaError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(report, sort_keys=True))
