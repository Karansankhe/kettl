import json
from pathlib import Path
from typing import Annotated

import typer
import yaml

from . import patch
from .config import load_config
from .config.patches import PatchCompareConfig
from .diagnostics import observe

app = typer.Typer(no_args_is_help=True, help="Inspect and apply externally produced weight patches.")
ConfigPath = Annotated[Path, typer.Option("--config", "-c", help="Patch YAML recipe")]


def _safetensors_error():
    try:
        from safetensors import SafetensorError
    except ImportError as exc:
        raise typer.BadParameter('Weight patches require pip install "kettl[generate]".') from exc
    return SafetensorError


@app.command()
def fingerprint(base: Annotated[Path, typer.Argument(help="Local safetensors checkpoint directory")]) -> None:
    """Print the immutable checkpoint digest for a patch manifest."""
    safetensors_error = _safetensors_error()
    try:
        typer.echo(patch.fingerprint(base))
    except (OSError, ValueError, RuntimeError, safetensors_error) as exc:
        raise typer.BadParameter(str(exc), param_hint="base") from exc


def _run(ctx: typer.Context, path: Path, write: bool) -> None:
    safetensors_error = _safetensors_error()
    try:
        with observe("patch apply" if write else "patch inspect", bool(ctx.find_root().obj)):
            report = patch.apply(path) if write else patch.inspect(path)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError, safetensors_error) as exc:
        raise typer.BadParameter(str(exc), param_hint="--config") from exc
    typer.echo(json.dumps(report, sort_keys=True, allow_nan=False))


@app.command()
def inspect(ctx: typer.Context, config: ConfigPath) -> None:
    """Validate a patch and report its weight changes without writing a model."""
    _run(ctx, config, write=False)


@app.command()
def apply(ctx: typer.Context, config: ConfigPath, dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Publish a new checkpoint or inspect it in dry-run mode."""
    _run(ctx, config, write=not dry_run)


@app.command()
def compare(ctx: typer.Context, config: ConfigPath, dry_run: bool = typer.Option(False, "--dry-run")) -> None:
    """Compare served weight edits and LoRA against a shared release policy."""
    from .config.gates import CheckConfig

    try:
        settings = load_config(config)
        if not isinstance(settings, PatchCompareConfig):
            raise ValueError("Expected a task: compare-patches recipe.")
        if dry_run:
            policy = load_config(settings.gate)
            if not isinstance(policy, CheckConfig) or policy.baseline is None:
                raise ValueError("The comparison gate must be a task: check recipe with a baseline report.")
            typer.echo("Valid patch comparison and release gate configuration")
            return
        with observe("patch compare", bool(ctx.find_root().obj)):
            report = patch.compare(settings)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--config") from exc
    typer.echo(json.dumps(report, sort_keys=True, allow_nan=False))
