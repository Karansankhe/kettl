import json
from pathlib import Path
from typing import Annotated

import typer
import yaml

from .config import load_config
from .config.patches import PatchCompareConfig, PatchConfig
from .diagnostics import observe

app = typer.Typer(no_args_is_help=True, help="Inspect and apply externally produced weight patches.")
ConfigPath = Annotated[Path, typer.Option("--config", "-c", help="Patch YAML recipe")]


def _safetensors_error():
    try:
        from safetensors import SafetensorError
    except ImportError as exc:
        raise typer.BadParameter('Weight patches require pip install "kettl[generate]".') from exc
    return SafetensorError


def _patch_config(path: Path) -> PatchConfig:
    settings = load_config(path)
    if not isinstance(settings, PatchConfig):
        raise ValueError("Expected a task: patch recipe.")
    return settings


@app.command()
def fingerprint(base: Annotated[Path, typer.Argument(help="Local safetensors checkpoint directory")]) -> None:
    """Print the immutable checkpoint digest for a patch manifest."""
    from .patches.checkpoint import checkpoint_fingerprint

    safetensors_error = _safetensors_error()
    try:
        typer.echo(checkpoint_fingerprint(base))
    except (OSError, ValueError, RuntimeError, safetensors_error) as exc:
        raise typer.BadParameter(str(exc), param_hint="base") from exc


def _run(ctx: typer.Context, path: Path, write: bool) -> None:
    from .patches.workflow import apply_patch, inspect_patch

    safetensors_error = _safetensors_error()
    try:
        with observe("patch apply" if write else "patch inspect", bool(ctx.find_root().obj)):
            config = _patch_config(path)
            report = apply_patch(config) if write else inspect_patch(config)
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
    from .patches.compare import compare_patches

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
            report = compare_patches(settings)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--config") from exc
    typer.echo(json.dumps(report, sort_keys=True, allow_nan=False))
