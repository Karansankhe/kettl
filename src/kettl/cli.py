import json
import os
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer
import yaml

from .config import load_config
from .core import BaseInferenceEngine
from .diagnostics import observe
from .patch_commands import app as patch_app

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)
app.add_typer(patch_app, name="patch")

def _show_version(value: bool) -> None:
    if value:
        typer.echo(version("kettl"))
        raise typer.Exit()

@app.callback()
def main(
    ctx: typer.Context,
    show_version: Annotated[bool, typer.Option("--version", callback=_show_version, is_eager=True)] = False,
    events: Annotated[bool, typer.Option("--events", help="Emit JSON run events on stderr")] = False,
) -> None:
    """Run Open Stack lifecycle commands."""
    ctx.obj = events

@app.command("init")
def init(
    destination: Annotated[Path, typer.Argument(help="Directory for bundled starter recipes")] = Path("quickstart"),
) -> None:
    """Copy example configs and sample data into a working directory."""
    from .quickstart import write_examples

    try:
        count = write_examples(destination)
    except OSError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Wrote {count} starter files to {destination}")

@app.command("train")
@app.command("launch")
@app.command("eval")
@app.command("infer")
@app.command("synth")
@app.command("serve")
@app.command("deploy")
@app.command("benchmark")
@app.command("check")
@app.command("improve")
@app.command("export")
@app.command("validate-artifacts")
@app.command("curate")
@app.command("synth-tools")
def run(
    ctx: typer.Context,
    config: Annotated[Path, typer.Option("--config", "-c", help="YAML configuration")],
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Check YAML without execution")] = False,
    interactive: Annotated[bool, typer.Option("--interactive", help="Read inference prompts interactively")] = False,
) -> None:
    """Run a standalone lifecycle task."""
    with observe(ctx.info_name, bool(ctx.obj)):
        _run_task(ctx.info_name, config, dry_run, interactive, bool(ctx.obj))

@app.command("recover")
def recover_output(ctx: typer.Context, output_dir: Annotated[Path, typer.Argument()]) -> None:
    """Release an abandoned same-host training reservation."""
    from .trainers.recovery import recover

    try:
        with observe("recover", bool(ctx.obj)):
            staging = recover(output_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps({"staging": str(staging) if staging is not None else None}))

def _run_task(command: str, config: Path, dry_run: bool, interactive: bool, events: bool) -> None:
    if interactive and command != "infer":
        raise typer.BadParameter("Interactive mode is available on infer.", param_hint="--interactive")
    try:
        settings = load_config(config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc), param_hint="--config") from exc

    if settings.task != command:
        raise typer.BadParameter(f"Expected task {command}, got {settings.task}")
    if settings.task == "launch":
        from .workflow_commands import run_launch

        run_launch(settings, config, dry_run, events)
        return
    if dry_run:
        typer.echo(f"Valid {settings.task} configuration")
        return
    if settings.task == "check":
        from .evals.gates import check_release

        try:
            report = check_release(settings)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--config") from exc
        typer.echo(json.dumps(report, allow_nan=False))
        raise typer.Exit(code=int(not report["passed"]))
    if settings.task in {"benchmark", "curate", "export", "improve", "synth-tools", "validate-artifacts"}:
        from .workflow_commands import run_workflow

        run_workflow(settings)
        return
    if settings.task in {"serve", "deploy"}:
        from .inference.serving import deploy, serve

        try:
            if settings.task == "deploy":
                typer.echo(json.dumps(deploy(settings), sort_keys=True))
                return
            status = serve(settings)
        except (OSError, ValueError, RuntimeError) as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        if status:
            raise typer.Exit(code=status)
        return
    if settings.task == "train":
        from .trainers.publication import publish_training

        try:
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                raise ValueError("Use kettl launch for distributed training.")
            publish_training(settings)
        except (OSError, ValueError, RuntimeError) as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(f"Saved training output to {settings.output_dir}")
        return
    if settings.task == "eval":
        from jsonschema.exceptions import SchemaError

        from .evals.runner import EvaluationRunner

        try:
            report = EvaluationRunner(settings).evaluate()
        except (OSError, ValueError, RuntimeError, AssertionError, SchemaError) as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(json.dumps(report, sort_keys=True))
        return
    if settings.task in {"infer", "synth"}:
        from .inference.local import TransformersEngine
        from .synth import synthesize_report

        try:
            if settings.task == "infer" and settings.endpoint is not None:
                from .inference.remote import ChatEndpointEngine

                engine = ChatEndpointEngine(settings)
            else:
                engine = TransformersEngine(settings)
            if settings.task == "infer":
                if interactive:
                    _interactive_inference(engine, settings.error_policy == "skip")
                    return
                message = engine.generate(settings.prompt)
            else:
                output, succeeded, failed = synthesize_report(settings, engine)
                message = f"Saved {succeeded} examples to {output}"
                if failed:
                    message += f" ({failed} failed)"
        except (OSError, ValueError, RuntimeError, AssertionError) as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        typer.echo(message)
        return

def _interactive_inference(engine: BaseInferenceEngine, skip_errors: bool) -> None:
    while True:
        try:
            prompt = input("Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if prompt == "/exit":
            return
        if prompt:
            try:
                typer.echo(engine.generate(prompt))
            except (OSError, RuntimeError, ValueError) as exc:
                if not skip_errors:
                    raise
                typer.echo(f"Prompt failed: {exc}", err=True)

if __name__ == "__main__":
    app()
