import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config.schemas import SynthConfig
from .core import BaseInferenceEngine
from .diagnostics import emit
from .limits import WorkLimitExceeded, enforce_limit


def synthesize(config: SynthConfig, engine: BaseInferenceEngine) -> Path:
    return synthesize_report(config, engine)[0]


def synthesize_report(config: SynthConfig, engine: BaseInferenceEngine) -> tuple[Path, int, int]:
    """Publish successful examples atomically and return output and row counts."""
    prompts = config.prompts or [config.prompt]
    enforce_limit("Synthesis record count", len(prompts) * config.count, config.max_records)
    target = Path(config.output_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=target.parent, delete=False,
    )
    staging = Path(temporary.name)
    failed = succeeded = 0
    try:
        with temporary:
            for prompt in prompts:
                assert prompt is not None
                for _ in range(config.count):
                    try:
                        completion = engine.generate(prompt)
                    except WorkLimitExceeded:
                        raise
                    except (OSError, RuntimeError, ValueError) as exc:
                        emit("synthesis_row", "failed", attempt=succeeded + failed + 1,
                             error_type=type(exc).__name__)
                        if config.error_policy == "fail":
                            raise
                        failed += 1
                        continue
                    row = {"prompt": prompt, "completion": completion}
                    temporary.write(json.dumps(row, ensure_ascii=False) + "\n")
                    succeeded += 1
        if not succeeded:
            raise ValueError("All synthesis attempts failed. Output was not published.")
        staging.replace(target)
    finally:
        staging.unlink(missing_ok=True)
    return target, succeeded, failed
