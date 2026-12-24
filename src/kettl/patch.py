"""Public interface for externally supplied model weight patches."""

from pathlib import Path
from typing import Any

from .config.patches import PatchCompareConfig, PatchConfig
from .sdk import _settings

__all__ = ["apply", "compare", "fingerprint", "inspect"]


def fingerprint(base: str | Path) -> str:
    """Return the checkpoint digest used in a patch manifest."""
    from .patches.checkpoint import checkpoint_fingerprint

    return checkpoint_fingerprint(base)


def inspect(config: PatchConfig | str | Path) -> dict[str, Any]:
    """Validate a patch and return its per-tensor changes."""
    from .patches.workflow import inspect_patch

    return inspect_patch(_settings(config, PatchConfig))


def apply(config: PatchConfig | str | Path) -> dict[str, Any]:
    """Publish a patched checkpoint in a fresh output directory."""
    from .patches.workflow import apply_patch

    return apply_patch(_settings(config, PatchConfig))


def compare(config: PatchCompareConfig | str | Path) -> dict[str, Any]:
    """Compare patch, LoRA, and optional prompt attempts under one gate."""
    from .patches.compare import compare_patches

    return compare_patches(_settings(config, PatchCompareConfig))
