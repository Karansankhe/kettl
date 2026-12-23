import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

from ..artifacts.files import publish_bundle
from ..config.patches import PatchConfig, PatchManifest
from ..trainers.provenance import fingerprint
from .checkpoint import Checkpoint, read_checkpoint


def _patch(path: str) -> tuple[PatchManifest, Path]:
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("The patch must be a directory with manifest.json and tensors.safetensors.")
    manifest = PatchManifest.model_validate_json((root / "manifest.json").read_bytes())
    return manifest, root / "tensors.safetensors"


def _measure_difference(name: str, before, value, after) -> tuple[int, float]:
    import torch

    chunk_size = 1_048_576
    changed, maximum = 0, 0.0
    chunks = (weights.reshape(-1).split(chunk_size) for weights in (before, value, after))
    for base_chunk, patch_chunk, result_chunk in zip(*chunks, strict=True):
        if not torch.isfinite(base_chunk).all() or not torch.isfinite(patch_chunk).all():
            raise ValueError(f"Patch tensor {name!r} or its base contains nonfinite values.")
        if not torch.isfinite(result_chunk).all():
            raise ValueError(f"Patch tensor {name!r} would produce nonfinite weights.")
        changed += torch.count_nonzero(result_chunk != base_chunk).item()
        maximum = max(maximum, (result_chunk.double() - base_chunk.double()).abs().max().item())
    if not math.isfinite(maximum):
        raise ValueError(f"Patch tensor {name!r} has a change outside the reportable range.")
    return changed, maximum


def _rewrite_shard(path: Path, names: list[str], payload, operation: str, destination: Path | None) -> list[dict]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    changes = []
    with safe_open(str(path), framework="pt", device="cpu") as source:
        output = {name: source.get_tensor(name) for name in source.keys()} if destination else None
        for name in sorted(names):
            before = source.get_tensor(name) if output is None else output[name]
            value = payload.get_tensor(name)
            if before.shape != value.shape or before.dtype != value.dtype:
                raise ValueError(f"Patch tensor {name!r} does not match the base shape or dtype.")
            float_types = {torch.float16, torch.bfloat16, torch.float32, torch.float64}
            if before.dtype not in float_types or not value.numel():
                raise ValueError(f"Patch tensor {name!r} must be a nonempty floating-point tensor.")
            after = before + value if operation == "add" else value
            changed, max_delta = _measure_difference(name, before, value, after)
            changes.append({
                "name": name, "shard": path.name, "shape": list(before.shape), "dtype": str(before.dtype),
                "elements": before.numel(), "changed_elements": changed,
                "max_absolute_change": max_delta,
            })
            if output is not None:
                output[name] = after
        if output is not None:
            save_file(output, str(destination), metadata=source.metadata())
    return changes


def _run(checkpoint: Checkpoint, manifest: PatchManifest, payload: Path,
         staging_parent: Path | None = None) -> dict:
    from safetensors import safe_open

    if checkpoint.fingerprint() != manifest.base_sha256:
        raise ValueError("Base checkpoint digest does not match the patch manifest.")
    if fingerprint(payload) != manifest.tensors_sha256:
        raise ValueError("Patch tensor payload digest does not match the patch manifest.")
    changes = []
    groups: dict[str, list[str]] = defaultdict(list)
    with safe_open(str(payload), framework="pt", device="cpu") as patch:
        names = patch.keys()
        if not names:
            raise ValueError("The patch tensor payload is empty.")
        for name in names:
            if name not in checkpoint.tensors:
                raise ValueError(f"Patch tensor {name!r} is absent from the base checkpoint.")
            groups[checkpoint.tensors[name]].append(name)
        for shard, names in sorted(groups.items()):
            source = checkpoint.root / shard
            temporary = staging_parent / (shard + ".patched") if staging_parent is not None else None
            changes.extend(_rewrite_shard(source, names, patch, manifest.operation, temporary))
            if temporary is not None:
                temporary.replace(source)
    if fingerprint(payload) != manifest.tensors_sha256:
        raise ValueError("The patch payload changed during processing.")
    return {
        **manifest.model_dump(mode="json"), "tensor_count": len(changes),
        "changed_elements": sum(row["changed_elements"] for row in changes), "tensors": changes,
    }


def inspect_patch(config: PatchConfig) -> dict:
    manifest, payload = _patch(config.patch)
    checkpoint = read_checkpoint(config.base)
    report = _run(checkpoint, manifest, payload)
    if read_checkpoint(checkpoint.root).fingerprint() != manifest.base_sha256:
        raise ValueError("The base checkpoint changed during inspection.")
    return report


def apply_patch(config: PatchConfig) -> dict:
    if config.output_dir is None:
        raise ValueError("patch apply requires output_dir.")
    base = read_checkpoint(config.base)
    manifest, payload = _patch(config.patch)
    output = Path(config.output_dir).resolve()
    if output.is_relative_to(base.root) or output.is_relative_to(payload.parent):
        raise ValueError("Choose an output directory outside both source directories.")
    if base.fingerprint() != manifest.base_sha256:
        raise ValueError("Base checkpoint digest does not match the patch manifest.")
    if fingerprint(payload) != manifest.tensors_sha256:
        raise ValueError("Patch tensor payload digest does not match the patch manifest.")
    with publish_bundle(config.output_dir) as staging:
        for file in base.files:
            destination = staging / file.relative_to(base.root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, destination)
        staged_payload = staging.parent / "tensors.safetensors"
        shutil.copy2(payload, staged_payload)
        report = _run(read_checkpoint(staging), manifest, staged_payload, staging.parent)
        report["output_sha256"] = read_checkpoint(staging).fingerprint()
        (staging / "weight-patch.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    return {**report, "output_dir": str(output)}
