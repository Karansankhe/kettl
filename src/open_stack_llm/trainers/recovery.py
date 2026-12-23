import json
import os
import re
import socket
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import psutil
from filelock import FileLock, Timeout


def read_object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return data


def write_manifest(directory: Path, manifest: dict) -> None:
    pending = directory / ".run-manifest.tmp"
    pending.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(directory / "run-manifest.json")


def _paths(target: Path) -> tuple[Path, FileLock]:
    lock = target.with_name(f".{target.name}.publish-lock")
    return lock, FileLock(str(lock.with_suffix(".publish-guard")), timeout=5)


@contextmanager
def _guard(guard: FileLock):
    try:
        with guard:
            yield
    except Timeout as exc:
        raise RuntimeError("Another process is updating this training reservation.") from exc


@contextmanager
def reserve(target: Path, run_id: str):
    lock, guard = _paths(target)
    owner_file = lock / "owner.json"
    with _guard(guard):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Training output already exists. Choose a new output_dir: {target}")
        try:
            lock.mkdir()
        except FileExistsError as exc:
            raise FileExistsError(f"Training output is reserved: {target}") from exc
        try:
            owner_file.write_text(json.dumps({
                "pid": os.getpid(), "process_started": psutil.Process().create_time(),
                "host": socket.gethostname(), "run_id": run_id,
            }), encoding="utf-8")
        except BaseException:
            owner_file.unlink(missing_ok=True)
            lock.rmdir()
            raise
    try:
        yield
    finally:
        with _guard(guard):
            if owner_file.is_file() and read_object(owner_file).get("run_id") == run_id:
                owner_file.unlink()
                lock.rmdir()


def recover(target: Path) -> Path | None:
    """Release a reservation only after proving its same-host owner has exited."""
    target = target.absolute()
    lock, guard = _paths(target)
    if not target.parent.is_dir():
        raise FileNotFoundError(f"No training reservation for {target}.")
    with _guard(guard):
        owner_path = lock / "owner.json"
        if lock.is_symlink() or owner_path.is_symlink() or not owner_path.is_file():
            raise ValueError("No verifiable reservation owner. Inspect the reservation manually.")
        owner = read_object(owner_path)
        if owner.get("host") != socket.gethostname():
            raise ValueError("Recover the reservation on the host that created it.")
        pid, started, run_id = owner.get("pid"), owner.get("process_started"), owner.get("run_id")
        if (type(pid) is not int or pid <= 0 or not isinstance(started, (int, float))
                or not isinstance(run_id, str) or not re.fullmatch(r"[0-9a-f]{32}", run_id)):
            raise ValueError("Reservation owner metadata is invalid.")
        try:
            if psutil.Process(pid).create_time() == started:
                raise RuntimeError("The reservation owner is still running.")
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied as exc:
            raise ValueError("Cannot verify whether the reservation owner exited.") from exc

        prefix = f".{target.name}.{run_id}."
        candidates = [
            child for child in target.parent.iterdir()
            if child.name.startswith(prefix) and child.is_dir() and not child.is_symlink()
        ]
        if len(candidates) > 1:
            raise ValueError("Multiple staging directories match this run. Inspect them manually.")
        staging = candidates[0] if candidates else None
        if staging is not None:
            path = staging / "run-manifest.json"
            if path.is_file() and not path.is_symlink():
                manifest = read_object(path)
                if manifest.get("run_id") != run_id:
                    raise ValueError("Staging manifest does not match the reservation.")
                manifest.update(status="interrupted", finished_at=datetime.now(timezone.utc).isoformat())
                manifest.pop("reload_check", None)
                write_manifest(staging, manifest)
        owner_path.unlink()
        lock.rmdir()
        return staging


def validate_resume(source: Path, manifest: dict) -> tuple[int, str]:
    """Accept a complete single-process checkpoint from a compatible staged run."""
    match = re.fullmatch(r"checkpoint-(\d+)", source.name)
    if match is None or not source.is_dir() or source.is_symlink():
        raise ValueError("resume_from must point to a checkpoint-N directory.")
    required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth")
    if not all((source / name).is_file() and not (source / name).is_symlink() for name in required):
        raise ValueError("Checkpoint is missing trainer, optimizer, scheduler, or RNG state.")
    if not any(
        (source / name).is_file() and not (source / name).is_symlink()
        for name in ("model.safetensors", "model.safetensors.index.json", "adapter_model.safetensors")
    ):
        raise ValueError("Checkpoint does not contain supported model or adapter weights.")
    step = int(match.group(1))
    state = read_object(source / "trainer_state.json")
    if step <= 0 or state.get("global_step") != step:
        raise ValueError("Checkpoint step does not match trainer state.")
    if step >= state.get("max_steps", step):
        raise ValueError("Checkpoint is already at the end of its training schedule.")
    previous = read_object(source.parent / "run-manifest.json")
    if previous.get("status") not in {"failed", "interrupted"} or previous.get("schema_version") != 2:
        raise ValueError("Resume requires a failed or interrupted run with a version 2 manifest.")
    for key in ("compatibility", "dependencies", "python", "dataset_sha256", "requested_device", "local_model_digests"):
        if previous.get(key) != manifest[key]:
            raise ValueError(f"Checkpoint is incompatible with this run ({key}).")
    device = previous.get("device")
    if not isinstance(device, str) or not device:
        raise ValueError("Checkpoint run did not record its effective device.")
    return step, device
