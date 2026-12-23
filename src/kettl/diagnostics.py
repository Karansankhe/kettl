import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4

_run: ContextVar[tuple[str, str] | None] = ContextVar("open_stack_run", default=None)


def run_id() -> str:
    current = _run.get()
    return current[0] if current else uuid4().hex


def emit(stage: str, outcome: str, **fields) -> None:
    current = _run.get()
    if current is not None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": current[0], "task": current[1], "stage": stage,
            "outcome": outcome, **fields,
        }
        print(json.dumps(event, sort_keys=True), file=sys.stderr, flush=True)


@contextmanager
def stage(name: str):
    started = perf_counter()
    try:
        yield
    except BaseException as exc:
        emit(name, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
             duration_ms=round((perf_counter() - started) * 1000, 3),
             error_type=type(exc).__name__)
        raise
    else:
        emit(name, "completed", duration_ms=round((perf_counter() - started) * 1000, 3))


@contextmanager
def observe(task: str, enabled: bool):
    token = _run.set((uuid4().hex, task) if enabled else None)
    try:
        with stage("run"):
            yield
    finally:
        _run.reset(token)
