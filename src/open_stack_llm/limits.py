class WorkLimitExceeded(ValueError):
    """A hard policy limit that row-level failure handling must propagate."""


def enforce_limit(name: str, actual: int, limit: int | None) -> None:
    if limit is not None and actual > limit:
        raise WorkLimitExceeded(f"{name} exceeds its configured limit of {limit}.")
