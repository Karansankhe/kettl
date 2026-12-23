from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock


@contextmanager
def publish_bundle(path: str) -> Iterator[Path]:
    target = Path(path).absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target.with_name(f".{target.name}.lock")), timeout=0):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Choose a fresh output_dir: {target}")
        with TemporaryDirectory(dir=target.parent, prefix=f".{target.name}.") as staging:
            bundle = Path(staging) / "bundle"
            bundle.mkdir()
            yield bundle
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Choose a fresh output_dir: {target}")
            bundle.rename(target)
