"""Verify the installed CLI and backend from outside the checkout."""
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    suffix = ".exe" if os.name == "nt" else ""
    scripts = Path(sysconfig.get_path("scripts"))
    cli = scripts / f"open-stack-llm{suffix}"
    alias = scripts / f"mycli{suffix}"
    with TemporaryDirectory(prefix="open-stack-wheel-") as directory:
        root = Path(directory)
        subprocess.run([cli, "--version"], cwd=root, check=True)
        subprocess.run([cli, "init", "quickstart"], cwd=root, check=True)
        quickstart = root / "quickstart"
        for command in (cli, alias):
            subprocess.run(
                [command, "train", "-c", "train.yaml", "--dry-run"], cwd=quickstart, check=True,
            )
        result = subprocess.run(
            [cli, "eval", "-c", "eval.yaml"], cwd=quickstart,
            check=True, capture_output=True, text=True,
        )
        if json.loads(result.stdout) != {"count": 2, "metric": "exact_match", "score": 0.5}:
            raise RuntimeError(f"Unexpected bundled evaluation result: {result.stdout}")
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-o", "pythonpath=",
             str(ROOT / "tests" / "test_cpu_lifecycle.py")],
            cwd=root, env={**os.environ, "OPEN_STACK_REQUIRE_REAL_BACKENDS": "1"}, check=True,
        )


if __name__ == "__main__":
    main()
