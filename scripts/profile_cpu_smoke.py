"""Measure wall time and sampled process-tree RSS for the offline CPU smoke tests."""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import psutil


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPEN_STACK_REQUIRE_REAL_BACKENDS": "1"}
    command = [
        sys.executable, "-m", "pytest", "-q", "-r", "s",
        "tests/test_cpu_lifecycle.py", "tests/test_vision_cpu.py",
    ]
    started = time.perf_counter()
    child = subprocess.Popen(command, env=environment, cwd=root, stdout=sys.stderr)
    process = psutil.Process(child.pid)
    peak = 0
    while child.poll() is None:
        rss = 0
        try:
            processes = [process, *process.children(recursive=True)]
        except psutil.Error:
            processes = []
        for worker in processes:
            try:
                rss += worker.memory_info().rss
            except psutil.Error:
                continue
        peak = max(peak, rss)
        time.sleep(0.1)
    print(json.dumps({
        "machine": platform.machine(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpus": psutil.cpu_count(),
        "python": platform.python_version(),
        "wall_seconds": round(time.perf_counter() - started, 2),
        "peak_sampled_rss_mib": round(peak / (1024 * 1024), 1),
        "sample_interval_ms": 100,
        "exit_code": child.returncode,
    }, indent=2))
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
