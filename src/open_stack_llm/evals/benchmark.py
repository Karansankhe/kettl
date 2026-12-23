import os
import shutil
import subprocess

from ..config.workflows import BenchmarkConfig


def benchmark(config: BenchmarkConfig) -> int:
    """Run benchmarks through an installed LM Evaluation Harness."""
    command = os.environ.get("OPEN_STACK_LM_EVAL_EXECUTABLE", "lm-eval")
    executable = shutil.which(command)
    if executable is None:
        raise FileNotFoundError("Install lm-eval with Hugging Face support and put lm-eval on PATH.")
    if os.name == "nt" and executable.lower().endswith((".bat", ".cmd")):
        raise ValueError("Use the native lm-eval executable on Windows.")
    args = [
        executable, "run", "--model", "hf", "--model_args", f"pretrained={config.model}",
        "--tasks", ",".join(config.tasks), "--device", config.device,
        "--batch_size", str(config.batch_size), f"--output_path={config.output_dir}",
    ]
    if config.limit is not None:
        args += ["--limit", str(config.limit)]
    result = subprocess.run(args, check=False)
    return result.returncode if result.returncode >= 0 else 128 - result.returncode
