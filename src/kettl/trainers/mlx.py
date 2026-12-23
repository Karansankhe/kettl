import json
import platform
import random
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ..config.schemas import TrainConfig
from ..core import BaseTrainer
from .data import load_training_dataset
from .provenance import fingerprint


def _base_path(config: TrainConfig) -> Path:
    if config.model_revision is None:
        base = Path(config.model).resolve(strict=True)
    else:
        from huggingface_hub import snapshot_download

        base = Path(snapshot_download(repo_id=config.model, revision=config.model_revision,
                                     allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]))
    metadata = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if metadata.get("model_type") not in {"llama", "mistral", "qwen2"} or any(
        metadata.get(key) for key in ("quantization", "quantization_config", "quantization_parameters")
    ):
        raise ValueError("The mlx backend requires an unquantized Llama, Mistral, or Qwen2 text checkpoint.")
    return base


def _prepare_data(config: TrainConfig, work: Path) -> dict:
    dataset = load_training_dataset(config)
    rows = list(dataset)
    fields = ("prompt", "completion")
    if rows and all(all(isinstance(row.get(key), str) and row[key].strip() for key in fields) for row in rows):
        mask_prompt = True
    elif rows and all(isinstance(row.get("text"), str) and row["text"].strip() for row in rows):
        fields, mask_prompt = ("text",), False
    else:
        raise ValueError("MLX SFT requires uniform plain text or prompt–completion records.")
    groups: dict[str, list[dict]] = {}
    for row in rows:
        key = " ".join(row[fields[0]].casefold().split())
        groups.setdefault(key, []).append({field: row[field] for field in fields})
    keys = sorted(groups)
    random.Random(config.seed).shuffle(keys)
    valid, training = [], []
    minimum = max(config.batch_size, len(rows) // 10)
    for key in keys:
        (valid if len(valid) < minimum else training).extend(groups[key])
    if min(len(training), len(valid)) < config.batch_size:
        raise ValueError("MLX needs enough distinct training inputs for one train and one validation batch.")
    paths = {"train": work / "train.jsonl", "valid": work / "valid.jsonl"}
    for split, records in (("train", training), ("valid", valid)):
        with paths[split].open("w", encoding="utf-8", newline="\n") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "mask_prompt": mask_prompt, "train_rows": len(training), "validation_rows": len(valid),
        "prepared_sha256": {split: fingerprint(path) for split, path in paths.items()},
    }


def _runtime_versions(python: str) -> dict[str, str]:
    try:
        result = subprocess.run([
            python, "-I", "-c",
            "import json; from importlib.metadata import version; "
            "print(json.dumps({p: version(p) for p in ['mlx', 'mlx-lm', 'transformers']}))",
        ], check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Install mlx-lm in the Python environment selected by backend_python.") from exc
    return json.loads(result.stdout)


def _run_mlx(python: str, command: list[str]) -> None:
    try:
        subprocess.run([python, "-I", "-m", "mlx_lm", *command], check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"MLX {command[0]} failed with exit code {exc.returncode}.") from exc


class MLXTrainer(BaseTrainer):
    def __init__(self, config: TrainConfig) -> None:
        self.config = config

    def train(self) -> None:
        if sys.platform != "darwin" or platform.machine().lower() != "arm64":
            raise RuntimeError("The mlx backend requires an Apple Silicon Mac.")
        config = self.config
        python = shutil.which(config.backend_python or sys.executable)
        if python is None:
            raise FileNotFoundError("The MLX Python executable was not found.")
        if Path(python).suffix.lower() in {".bat", ".cmd"}:
            raise ValueError("backend_python must point to a Python executable.")
        dependencies = _runtime_versions(python)
        output = Path(config.output_dir)
        base = _base_path(config)
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            metadata = _prepare_data(config, work)
            steps = config.max_steps or config.epochs * (metadata["train_rows"] // config.batch_size)
            adapter = work / "native-adapter"
            fused = work / "fused-model"
            command = [
                "lora", "--model", str(base), "--data", str(work), "--train",
                "--fine-tune-type", "lora", "--batch-size", str(config.batch_size),
                "--iters", str(steps), "--seed", str(config.seed), "--optimizer", "adamw",
                "--learning-rate", str(config.learning_rate), "--adapter-path", str(adapter),
                "--save-every", str(steps), "--max-seq-length", "1024", "--num-layers", "-1",
            ]
            if metadata["mask_prompt"]:
                command.append("--mask-prompt")
            if self.on_device is not None:
                self.on_device("metal")
            _run_mlx(python, command)
            _run_mlx(python, ["fuse", "--model", str(base), "--adapter-path", str(adapter),
                              "--save-path", str(fused)])
            for file in fused.iterdir():
                if not file.is_file() or (output / file.name).exists():
                    raise ValueError(f"Unexpected MLX fusion output: {file.name}")
                shutil.copy2(file, output / file.name)
        metadata.update(optimizer_steps=steps, precision="model_native", dependencies=dependencies)
        (output / "backend-run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
