from pathlib import Path

from ..config.schemas import TrainConfig
from ..limits import enforce_limit


def load_training_dataset(config: TrainConfig):
    try:
        import datasets
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Training requires the Hugging Face datasets package.") from exc

    cache_path = str(getattr(getattr(datasets, "config", None), "HF_DATASETS_CACHE", ""))
    options = {}
    if "{" in cache_path or "}" in cache_path:
        # Datasets interprets braces in cached paths as format fields on repeated maps.
        options["keep_in_memory"] = True
    path = Path(config.dataset)
    if path.suffix.lower() in {".json", ".jsonl"} or (
        config.method == "pretrain" and path.suffix.lower() == ".txt"
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Training dataset not found: {path}")
        loader = "text" if path.suffix.lower() == ".txt" else "json"
        dataset = load_dataset(loader, data_files=str(path), split="train", **options)
    else:
        if config.dataset_revision:
            options["revision"] = config.dataset_revision
        if config.dataset_subset:
            options["name"] = config.dataset_subset
        dataset = load_dataset(config.dataset, split=config.dataset_split, **options)
    if config.max_records is not None:
        enforce_limit("Training record count", len(dataset), config.max_records)
    return dataset
