from ..config.schemas import TrainConfig
from ..inference.local import TransformersEngine


def exact_reward(completions, reference, **kwargs) -> list[float]:
    """Score plain-text GRPO completions against dataset reference strings."""
    return [float(text.strip() == target.strip())
            for text, target in zip(completions, reference, strict=True)]


def validate_reference_rows(dataset) -> None:
    if not {"prompt", "reference"} <= set(dataset.column_names):
        raise ValueError("GRPO requires string prompt and reference fields.")
    for row in dataset:
        if not all(isinstance(row[key], str) and row[key].strip() for key in ("prompt", "reference")):
            raise ValueError("GRPO prompt and reference must be nonempty strings.")


def distill_responses(config: TrainConfig, dataset):
    """Label prompt rows with teacher responses for response distillation."""
    if "prompt" not in dataset.column_names:
        raise ValueError("Distillation requires a prompt column.")
    from transformers import set_seed

    set_seed(config.seed)
    teacher = TransformersEngine(config.teacher)

    def label(row):
        prompt = row["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Distillation prompts must be nonempty strings.")
        completion = teacher.generate(prompt)
        if not completion.strip():
            raise ValueError("The teacher generated an empty completion.")
        return {"prompt": prompt, "completion": completion}

    return dataset.map(
        label, remove_columns=dataset.column_names, load_from_cache_file=False,
        desc="Generate teacher responses",
    )


def prepare_vision_dataset(dataset):
    if "images" not in dataset.column_names:
        raise ValueError("Vision SFT requires an images column.")
    try:
        from PIL import Image as PILImage  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install Open Stack with the vision extra for image decoding.") from exc
    from datasets import Image, Sequence

    return dataset.cast_column("images", Sequence(Image()))


def verify_vision_artifact(path) -> None:
    """Load the saved model and processor without performing a text-only probe."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    AutoProcessor.from_pretrained(path, local_files_only=True)
    AutoModelForImageTextToText.from_pretrained(path, local_files_only=True)

