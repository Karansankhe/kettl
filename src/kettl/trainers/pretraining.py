from ..config.schemas import TrainConfig


def raw_text_dataset(dataset):
    """Keep raw document text so TRL applies causal LM loss to the full sequence."""
    if not len(dataset) or "text" not in dataset.column_names:
        raise ValueError("Pre-training requires a nonempty dataset with a text column.")
    text_only = dataset.select_columns(["text"])
    for batch in text_only.iter(batch_size=4096):
        if any(not isinstance(value, str) or not value.strip() for value in batch["text"]):
            raise ValueError("Pre-training text values must be nonempty strings.")
    return text_only


def initialize_from_scratch(config: TrainConfig):
    """Load architecture and tokenizer files, then initialize fresh model weights."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

    options = {"revision": config.model_revision} if config.model_revision else {}
    architecture = AutoConfig.from_pretrained(config.model, **options)
    tokenizer = AutoTokenizer.from_pretrained(config.model, **options)
    set_seed(config.seed)
    model = AutoModelForCausalLM.from_config(architecture)
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer
