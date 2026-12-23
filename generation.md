# Local inference and synthesis

Install from the checkout with `python -m pip install .`, then run
`open-stack-llm infer -c configs/infer.yaml` to print the model continuation,
or `open-stack-llm synth -c configs/synth.yaml` to write a JSONL dataset.

Set `model` to a local Transformers checkpoint folder or a Hugging Face
model ID. An uncached model ID requires a download. The example model is
randomly initialized and intended for smoke tests. Set `device` to `cuda`
when using a CUDA-enabled PyTorch installation. The default is `cpu`.

Set `max_new_tokens` to limit completion length. Use `temperature: 0`
for greedy generation and a positive temperature for sampling.

Synthesis generates `count` prompt-completion rows, which can be used as
training data. The configured `output_file` is relative to the working
directory. A successful run replaces an existing output file.

Both commands accept `--dry-run` for configuration validation.

## Load a saved adapter

Set `model` to a local training output directory containing
`adapter_config.json`. Adapter support is included in the base install.
The base checkpoint recorded in the adapter metadata must be available.
The inference engine uses a saved tokenizer from the adapter directory
when available and falls back to the base tokenizer.


For an interactive session, pass `--interactive` to `infer`. Use
`prompts` in a synthesis config to generate `count` completions per prompt.
See [extended lifecycle workflows](docs/lifecycle.md) for failure
policies and local inference and synthesis options.

See [serving and managed endpoints](docs/serving.md) for vLLM, SGLang,
OpenAI-compatible HTTP inference, and Hugging Face deployment.
