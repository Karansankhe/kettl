# Training backends

Use the same `kettl train -c recipe.yaml` command across backends.
Kettl pins Hub revisions, fingerprints local training inputs, records
backend and package provenance, and reloads the staged model before
publishing. Evaluate successful artifacts with the same `kettl infer`,
`kettl eval`, and `kettl check` workflows.

| Backend | Supported scope | Output |
| --- | --- | --- |
| `trl` (default) | Existing SFT, DPO, GRPO, distillation, pre-training, and vision workflows | Transformers checkpoint or PEFT adapter |
| `unsloth` | Text LoRA SFT with CUDA and `precision: fp16` | PEFT adapter |
| `mlx` | Text LoRA SFT on Apple Silicon with an unquantized Llama, Mistral, or Qwen2 base | Fused Transformers checkpoint |

Use a dedicated environment when installing an optional backend. For
Unsloth, select a build compatible with Kettl's current Torch, Transformers,
PEFT, and TRL versions. MLX can run from a separate environment. Install
`mlx-lm` there and set `backend_python` to that environment's Python.
This lets MLX use its own Transformers version while Kettl keeps its
existing dependency constraints.

```sh
kettl train -c configs/train-unsloth.yaml
kettl train -c configs/train-mlx.yaml
```

MLX uses the base model's native precision. Omit `precision`, `use_cpu`,
and `save_steps` in MLX recipes. It takes a seeded validation subset from
training data, grouping duplicate input text so it stays on one side of the
split. Keep your release holdout separate. MLX applies the model's chat
template and masks the prompt for prompt–completion examples. It records
the prepared split hashes, runtime versions, and actual step budget in
`backend-run.json`.
When `max_steps` is omitted, the step budget is the number of complete
training batches per epoch times `epochs`.

Backend changes can affect tokenization, optimizer behavior, and results.
Use the same held-out recipe and gate for comparisons. Checkpoint resume
currently requires TRL. The PEFT-to-GGUF `kettl export` recipe accepts the
Unsloth adapter. MLX publishes a fused checkpoint for Transformers inference
and evaluation.

## Third-party backends

An installed distribution registers a descriptor object under the
`kettl.training_backends` entry-point group.

```toml
[project.entry-points."kettl.training_backends"]
my_backend = "my_package.backend:BACKEND"
```

Export `BACKEND = TrainingBackend(MyTrainer, dependencies=("my-runtime",))`
from that module using `kettl.trainers.backends.TrainingBackend`.
`MyTrainer` subclasses `kettl.core.BaseTrainer` and takes the resolved
`TrainConfig` in its constructor. It reads the pinned input revisions,
honors the recipe's limits and seed, calls `self.on_device(device_name)`
before training, and writes the final checkpoint only to `config.output_dir`.
Raise an error for unsupported recipe options. If LoRA is fused into a
full model, declare `fuses_adapter=True`. Kettl checks the artifact type and
reloads it before publication.

Use `backend: my_backend` to select the installed plugin. A dry run
validates the YAML without importing the plugin or requiring its hardware.
The selected entry point executes local Python code, so install backends
from publishers you trust.
