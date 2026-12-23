# Open Stack LLM

Open Stack is a Python library and YAML-driven CLI for local text-model
training, inference, evaluation, and synthetic data generation.

[Open Stack operator playbook](https://github.com/Karansankhe/Open-stack/blob/main/docs/PLAYBOOK.md) covers architecture, configuration, workflows, and recovery.

## Install and try it

Install the built wheel or install from this checkout using Python 3.10 or newer.

```sh
python -m pip install .
open-stack-llm --version
open-stack-llm init quickstart
cd quickstart
open-stack-llm eval -c eval.yaml
open-stack-llm train -c train.yaml --dry-run
```

If you have a wheel, pass its path to `python -m pip install` in place of
`.`. The installed wheel includes the starter files, so the quickstart can
run outside this repository. Its evaluation scores two local predictions
and prints a score of 0.5. The training dry run requires no model download.

Training, generation, and judge backends are included in the standard
install. For QLoRA, install `python -m pip install ".[qlora]"` from the
checkout and supply a compatible CUDA-enabled environment.

## Run a workflow

| Task | Command inside the quickstart directory |
| --- | --- |
| SFT with LoRA | `open-stack-llm train -c train.yaml` |
| Local inference | `open-stack-llm infer -c infer.yaml` |
| Synthesis | `open-stack-llm synth -c synth.yaml` |
| Evaluation | `open-stack-llm eval -c eval.yaml` |

The tiny model in the starter recipes is for interoperability checks.
Model commands may download weights on their first run. Choose a fresh
training output directory for each run. Training publishes the artifact
after a CPU reload check and records a run manifest.

- [DPO, QLoRA, and model judging](https://github.com/Karansankhe/Open-stack/blob/main/advanced.md)
- [Vision training, GRPO, distillation, benchmarks, and curation](https://github.com/Karansankhe/Open-stack/blob/main/docs/advanced-workflows.md)
- [Extended lifecycle workflows](https://github.com/Karansankhe/Open-stack/blob/main/docs/lifecycle.md)
- [Serving and managed endpoints](https://github.com/Karansankhe/Open-stack/blob/main/docs/serving.md)
- [Unattended operation and recovery](https://github.com/Karansankhe/Open-stack/blob/main/docs/unattended.md)
- [High-level design](https://github.com/Karansankhe/Open-stack/blob/main/docs/HLD.md) and [low-level design](https://github.com/Karansankhe/Open-stack/blob/main/docs/LLD.md)
- [Contributing](https://github.com/Karansankhe/Open-stack/blob/main/CONTRIBUTING.md), [security](https://github.com/Karansankhe/Open-stack/blob/main/SECURITY.md), and [releases](https://github.com/Karansankhe/Open-stack/blob/main/docs/releases.md)

Python applications can validate a task config with
`from open_stack_llm import load_config`. The previous `mycli` command
continues to work as an alias.

## Container

```sh
docker build -t open-stack-llm .
docker run --rm open-stack-llm --version
```

The image targets Linux CPU workloads and runs as a non-root user. To export recipes or
consume local configs, mount a working directory with permissions for the
container user. See the [release guide](https://github.com/Karansankhe/Open-stack/blob/main/docs/releases.md) for verification.

Licensed under [Apache-2.0](https://github.com/Karansankhe/Open-stack/blob/main/LICENSE).
