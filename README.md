# kettl

kettl is a Python library and YAML-driven CLI for local text-model
training, inference, evaluation, and synthetic data generation.

[kettl operator playbook](https://github.com/Karansankhe/Open-stack/blob/main/docs/PLAYBOOK.md) covers architecture, configuration, workflows, and recovery.

## Install and try it

Install the built wheel or install from this checkout using Python 3.10 or newer.

```sh
python -m pip install .
kettl --version
kettl init quickstart
cd quickstart
kettl eval -c eval.yaml
kettl train -c train.yaml --dry-run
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
| SFT with LoRA | `kettl train -c train.yaml` |
| Local inference | `kettl infer -c infer.yaml` |
| Synthesis | `kettl synth -c synth.yaml` |
| Evaluation | `kettl eval -c eval.yaml` |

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
`from kettl import load_config`. The previous `mycli` command
continues to work as an alias.

[Text pre-training guide](docs/pretraining.md) covers continuing from a checkpoint or training a randomly initialized model on raw text.

## Colab cookbooks

Run end-to-end Kettl recipes on a free Colab T4 GPU (zero-shot vs. LoRA SFT vs. TF-IDF baseline). See the [Colab cookbooks guide](https://github.com/Karansankhe/kettl/blob/main/colab-cookbooks/README.md) for protocol details and CPU references.

| Cookbook | Task | Dataset |
| --- | --- | --- |
| [Banking77 T4](https://colab.research.google.com/github/Karansankhe/kettl/blob/main/colab-cookbooks/banking77_t4.ipynb) | Route support tickets to 77 intents | `PolyAI/banking77` |
| [IMDb T4](https://colab.research.google.com/github/Karansankhe/kettl/blob/main/colab-cookbooks/imdb_t4.ipynb) | Classify movie review sentiment | `stanfordnlp/imdb` |

## Container

```sh
docker build -t kettl .
docker run --rm kettl --version
```

The image targets Linux CPU workloads and runs as a non-root user. To export recipes or
consume local configs, mount a working directory with permissions for the
container user. See the [release guide](https://github.com/Karansankhe/Open-stack/blob/main/docs/releases.md) for verification.

Licensed under [Apache-2.0](https://github.com/Karansankhe/Open-stack/blob/main/LICENSE).
