# kettl

[![PyPI](https://img.shields.io/pypi/v/kettl)](https://pypi.org/project/kettl/)
[![Python](https://img.shields.io/pypi/pyversions/kettl)](https://pypi.org/project/kettl/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Karansankhe/kettl/blob/main/LICENSE)
[![CI](https://github.com/Karansankhe/kettl/actions/workflows/cpu-lifecycle.yml/badge.svg)](https://github.com/Karansankhe/kettl/actions/workflows/cpu-lifecycle.yml)

**kettl** is a Python library and YAML-driven CLI for the full local LLM lifecycle—synthesis, curation, pre-training, fine-tuning (LoRA, QLoRA, DPO, GRPO, distillation, vision SFT), evaluation, inference, and serving—wrapped around Hugging Face `transformers`, `trl`, `peft`, and `datasets`.

Start with the [kettl operator playbook](https://github.com/Karansankhe/kettl/blob/main/docs/PLAYBOOK.md) for architecture, configuration, workflows, and recovery.

## Install and quickstart

Requires Python 3.10 or newer.

```sh
python -m pip install kettl==1.0.0rc6   # current release candidate on PyPI
kettl --version
kettl init quickstart
cd quickstart
kettl eval -c eval.yaml
kettl train -c train.yaml --dry-run
```

For builds from this checkout, `python -m pip install .` installs evaluation
and release gates without the local model stack. Add the extra for your workflow.

| Workload | Install from this checkout |
| --- | --- |
| Evaluation on existing predictions and CI release gates | `python -m pip install .` |
| Local inference and generation | `python -m pip install ".[generate]"` |
| Text training and distributed launch | `python -m pip install ".[train]"` |
| Text and vision training | `python -m pip install ".[full]"` |
| CUDA QLoRA | `python -m pip install ".[qlora]"` |

The starter files bundled in the wheel work outside this repository. `eval` scores two local predictions and prints `0.5`; `train --dry-run` validates YAML with no model download.

## Run a workflow

| Task | Command inside `quickstart/` |
| --- | --- |
| SFT with LoRA | `kettl train -c train.yaml` |
| Local inference | `kettl infer -c infer.yaml` |
| Synthetic data generation | `kettl synth -c synth.yaml` |
| Deterministic evaluation | `kettl eval -c eval.yaml` |

Training publishes verified artifacts after a CPU reload check and records a run manifest. Use a fresh output directory for each training run.

## Documentation

- [Install profiles and version matrix](docs/compatibility.md)
- [Kettl features and architecture](docs/KETTL-FEATURES-AND-ARCHITECTURE.md)
- [Operator playbook](https://github.com/Karansankhe/kettl/blob/main/docs/PLAYBOOK.md)
- [Weight patch inspection and application](docs/weight-patches.md)
- [Model recipe catalog](docs/model-recipes.md)
- [Distributed training](docs/distributed-training.md)
- [Text pre-training (continued or from scratch)](https://github.com/Karansankhe/kettl/blob/main/docs/pretraining.md)
- [DPO, QLoRA, and model judging](https://github.com/Karansankhe/kettl/blob/main/advanced.md)
- [Vision training, GRPO, distillation, benchmarks, and curation](https://github.com/Karansankhe/kettl/blob/main/docs/advanced-workflows.md)
- [Extended lifecycle workflows](https://github.com/Karansankhe/kettl/blob/main/docs/lifecycle.md)
- [Serving and managed endpoints](https://github.com/Karansankhe/kettl/blob/main/docs/serving.md)
- [Unattended operation and recovery](https://github.com/Karansankhe/kettl/blob/main/docs/unattended.md)
- [High-level design](https://github.com/Karansankhe/kettl/blob/main/docs/HLD.md) and [low-level design](https://github.com/Karansankhe/kettl/blob/main/docs/LLD.md)
- [Contributing](https://github.com/Karansankhe/kettl/blob/main/CONTRIBUTING.md), [security](https://github.com/Karansankhe/kettl/blob/main/SECURITY.md), and [releases](https://github.com/Karansankhe/kettl/blob/main/docs/releases.md)

Python applications can validate a task config with `from kettl import load_config`. The previous `mycli` command continues to work as an alias.

## Colab cookbooks

Run end-to-end kettl recipes on a free Colab T4 GPU (zero-shot vs. LoRA SFT vs. TF-IDF baseline). See the [Colab cookbooks guide](https://github.com/Karansankhe/kettl/blob/main/colab-cookbooks/README.md) for protocol details and CPU references.

| Cookbook | Task | Dataset |
| --- | --- | --- |
| [Banking77 T4](https://colab.research.google.com/github/Karansankhe/kettl/blob/main/colab-cookbooks/banking77_t4.ipynb) | Route support tickets to 77 intents | `PolyAI/banking77` |
| [IMDb T4](https://colab.research.google.com/github/Karansankhe/kettl/blob/main/colab-cookbooks/imdb_t4.ipynb) | Classify movie review sentiment | `stanfordnlp/imdb` |

## Container

```sh
docker build -t kettl .
docker run --rm kettl --version
```

The image targets Linux CPU workloads and runs as a non-root user. Mount a writable working directory to export recipes or consume local configs. See the [release guide](https://github.com/Karansankhe/kettl/blob/main/docs/releases.md) for verification.

Licensed under [Apache-2.0](https://github.com/Karansankhe/kettl/blob/main/LICENSE).
