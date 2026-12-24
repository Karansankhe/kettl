# Open Stack LLM operator playbook

Open Stack is a standalone Python library and YAML-driven CLI for taking a
model or dataset through synthesis, curation, training, evaluation, inference,
and optional serving. The base install handles deterministic evaluation
and release gates. Local generation, training, vision, and CUDA QLoRA
use extras. Benchmarking, optimized serving,
and managed endpoints use their respective upstream tools or services.

## Who should use this

| If you want to... | Start here |
| --- | --- |
| Install the package and run a small offline demo | [Get started below](#get-started) |
| Understand the code, runtime boundaries, and artifact handoffs | [Architecture and data flow](playbook/architecture.md) |
| Run text or vision training, score predictions, and generate data | [Workflow recipes](playbook/workflows.md) |
| Pick a model-specific recipe for CPU, CUDA, or Apple Silicon | [Model recipe catalog](model-recipes.md) |
| Write your own YAML or understand dataset and output formats | [Configuration and data contracts](playbook/configuration.md) |
| Serve a model, recover a failed training run, or validate a release | [Operations and troubleshooting](playbook/operations.md) |

## Get started

From this repository, in an activated Python 3.10+ environment:

```sh
python -m pip install .
kettl --version
kettl init quickstart
cd quickstart
kettl eval -c eval.yaml
kettl train -c train.yaml --dry-run
```

An installed wheel includes the same starter files. Install the wheel from
its file path and run the same commands from any working directory. Use a
fresh quickstart destination if one already contains starter files.

The evaluation reads two bundled predictions and prints a JSON score of
`0.5`. The train dry run validates YAML. Both steps run without model
weights or API credentials. Real train, synth, and infer commands may need
to download the tiny example checkpoint the first time. Its random weights
are useful for testing the handoff between components. Expect meaningless
or low-quality prose from it.

Return to the repository root with `cd ..` before using paths under
`configs/` in the rest of the playbook.

## Physical deployment and runtime requirements

| Runtime | Required setup | Typical workloads |
| --- | --- | --- |
| Base install | Python 3.10+ | Evaluation of existing predictions, release gates, and curation |
| Generation and training extras | `python -m pip install ".[generate]"` or `python -m pip install ".[train]"` | Local model generation or text training with PyTorch |
| Vision extra | `python -m pip install ".[vision]"` from the checkout and a compatible image-text model | Full-model vision-language SFT |
| QLoRA extra | `python -m pip install ".[qlora]"`, CUDA PyTorch, and a supported CUDA GPU | 4-bit adapter training |
| LM Evaluation Harness | A compatible `lm-eval` executable with its Hugging Face backend | Standard benchmark tasks |
| vLLM or SGLang | An independently installed engine and its supported device environment | Optimized HTTP chat inference on the local host |
| Hosted API | Compatible Chat Completions URL and a token when required | Remote generation from the inference CLI |
| Hugging Face managed endpoint | Accessible Hub model, authenticated account, available hardware, and billing authorization | Request creation of a protected endpoint |

## How to verify a workflow

1. Run the relevant command with `--dry-run` for a configuration-only check.
2. Check inputs, expected outputs, and any device or cloud requirements in the recipe table.
3. Run with a fresh training output directory. Keep a held-out evaluation set.
4. Inspect the output type before passing it to the next step. SFT data,
   preference data, benchmark reports, and prediction datasets serve
   different purposes.
5. Run `kettl --events <command> -c <file>` when you need structured
   stderr diagnostics. See [Operations](playbook/operations.md) for recovery.

The local CPU lifecycle covers synthesis, LoRA training, checkpoint
interruption and resume, artifact reload, generation, and evaluation.
There are also real tiny-model CPU checks for GRPO, response distillation,
and vision SFT. Provider-facing validation and dry runs have a different
purpose. Use the published [release guide](releases.md) to reproduce the
package checks, and qualify your target hardware before an unattended rollout.
