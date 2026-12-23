# Advanced standalone workflows

All examples run through Open Stack's CLI. Use `--dry-run` to validate YAML
without loading model weights, opening data, or invoking an external benchmark.

## Training

| Workflow | Example | Dataset |
| --- | --- | --- |
| Vision-language full-model SFT | `open-stack-llm train -c configs/vision-sft.yaml` | JSONL with `images` paths and conversational `messages` |
| GRPO | `open-stack-llm train -c configs/grpo.yaml` | JSONL with nonempty string `prompt` and `reference` fields |
| Response distillation | `open-stack-llm train -c configs/distill.yaml` | JSONL with a nonempty string `prompt` field |

For vision training, install from the checkout with
`python -m pip install ".[vision]"`. Use a compatible Transformers
image-text model and processor. Image paths are relative to the working
directory. The publisher reloads the saved model and processor for a
vision artifact. It uses a generation probe for text artifacts.

GRPO uses TRL and a binary, whitespace-trimmed exact-match reward. Use
reference answers and a reward that suit the task. The bundled random
model exists for smoke checks. Distillation generates teacher responses
through Transformers and uses them as completion targets for TRL SFT.
It transfers generated responses, without computing logit-level losses.

## Benchmarks and judge agreement

Use LM Evaluation Harness with its Hugging Face backend installed. Put
`lm-eval` on PATH or set `OPEN_STACK_LM_EVAL_EXECUTABLE` to the executable
in its own environment. Then run:

```sh
open-stack-llm benchmark -c configs/benchmark.yaml
open-stack-llm eval -c configs/judge-calibration.yaml
```

The benchmark wrapper forwards model, task names, device, batch size, and
optional sample limit to LM Evaluation Harness. A real benchmark may
download task data and model weights. Remove the example's sample limit
for a full benchmark. See the [Harness CLI reference](https://lm-evaluation-harness.readthedocs.io/running_evals/cli_reference/).

Set `calibrate: true` to report per-criterion agreement with binary
`human_labels` from a labeled JSONL dataset. For a single rubric, use
`{"human_labels":{"rubric":1}}`. The report gives the fraction of
successfully scored rows where each judge verdict matches its label.
The sample labels illustrate the format. Use a representative held-out,
human-labeled set to assess judge quality.

## Tool-use data and curation

```sh
open-stack-llm synth-tools -c configs/synth-tools.yaml
open-stack-llm curate -c configs/curate.yaml
```

Each scripted conversation has at least two turns. Each turn executes
the declared local `add` or `uppercase` tool, then generates an assistant
reply conditioned on the transcript. Output contains tool definitions,
calls, results, and replies. The model writes replies while the recipe
selects tools and arguments. Use a training tokenizer with an appropriate
tool-use chat template when consuming this data.

Curation writes accepted JSONL objects to a separate file. It can enforce
required fields and an optional JSON Schema, and deduplicate exact
records regardless of object key order. The report includes accepted,
rejected, and duplicate counts. If every row is rejected, the existing
output is preserved.
