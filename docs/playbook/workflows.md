# Workflow recipes

[Back to the playbook](../PLAYBOOK.md) ? [Configuration and data contracts](configuration.md)

Commands in this chapter use paths relative to the repository root. Prefix a
recipe command with the installed CLI as shown. Add `--dry-run` for YAML
validation. Real executions have the prerequisites listed in each section.

## 1. Follow data from synthesis to a score

This is a text-model interoperability demo. Install the package first.
A real run may download the tiny checkpoint. Use a fresh training output
directory and keep the evaluation fixture separate from the training rows.

**Generate training rows**

```sh
kettl synth -c configs/synth.yaml --dry-run
kettl synth -c configs/synth.yaml
```

This writes `outputs/synth.jsonl`. For a more meaningful fine-tuning run,
review and curate generated examples before training.

**Train a tiny adapter**

Save this as `configs/playbook-train.yaml`:

```yaml
task: train
model: hf-internal-testing/tiny-random-LlamaForCausalLM
dataset: outputs/synth.jsonl
method: sft
adapter: lora
use_cpu: true
seed: 42
max_records: 10
max_steps: 2
save_steps: 1
output_dir: outputs/playbook-adapter
```

```sh
kettl --events train -c configs/playbook-train.yaml
```

Inspect `outputs/playbook-adapter/run-manifest.json`. A completed run has
`status: completed` and `reload_check: passed` in its JSON manifest. The
directory contains the adapter and tokenizer data emitted by the backend.

**Load the adapter for inference**

Save as `configs/playbook-infer.yaml`:

```yaml
task: infer
model: outputs/playbook-adapter
prompt: "Two plus two equals"
device: cpu
max_input_chars: 200
max_input_tokens: 128
max_new_tokens: 16
temperature: 0.0
```

```sh
kettl infer -c configs/playbook-infer.yaml
```

Add `--interactive` to send independent prompts through the loaded
engine. Type `/exit` or send EOF to stop.

**Evaluate on a separate fixture**

Save as `configs/playbook-eval.yaml`:

```yaml
task: eval
dataset: configs/tiny-model-eval.jsonl
metric: exact_match
max_records: 20
prediction_model:
  model: outputs/playbook-adapter
  device: cpu
  max_new_tokens: 8
```

```sh
kettl eval -c configs/playbook-eval.yaml
```

Evaluation fills the missing `prediction` from each row's prompt and prints
a report containing `metric`, `count`, and `score`. It preserves predictions
already present in the input rows. Random tiny weights can score zero even
when every command works. For a known offline score of `0.5`, run
`kettl eval -c configs/eval.yaml`.

## 2. Choose a training recipe

| Goal | Command | Data and setup |
| --- | --- | --- |
| SFT or LoRA | `kettl train -c configs/train.yaml` | Text or prompt-completion data |
| Preference tuning | `kettl train -c configs/dpo.yaml` | Prompt, chosen, and rejected fields |
| CUDA QLoRA | `kettl train -c configs/qlora.yaml` | CUDA PyTorch, bitsandbytes extra, and compatible GPU |
| Vision-language SFT | `kettl train -c configs/vision-sft.yaml` | Vision extra, image paths, messages, and a compatible full image-text model |
| GRPO | `kettl train -c configs/grpo.yaml` | Plain-text prompts and references for exact-match reward |
| Response distillation | `kettl train -c configs/distill.yaml` | Prompts and teacher checkpoint. The teacher's generated responses become student SFT targets |
| Continued pre-training | `kettl train -c configs/pretrain-continued.yaml` | Raw text corpus and an existing checkpoint |
| Pre-training from scratch | `kettl train -c configs/pretrain-scratch.yaml` | Raw text corpus, architecture config, and tokenizer |
| Bounded training | `kettl --events train -c configs/train-unattended.yaml` | Explicit seed, record limit, optimizer step cap, and checkpoint save frequency |

## 3. Choose an evaluation or data recipe

| Goal | Command | Result |
| --- | --- | --- |
| Score existing predictions | `kettl eval -c configs/eval.yaml` | Exact-match JSON report |
| Generate missing predictions | `kettl eval -c configs/eval-model.yaml` | Score model continuations against references |
| Use a binary local judge | `kettl eval -c configs/judge.yaml` | Pass/fail mean across rows |
| Use named judge criteria | `kettl eval -c configs/judge-criteria.yaml` | Overall mean and per-criterion means |
| Measure judge agreement | `kettl eval -c configs/judge-calibration.yaml` | Agreement against the row's binary human labels for each criterion |
| Run an upstream benchmark | `kettl benchmark -c configs/benchmark.yaml` | LM Evaluation Harness output; example uses a two-example limit |
| Generate tool transcripts | `kettl synth-tools -c configs/synth-tools.yaml` | Multi-turn messages, tool definitions, tool calls, and results |
| Filter and deduplicate transcripts | `kettl curate -c configs/curate.yaml` | Curated JSONL and counts for accepted, rejected, and duplicate rows |

Run tool synthesis before the curation sample, since that config reads
`outputs/tool-conversations.jsonl`. The YAML chooses each local tool and its
arguments. The model writes the replies using the transcript and tool results.

## 4. Serve or connect a model

| Goal | Recipe command | Execution boundary |
| --- | --- | --- |
| One local text continuation | `kettl infer -c configs/infer.yaml` | Transformers on CPU or CUDA |
| vLLM on loopback | `kettl serve -c configs/serve-vllm.yaml` | Starts the installed vLLM executable |
| SGLang on loopback | `kettl serve -c configs/serve-sglang.yaml` | Runs the installed SGLang module |
| Call the example local server | `kettl infer -c configs/infer-endpoint.yaml` | OpenAI-compatible HTTP on loopback |
| Call a hosted provider | `kettl infer -c configs/infer-openai.yaml` | HTTPS with a bearer token read from the environment |
| Validate a managed deployment | `kettl deploy -c configs/deploy-hf.yaml --dry-run` | Local YAML validation only |

Running the deployment recipe without `--dry-run` submits creation of a
protected Hugging Face endpoint and can incur charges. Check hardware,
credentials, and endpoint lifecycle in [Operations](operations.md) and the
[serving guide](../serving.md).
