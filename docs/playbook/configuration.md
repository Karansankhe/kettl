# Configuration and data contracts

[Back to the playbook](../PLAYBOOK.md) ? [Workflow recipes](workflows.md)

## Recipe rules

- Supply one YAML mapping and set `task` to the command you plan to run.
  A recipe with `task: eval` runs through `kettl eval -c recipe.yaml`.
- Resolve relative input and output paths from the process working directory.
  Use the repository root when running the examples under `configs/`.
- Use native YAML types. Write `use_cpu: true` for a boolean and
  `max_steps: 8` for an integer. Unknown keys and invalid combinations
  raise config errors.
- A dry run validates YAML and config consistency. It does not load datasets,
  download weights, start servers, or check cloud permissions.
- Put credential values in the environment or provider login. Configs contain
  credential variable names when needed.

Python callers can use the same validation API:

```python
from kettl import load_config

settings = load_config("configs/train.yaml")
print(settings.task)
print(settings.model)
```

## Generation settings

These fields appear in inference and synthesis recipes and inside the
`teacher`, `prediction_model`, and `judge` mappings.

| Key | Meaning |
| --- | --- |
| `model` | Hub model ID, local checkpoint path, or local PEFT adapter directory for local text inference |
| `revision` | Optional checkpoint revision for Transformers. Endpoint model selection is controlled by the server |
| `device` | `cpu` by default or `cuda` with a compatible GPU installation |
| `dtype` | `float32` by default. Set `float16` with `device: cuda` to load local checkpoints and adapters in half precision |
| `chat` | Apply the local tokenizer's chat template to the user prompt |
| `max_input_chars`, `max_input_tokens` | Optional hard prompt limits. Token counting is available for local generation |
| `max_new_tokens` | Completion token limit. Defaults to 64 |
| `temperature` | Local greedy decoding at zero. Positive values enable sampling |

For remote inference, add an `endpoint` mapping. The client sends the
prompt as a Chat Completions message. The server handles tokenization.

```yaml
task: infer
model: Qwen/Qwen2.5-0.5B-Instruct
prompt: "What is 2 + 2?"
max_input_chars: 500
max_new_tokens: 32
endpoint:
  base_url: http://127.0.0.1:8000/v1
  timeout: 60.0
  token_limit_field: max_tokens
```

Use HTTPS for remote hosts. Loopback accepts HTTP. When the API needs
authentication, add `api_key_env` under `endpoint`. Set
`token_limit_field: max_completion_tokens` or
`send_temperature: false` when the chosen model API requires it.
The client appends `/chat/completions`.

## Training settings

| Key | Meaning |
| --- | --- |
| `model`, `dataset` | Starting checkpoint and local JSON/JSONL file or Hugging Face dataset ID |
| `backend` | `trl` by default. Select `unsloth`, `mlx`, or an installed [training backend](../training-backends.md) |
| `method` | `sft`, `dpo`, `grpo`, `distill`, or `pretrain` |
| `adapter` | `none` for full training, `lora`, or `qlora` with CUDA |
| `modality` | `text` or `vision`. Vision supports full-model SFT |
| `use_cpu` | Select CPU training explicitly. QLoRA requires CUDA |
| `precision` | `float32` by default. Set `fp16` to enable TRL mixed-precision training on CUDA |
| `epochs`, `batch_size`, `learning_rate` | Training schedule, per-device batch size, and optimizer rate |
| `max_steps`, `max_records` | Optional optimizer step cap and dataset row cap |
| `seed`, `model_revision`, `dataset_revision` | Seed and Hub references. Training resolves remote references to immutable SHAs |
| `dataset_subset`, `dataset_split` | Optional Hub dataset configuration and split expression. The default split is `train`. |
| `save_steps`, `resume_from`, `output_dir` | Checkpoint interval, optional compatible checkpoint, and fresh publication directory |
| `dpo_beta` | DPO regularization strength |
| `grpo_generations`, `grpo_max_completion_length` | Number of candidates per GRPO group and candidate token cap |
| `pretraining` | Required for `method: pretrain`. Set `source` to `checkpoint` or `scratch`, and use `sequence_length` as a per-document token cap. |
| `teacher` | Required for `method: distill`. A generation mapping for the teacher model |

For a full-epoch LoRA run, set `adapter: lora` and `epochs: 3` and omit
`max_steps`. If supplied, `max_steps` takes precedence over the epoch count.
Add `precision: fp16` for mixed-precision training on a T4. Set
`device: cuda` and `dtype: float16` in a separate local inference recipe
to evaluate the saved adapter in half precision.

## Sample rows by task

JSONL is newline-delimited JSON, with one JSON object per line. The rows
below illustrate separate datasets. Use the format expected by the recipe.

| Consumer | Example row |
| --- | --- |
| SFT text | `{"text":"Two plus two equals four."}` |
| SFT prompt-completion | `{"prompt":"Two plus two equals","completion":" four."}` |
| DPO | `{"prompt":"What is 2 + 2?","chosen":"Four.","rejected":"Five."}` |
| GRPO | `{"prompt":"What is 2 + 2?","reference":"Four."}` |
| Response distillation | `{"prompt":"What is 2 + 2?"}` |
| Vision SFT | `{"images":["configs/tiny-red.png"],"messages":[{"role":"user","content":"What color is this?"},{"role":"assistant","content":"Red."}]}` |
| Exact match | `{"prediction":"four","reference":"four"}` |
| Generate then evaluate | `{"prompt":"What is 2 + 2?","reference":"four"}` |
| Judge calibration | `{"prediction":"Four.","human_labels":{"accuracy":1}}` |

Use named integer labels `0` and `1` for calibration. The keys must
exactly match `judge.criteria`. For a single rubric, use
`"human_labels":{"rubric":1}`. An agreement score measures match rate
on the scored rows. It depends on the model, rubric, and label set.

## Evaluation and data settings

| Task | Key settings and behavior |
| --- | --- |
| `eval` | Set `dataset` and `metric` such as `exact_match`, `json_schema`, or `llm_judge`. `schema_file` supplies a JSON Schema for prediction values. `prediction_model` generates missing predictions. |
| `llm_judge` metric | Configure `judge.rubric` or a `judge.criteria` mapping. Set `calibrate: true` for agreement against labeled rows. |
| `synth` | Supply one `prompt` or a `prompts` list. `count` is the number of completions per prompt. `max_records` caps requested outputs. |
| `synth-tools` | Supply at least two `turns`, each with `user` and a typed `tool`. Tools are `add` with `left` and `right`, and `uppercase` with `text`. `max_generations` caps total turn calls across conversations. |
| `curate` | Supply a `dataset` and a distinct `output_file`. Use `required_fields`, `schema_file`, `deduplicate`, and `max_records` as needed. |
| `benchmark` | Supply `model` and benchmark `tasks`. Set `device`, `batch_size`, `output_dir`, and an optional per-task `limit`. |
| `serve` | Set `engine` to `vllm` or `sglang`, `model`, and optionally `port`. The process binds on loopback. |
| `deploy` | Supply the Hub `model`, endpoint `name`, accelerator, vendor, region, instance type and size. Replica bounds must be compatible. |

The default error policy for evaluation and synthesis is `fail`.
`error_policy: skip` skips supported row failures. Hard workload limits
still abort the task. Evaluation reports failed rows and separates invalid
judge verdicts when applicable. A synthesis run publishes successful rows
and preserves the previous output if it cannot publish a result.
