# DPO, QLoRA, and model judging

Run commands from the repository root. Add `--dry-run` to validate YAML
without loading a dataset or model.

## DPO

```powershell
python -m pip install .
open-stack-llm train -c configs/dpo.yaml
```

The example uses a CPU and a tiny random model. DPO expects preference rows
with `prompt`, `chosen`, and `rejected` fields. Set `dpo_beta` to adjust
TRL's preference regularization strength. Its default is 0.1.

## QLoRA

```powershell
python -m pip install ".[qlora]"
open-stack-llm train -c configs/qlora.yaml
```

Use CUDA-enabled PyTorch and a CUDA GPU. QLoRA uses bitsandbytes NF4 weights
with double quantization and PEFT LoRA adapters on linear layers.
Set `adapter: qlora` for either SFT or DPO. The sample runs SFT.

## LLM-as-a-judge

```powershell
python -m pip install .
open-stack-llm eval -c configs/judge.yaml
```

Set `metric: llm_judge` and supply `judge.model` and `judge.rubric`.
Each JSONL row requires `prediction` and can include `prompt` and
`reference`. The judge returns 1 for pass or 0 for fail. The report score
is the fraction of rows that passed. Invalid verdicts stop evaluation with
the failing row number. Use `judge.chat: true` with a model whose tokenizer
provides a chat template. Judge scores depend on model and rubric quality.

## Published training artifacts

Choose a new `output_dir` for each training invocation. The CLI stages the
result, checks that it loads and generates one token on CPU, and publishes
it with `run-manifest.json`. If validation fails, the error includes the
staging directory for inspection. CPU verification needs enough memory to
load the inference base model.
