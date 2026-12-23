# Text pre-training

Use `method: pretrain` to optimize next-token prediction over raw text.
Kettl uses TRL's language-modeling dataset path with full-sequence loss.
This workflow has two ways to initialize the model.

| Mode | Initialization | Sample config |
| --- | --- | --- |
| Continued pre-training | Load an existing causal language model checkpoint and continue training on a text corpus. | [pretrain-continued.yaml](../configs/pretrain-continued.yaml) |
| From scratch | Load architecture config and an existing tokenizer, then initialize random model weights using the training seed. | [pretrain-scratch.yaml](../configs/pretrain-scratch.yaml) |

The scratch mode does not require model weights in the template directory.
It reuses the supplied tokenizer. It does not train a new tokenizer.
Scratch runs train all model weights and require `adapter: none`.

## Corpus formats

Use local JSON or JSONL with a nonempty `text` field per document, a plain
`.txt` file with one nonempty document per line, or a Hub dataset with a
`text` column. The trainer selects the raw text column. Instruction,
conversation, preference, and completion labels are handled by the
corresponding fine-tuning workflows.

```jsonl
{"text":"Water flows downhill and collects in rivers and lakes."}
{"text":"A compass has a needle that points toward magnetic north."}
```

## Run a smoke recipe

From the repository root:

```sh
kettl train -c configs/pretrain-continued.yaml --dry-run
kettl train -c configs/pretrain-scratch.yaml --dry-run
kettl --events train -c configs/pretrain-continued.yaml
kettl --events train -c configs/pretrain-scratch.yaml
```

The example recipes use a tiny Llama template and two optimizer steps. A
first execution may download the template from the Hugging Face Hub.
A dry run requires no download. For a fully offline scratch run, point
`model` at a local directory containing a supported Transformers causal
LM configuration and its tokenizer files.

Set `pretraining.sequence_length` to cap tokenized document length within
the model's context capacity. The documented workflows train bounded
document sequences. Choose a fresh `output_dir`, pin inputs for repeatable
runs, and use `max_records`, `max_steps`, and `save_steps` to bound the job
and control checkpoint frequency.

A completed run publishes a reloadable checkpoint and a run manifest.
Use [unattended operation](unattended.md) for checkpoint recovery.
The included CPU smoke test exercises both initialization modes. It checks
model updates and artifact reload. Large-corpus throughput and model
quality require measurements on the intended corpus and hardware.
