# Model recipe catalog

Run these recipes from the repository root. Each training recipe publishes
to its own output directory. Use a new directory when rerunning it.

| Model | Workflow | Target runtime | Recipe |
| --- | --- | --- | --- |
| SmolLM2 135M Instruct | LoRA SFT with a bundled text fixture | CPU | [smollm2/sft-cpu.yaml](../configs/recipes/smollm2/sft-cpu.yaml) |
| Qwen2.5 0.5B Instruct | Three-epoch Banking77 LoRA SFT | CUDA FP16, configured for a Colab T4 | [qwen25/sft-banking77-t4.yaml](../configs/recipes/qwen25/sft-banking77-t4.yaml) |
| Qwen2.5 0.5B Instruct | LoRA DPO on 128 UltraFeedback pairs | CUDA FP16 | [qwen25/dpo-ultrafeedback-cuda.yaml](../configs/recipes/qwen25/dpo-ultrafeedback-cuda.yaml) |
| TinyLlama 1.1B Chat | QLoRA SFT with a bundled text fixture | CUDA and the QLoRA extra | [tinyllama/qlora-cuda.yaml](../configs/recipes/tinyllama/qlora-cuda.yaml) |
| Pythia 70M | Continued pre-training with a bundled text fixture | CPU | [pythia/pretrain-cpu.yaml](../configs/recipes/pythia/pretrain-cpu.yaml) |
| SmolVLM 256M Instruct | Full-weight vision SFT with a bundled image fixture | CUDA recommended and the vision extra required | [smolvlm/vision-sft-cuda.yaml](../configs/recipes/smolvlm/vision-sft-cuda.yaml) |

The [MLX and Unsloth recipes](training-backends.md) cover Apple Silicon and
an optional CUDA backend using the same training CLI.

## Validate and run

```sh
kettl train -c configs/recipes/smollm2/sft-cpu.yaml --dry-run
kettl train -c configs/recipes/smollm2/sft-cpu.yaml
```

CI validates every catalog YAML through the CLI without downloading weights.
Running a recipe requires access to its checkpoint and, where configured,
its dataset. The bundled fixtures are for checking that the training and
artifact handoffs work. Quality measurement requires a separate held-out set.

For Banking77, run the preparation section in the
[Banking77 comparison notebook](../colab-cookbooks/kettl_vs_direct_banking77_t4.ipynb).
Copy its training file to `data/banking77/train.jsonl` and retain its
`test.jsonl` and `labels.json` separately for evaluation. The recipe assumes
the notebook's default 616-row training sample. For your own data, use the
same prompt–completion contract and set `max_records` to the intended cap.

For Hub datasets, set `dataset_subset` to choose a dataset configuration and
`dataset_split` to choose a split or slice, such as `train[:128]`. Kettl records
those selectors and resolves the Hub revision in its run manifest.
`max_records` rejects oversized inputs. Use the split expression to select
fewer rows. The Hub client may still fetch the source shard containing them.
Keep the evaluation split out of the training selection.

Model and data cards for the catalog are available on Hugging Face.
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct),
[Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
[TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0),
[Pythia](https://huggingface.co/EleutherAI/pythia-70m),
[SmolVLM](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct),
[UltraFeedback](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized).
