# Kettl Colab cookbooks

These notebooks install `kettl==1.0.0rc5` from PyPI and target a single
NVIDIA T4. Each compares a classical CPU baseline with zero-shot and
LoRA-tuned Kettl inference on the same held-out requests.

| Notebook | Colab | Application | Hugging Face dataset | Default train / test |
| --- | --- | --- | --- | --- |
| [Banking77 T4](banking77_t4.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Karansankhe/kettl/blob/main/colab-cookbooks/banking77_t4.ipynb) | Route support tickets to 77 intents | [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) | 616 / 385 |
| [IMDb T4](imdb_t4.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Karansankhe/kettl/blob/main/colab-cookbooks/imdb_t4.ipynb) | Classify movie review sentiment | [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb) | 512 / 400 |

## Run

1. Upload the notebook to Colab and choose **Runtime > Change runtime type > T4 GPU**.
2. Run the cells in order. Leave `QUICK_MODE=False` for the reported subset sizes.
   Quick mode uses two training examples and one test example per class to check wiring.
3. Download the final ZIP from the Colab Files panel. Keep the model and dataset SHAs,
   dataset row IDs, and runtime versions with any reported score.

For another run, create a fresh output directory by rerunning the settings
cell and subsequent cells. If you encounter a GPU memory error, reduce
`BATCH_SIZE` to 1 for training and record the change when sharing results.
The inference measurements always use batch size 1.

## Protocol

- Both experiments use [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
  one epoch of LoRA SFT, and fixed-seed balanced samples drawn from the
  official labeled train and test splits. Normalized text duplicates are
  screened across the selected rows. IMDb uses bounded head/tail truncation.
- TF-IDF logistic regression trains on the same selected training texts.
  The base and LoRA variants use the same serialized chat prompts, decoding
  budget, and evaluation examples. Kettl exact-match results are checked
  against the independently computed classification accuracy.
- The report includes accuracy, macro F1, invalid-output rate, per-class
  metrics, the paired accuracy change interval, latency percentiles,
  examples per second, peak inference allocation, and sampled device-wide
  training memory. It records the model, dataset, and software versions.
- These are reproducible subset experiments. They do not establish scores for
  the official full test sets. The GPU fields are populated only when the
  notebooks run. No T4 scores are bundled.

Each ZIP contains normalized predictions, the report, and holdout IDs.
The working directory also contains the adapter, train config and logs.
Read the source dataset terms before redistributing any content, and review
model-generated text before sharing prediction files.

## Measured CPU references

The reference models were fit and scored locally on the pinned Hugging Face
data, using the same default split and text preprocessing in the notebooks.

| Dataset | Held-out rows | TF-IDF accuracy | TF-IDF macro F1 |
| --- | ---: | ---: | ---: |
| Banking77 | 385 | 60.52% | 0.5916 |
| IMDb | 400 | 77.50% | 0.7749 |

See [machine-readable CPU results](cpu-reference.json) for revisions and
holdout fingerprints. These figures are CPU classifier results. Run the
notebooks on T4 to measure Kettl zero-shot and LoRA quality and GPU performance.
