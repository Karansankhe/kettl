# Failure-driven data improvement

Run `kettl improve -c configs/improve.yaml` after a single-label classification
evaluation. The command ranks invalid labels and directional class confusions
by frequency. It uses those patterns to choose training examples for review
and synthesis.

## Inputs

- `training` and `held_out` are JSONL with a string `prompt` and a single-line
  label in `completion` or `reference`.
- `predictions` is JSONL with a string `prediction` and the same `id` as the
  held-out row. An optional `reference` must match the held-out label. If IDs
  are omitted, the line numbers are used. For reordered files, supply IDs.
  Predictions must cover the held-out split exactly once.
- Use `predictions_file` in a Kettl `eval` recipe to export scored predictions.
  A skipped row is absent from the export, so resolve skipped rows before
  passing the file to `improve`.
- The Banking77 notebook produces compatible files. Use its runtime
  `train.jsonl` and `test.jsonl` alongside the predictions. Set `text_marker`
  and `text_suffix` for wrapped prompts so overlap checks compare the actual
  query text. Omit both for plain-text prompts.

Labels are compared after case folding and whitespace trimming. A prediction
outside the training label set counts as invalid. A valid but wrong label
counts toward its directional confusion pair.

## Output bundle

Choose a fresh `output_dir`. Kettl publishes the complete directory after
all inputs are processed and, if configured, generation succeeds.

| File | Content |
| --- | --- |
| `report.json` | Input SHA-256 digests, counts, and ranked label-level failure patterns |
| `hard-negatives.jsonl` | Train-only pairs from confused classes with lexical overlap, for review or contrastive use |
| `training-review.jsonl` | IDs to inspect when training rows share normalized text with conflicting labels or overlap held-out text |
| `synthesis-requests.jsonl` | Draft prompts conditioned on training examples and aggregate failure patterns |
| `synthetic-candidates.jsonl` | Draft prompt–completion rows when a local `generator` is configured |

The command excludes exact normalized held-out overlaps from the training
example pools and rejects generated duplicates against all source inputs.
Held-out query text and raw predictions are excluded from synthesis prompts.
These checks cover normalized duplicates. Review candidates for paraphrases,
correct labels, and relevance before adding approved examples to training.
Run the same gate on a separate untouched test set for the final release
decision when the diagnostic split has guided repeated training changes.
