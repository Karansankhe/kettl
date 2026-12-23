# Deterministic evaluation

Run `uv run open-stack-llm eval -c configs/eval.yaml` from the repository root.
The CLI prints a JSON object with the metric name, row count, and mean score.
Dataset and schema paths are relative to the working directory.

- `exact_match` compares the JSON values in the `prediction` and `reference`
  fields of each JSONL row without text normalization.
- `json_schema` validates each row's `prediction` value against the JSON
  Schema document at `schema_file`. For an object schema, supply the
  prediction as a JSON object in the row.
- Python callers can register custom metrics through
  `EvaluationRunner(config, metrics={"my_metric": score_row})`. Set the
  config's metric to the registered name. Each callable receives a decoded
  row and returns a finite score from 0 to 1.

Use `--dry-run` to validate the YAML configuration without opening the dataset.


See [extended lifecycle workflows](docs/lifecycle.md) for generating
predictions from model prompts, and scoring named rubric criteria.
The example configs are `configs/eval-model.yaml`
and `configs/judge-criteria.yaml`.
