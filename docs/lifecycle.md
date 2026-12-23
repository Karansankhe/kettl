# Extended lifecycle workflows

## Local backend

- Set `prediction_model` in an eval config to generate missing predictions
  from JSONL rows containing a prompt. Existing predictions are preserved.
- Set `judge.criteria` to a map of criterion names to rubrics. Each criterion
  returns 0 or 1. Scores are averaged over successful rows and equally weighted
  in the overall score. Existing single-rubric configs retain their result format.
- Use `infer --interactive` to enter prompts against a single loaded model.
  Prompts are independent. Type `/exit` or send EOF to stop.
- Set `synth.prompts` to a list to generate `count` completions per prompt.
  Existing `prompt` configs still generate `count` completions for one prompt.
- The default `error_policy: fail` stops at a row failure. Set
  `error_policy: skip` to continue past supported per-row errors. Evaluation
  reports a failed-row count and scores successful rows. Synthesis reports
  how many attempts failed and atomically publishes successful rows.
  All-failure runs exit nonzero, and synthesis preserves existing output.
  Interactive inference reports individual prompt errors and continues.
  Backend initialization and output write errors still fail the command.
