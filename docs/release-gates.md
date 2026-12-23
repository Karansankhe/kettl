# Release gates

Run `kettl check -c configs/check.yaml` in CI after generating the
candidate report. Keep the approved baseline as a versioned CI artifact.
The sample recipe uses the Banking77 Colab report. Place the candidate and
baseline at the paths in the recipe and set thresholds for your deployment.
Paths are relative to the working directory.

| Exit code | Meaning |
| --- | --- |
| 0 | Every rule passed |
| 1 | At least one metric breached a policy limit |
| 2 | Recipe or reports were invalid, incomplete, or incompatible |

Successful comparisons and threshold breaches emit JSON to stdout with one
result per rule. Input errors go to stderr. Use `--dry-run` to validate
the YAML without reading the reports.

`expected` pins report values in both reports. Pin the test digest here for
a fixed release suite. `match` requires candidate and baseline fields to be
equal, for example the split digest, scoring protocol, inference settings,
and hardware. For latency or memory gates, record and match the same
measurement protocol and runtime settings. Reports supply the measurements.

`min` and `max` set inclusive absolute limits. `min_gain` requires an
improvement of candidate minus baseline. `max_drop` limits baseline
minus candidate and `max_increase` limits candidate minus baseline. These use
the metric's native units. For example, an accuracy loss of one percentage
point uses `0.01`, and a p95 increase of 25 milliseconds uses `25` when the
report metric is in milliseconds.

Metric and match paths identify JSON fields with dots. Use zero-based
indices to select array entries. For example, use
`lora_vs_base.kettl.strict.bootstrap_95_ci.0` with a `min` rule to require
a lower bound on the improvement over the base model. This consumes the
reported interval. A regression rule compares two point values.
