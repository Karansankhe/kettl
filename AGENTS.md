# Open Stack development

- Complete one requested phase, verify it, then wait for "Proceed to Phase X".
- Phase 1 covers scaffolding, YAML validation and Typer dry runs.
- Phase 2 adds SFT via TRL and PEFT. Phase 3 adds deterministic evaluation.
  Phase 4 adds local inference and synthesis.
- Keep authored files under 200 lines. Use typed Pydantic v2 schemas in
  src/open_stack_llm/config and keep CLI handlers thin.
- Put abstract interfaces in core and adapters in their own packages.
  Wrap transformers, datasets, TRL, PEFT, lm-eval, vLLM or llama.cpp.
  Never implement custom training loops or tokenizers.
- Use uv sync and uv run pytest. Maintain minimal YAML examples in configs.
  Verify every phase with passing CPU-only tests or a CLI dry run such as
  uv run open-stack-llm train -c configs/train.yaml --dry-run.
- Use mocks or tiny fixtures. Keep validation offline and free of GPU work.
- Summarize changed files, verification results and next steps only.

