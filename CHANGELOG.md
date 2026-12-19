# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Project scaffold: `uv`-managed `pyproject.toml`, `src/` layout package `attnlab`, and empty,
  documented subpackages for `attention`, `positional`, `models`, `data`, `train`, `eval`
  and `bench`.
- `attnlab.utils.set_seed` for reproducible runs across Python, NumPy and PyTorch (accepts
  NumPy integers).
- Test suite split into `unit`, `integration` and `regression` tiers, with `gpu` tests
  auto-skipped when CUDA is unavailable.
- `Makefile` targets for setup, lint, format, typecheck, test tiers, coverage and clean.
- Pre-commit hooks (ruff, ruff-format, whitespace, YAML and 1 MB large-file checks).
- GitHub Actions: CI (lint, typecheck, test matrix on Python 3.11 and 3.12 with coverage)
  and a tag-triggered release workflow that publishes the matching changelog section.
- Pull request template, YAML issue forms (bug report, variant proposal, experiment proposal),
  `CODEOWNERS`, Dependabot configuration and a label manifest.
- `CONTRIBUTING.md` (including the release procedure), `CODE_OF_CONDUCT.md` and `.editorconfig`.
- Opt-in `cpu` extra for a CPU-only torch wheel; plain `uv sync` uses the default PyPI torch.
- Rotary position embedding (`rope`) and the shared softmax-attention module with its
  multi-head (`mha`), grouped-query (`gqa`) and multi-query (`mqa`) mixers, plus a contract
  test suite that every registered mixer must pass (shapes, causality, decode equivalence,
  cache bytes, bf16, gradients).

[Unreleased]: https://github.com/sourav-dhar/attention-variants-lab/commits/main
