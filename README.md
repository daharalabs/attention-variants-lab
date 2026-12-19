# Attention Variants Lab

[![CI](https://github.com/sourav-dhar/attention-variants-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/sourav-dhar/attention-variants-lab/actions/workflows/ci.yml)

Every major attention mechanism from 2017 to today, implemented from scratch, tested, and compared in controlled GPU experiments, laid out in the order the field invented them.

Work in progress.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```bash
make setup        # install dependencies and git hooks
make lint         # ruff check + format check
make typecheck    # mypy
make test         # unit + integration + regression tests
make cov          # tests with a coverage report
make help         # list every target
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch naming, test tiers and how a new variant ships.
