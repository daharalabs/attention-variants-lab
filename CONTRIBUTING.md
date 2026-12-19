# Contributing

Thanks for your interest in `attention-variants-lab`. This repo holds from-scratch PyTorch
implementations of attention mechanisms, so correctness and traceable sources matter more than
speed of adding new things.

## Development setup

You need [uv](https://docs.astral.sh/uv/) (0.13 or newer). Python 3.11 or newer is required;
`.python-version` pins 3.12 for local work.

```bash
git clone https://github.com/sourav-dhar/attention-variants-lab.git
cd attention-variants-lab
make setup        # uv sync --all-groups, then installs the pre-commit hooks
make lint test    # must pass before you open a PR
```

`make setup` does not install the optional extras. The CUDA-only kernels
(`flash-linear-attention`) and the Modal client are opt-in and never required for the tests:

```bash
uv sync --all-groups --extra gpu      # CUDA machines only
uv sync --all-groups --extra modal    # to launch GPU experiments
```

On Linux, `uv sync` installs the CPU-only PyTorch wheel (see `[tool.uv.sources]` in
`pyproject.toml`) so CI stays fast. GPU experiments run inside Modal containers that install a
CUDA build of torch in their own image; do not use a local `uv sync` on Linux for GPU work.

## Test tiers

| Tier | Directory | Marker | What it covers |
| --- | --- | --- | --- |
| Unit | `tests/unit` | `unit` | One function or module, fast and isolated |
| Integration | `tests/integration` | `integration` | Several components together, such as model plus training step |
| Regression | `tests/regression` | `regression` | Pinned numbers and golden outputs that catch silent drift |

Extra markers: `gpu` (needs CUDA; auto-skipped without it) and `slow` (deselect with
`-m "not slow"`). Run a tier with `make test-unit`, `make test-integration` or
`make test-regression`; `make cov` adds a coverage report.

## Branches and commits

Branch names use a type prefix:

- `feat/<short-name>`: new variant, positional scheme or feature
- `exp/<short-name>`: experiment configs and results
- `fix/<short-name>`: bug fix
- `docs/<short-name>`: documentation, site or timeline changes

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
`feat(attention): add grouped-query attention`, `fix(positional): correct YaRN scaling at
short context`, `docs: link the original RoPE paper`. Keep commits small and focused.

## How a new variant ships

A variant is not merged until all of these are present:

1. **Reference implementation.** A readable, from-scratch `torch.nn.Module` in
   `src/attnlab/attention/` (or `positional/`) that shares the common forward signature.
2. **Equivalence test.** A test that checks it against an independent reference: a naive loop,
   a special case that must reduce to an earlier variant (for example GQA with one group per
   head equals MHA), or the official implementation where one exists. Use tight tolerances and
   test causal masking and gradients.
3. **Entry with a verified primary-source date.** Link the original paper, release note or
   repository, and record the date it first appeared. Do not cite a secondary summary for a
   date. If you cannot verify it yet, open the entry with the `needs-verification` label.
4. **Docs and changelog.** A short docstring on what problem the variant answered and what cost
   it introduced, plus a line under `[Unreleased]` in `CHANGELOG.md`.

Open a [variant proposal](.github/ISSUE_TEMPLATE/variant_proposal.yml) first if you are unsure
whether something belongs.

## Experiments

Experiment PRs must commit the config, the list of seeds and a plain-text result table
(Markdown or CSV). Results must not depend on a hosted dashboard such as W&B to be readable.
Use at least three seeds for any claimed difference. Start from the
[experiment proposal](.github/ISSUE_TEMPLATE/experiment_proposal.yml) form.

## Pull requests

- Fill in the PR template.
- `make lint test` and `make typecheck` pass locally; CI runs the same checks.
- Keep PRs focused. Unrelated cleanups go in their own PR.

By contributing you agree that your contributions are licensed under the repository's MIT
licence and that you will follow the [Code of Conduct](CODE_OF_CONDUCT.md).
