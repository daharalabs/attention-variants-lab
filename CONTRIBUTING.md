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

`make setup` does not install the optional extras. Which torch you get depends on the extra:

| Command | torch | Use for |
| --- | --- | --- |
| `uv sync --all-groups` | Default PyPI wheel (CUDA build on Linux, CPU/MPS on macOS) | Local development, GPU boxes |
| `uv sync --all-groups --extra cpu` | Small CPU-only wheel from the PyTorch CPU index | CI and CPU-only machines |
| `uv sync --all-groups --extra gpu` | Default PyPI wheel plus `flash-linear-attention` (CUDA only) | Running the Triton kernels |
| `uv sync --all-groups --extra modal` | Default PyPI wheel plus the Modal client | Launching GPU experiments |

The `cpu` and `gpu` extras are mutually exclusive. None of the extras is needed to run the test
suite. Pass flags through the Makefile with `make setup SYNC_ARGS="--extra cpu"`. Keep
`uv.lock` current with `uv lock`; CI installs with `--locked` and fails if it is stale.

## Test tiers

| Tier | Directory | Marker | What it covers |
| --- | --- | --- | --- |
| Unit | `tests/unit` | `unit` | One function or module, fast and isolated |
| Integration | `tests/integration` | `integration` | Several components together, such as model plus training step |
| Regression | `tests/regression` | `regression` | Pinned numbers and golden outputs that catch silent drift |

Every test must carry exactly one tier marker; collection fails otherwise, because tiers are
selected by marker. Extra markers: `gpu` (needs CUDA; auto-skipped without it) and `slow`
(deselect with `-m "not slow"`). `make test` runs plain `pytest` (everything under `testpaths`);
`make test-unit`, `make test-integration` and `make test-regression` select a tier with
`-m`; `make cov` adds a coverage report.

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

## Cutting a release

Releases are tagged from `main` and published by `.github/workflows/release.yml`.

1. On a branch, rename `## [Unreleased]` in `CHANGELOG.md` to `## [X.Y.Z] - YYYY-MM-DD`, add a
   fresh empty `## [Unreleased]` above it, and update the link references at the bottom.
2. Bump `__version__` in `src/attnlab/__init__.py` to `X.Y.Z`.
3. Open a PR, get CI green and merge it.
4. Tag the merge commit on `main` and push the tag:
   ```bash
   git checkout main && git pull
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

The workflow refuses to publish unless the tagged commit is on `main`, the tag matches
`__version__`, the changelog has a non-empty `[X.Y.Z]` section, and the test suite passes. The
section becomes the GitHub Release notes.

By contributing you agree that your contributions are licensed under the repository's MIT
licence and that you will follow the [Code of Conduct](CODE_OF_CONDUCT.md).
