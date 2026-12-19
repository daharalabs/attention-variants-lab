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
| `uv sync --all-groups --extra modal` | Default PyPI wheel plus the Modal client | Launching GPU experiments with [`scripts/modal_train.py`](scripts/modal_train.py) |

Before a paid Modal run, calibrate: `modal_train.py --calibrate` trains about 200 steps and
reports tokens per second and the projected cost of the token budget. Every paid run, the
calibration included, is priced first and waits for the owner's approval. The tests use a fake
`modal` package and never start a container.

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

A variant is not merged until every item below is done. CI fails on the ones marked (CI).

1. **Implement and register it.** A readable, from-scratch module in `src/attnlab/attention/`
   (a token mixer) or `src/attnlab/positional/` (a positional scheme).
   - A mixer decorates its class with `@register_mixer("name")`. If it is a softmax variant,
     subclass `MHA` and override only the hooks it changes (the table in the `mha.py` module
     docstring says which hooks exist and what uses them); otherwise subclass `Mixer` and
     follow the standalone-mixer contract in the `base.py` docstring (`W_o`, `aux_loss` reset,
     `cache_bytes`, `init_cache`, `accepts`).
   - A positional scheme decorates its class with `@register_positional("name")`.
2. **Import it.** Add the module to the import list in `src/attnlab/attention/__init__.py` or
   `src/attnlab/positional/__init__.py`, which is what registers it, and list it in that
   package's docstring.
3. **Opt in to the contract tests (CI).** Add an entry to `MIXER_TEST_KWARGS`
   (mixers) or `POSITIONAL_TEST_KWARGS` (schemes) in `tests/_kwargs.py`, with small values so
   windows, chunks and blocks are crossed by the 13-token test sequences. The shared contract
   suites (shapes, causality, cached decode against a full forward, cache bytes, bf16,
   gradients) then run on it automatically, and fail until the entry exists.
4. **Equivalence test.** A test that checks it against an independent reference: a naive loop
   of the paper's formula, a special case that must reduce to an earlier variant (for example
   GQA with one group per head equals MHA), or the official implementation where one exists.
   Use tight tolerances.
5. **Golden output (mixers, CI).** Run `uv run python scripts/make_goldens.py <name>` and
   commit `tests/regression/golden/<name>.pt`. The commit message says why the numbers are what
   they are; a golden is never refreshed to make a test pass.
6. **Knowledge-base entry (CI).** Add the entry to the registry YAML of its era in
   `knowledge_base/registry/` with a primary-source launch date you verified yourself (link the
   original paper, release note or repository; never cite a secondary summary for a date; if you
   cannot verify it yet, mark the entry unverified), write `knowledge_base/notes/<slug>.md`, and
   run `uv run python scripts/build_kb_index.py`. CI checks that the index is current.
7. **Changelog.** One line under `[Unreleased]` in `CHANGELOG.md`.
8. **Docstring.** The module docstring states, in this order:
   - the problem the mechanism answered;
   - the cost it introduced;
   - the knowledge-base note (`knowledge_base/notes/<slug>.md`);
   - the primary source (authors, title, arXiv id or URL);
   - which choices follow the paper and which are this reference's own (sizes, defaults,
     anything the paper leaves open), and what is not reproduced.

   Do not type launch dates into code; the registry holds them.

Open a [variant proposal](.github/ISSUE_TEMPLATE/variant_proposal.yml) first if you are unsure
whether something belongs.

## Experiments

Experiment PRs must commit the config, the list of seeds and a plain-text result table
(Markdown or CSV). Results must not depend on a hosted dashboard such as W&B to be readable.
Use at least three seeds for any claimed difference. Start from the
[experiment proposal](.github/ISSUE_TEMPLATE/experiment_proposal.yml) form.

Paid runs on Modal ([`scripts/modal_train.py`](scripts/modal_train.py)) are priced before they
start, at 0.001192 USD per H100 second (about 4.29 USD an hour; check the price again before
pricing a batch). Calibrate first, once per mixer family (a recurrent arm runs slower kernels
than softmax attention, so one arm's throughput does not price another's). The projection is
training time only; it leaves out start-up, evaluation, checkpointing, retries and Modal's CPU
and memory charges. The functions are also bounded, so a hung run has a ceiling of
`(1 + retries) x timeout x price`, assuming Modal retries a timed-out attempt:

| Function | Timeout per attempt | Retries | Worst case |
| --- | --- | --- | --- |
| Training (`train_remote`) | 90 min | 2 | 4.5 h, about 19.3 USD |
| Calibration (`calibrate_remote`) | 30 min | 0 | 0.5 h, about 2.1 USD |

A real run needs `train.checkpoint_every` between 1 and `max_steps - 1`; the launcher refuses
anything else, because without a periodic checkpoint a retry restarts at step 0 and bills the
run again.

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
