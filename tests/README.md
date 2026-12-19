# Tests

| Directory | What belongs here | Marker |
| --- | --- | --- |
| `unit/` | Fast, isolated tests of one function or module. | `unit` |
| `integration/` | Tests that wire several components together (for example model plus training step). | `integration` |
| `regression/` | Pinned numbers and golden outputs that catch silent numerical drift. | `regression` |

Tests that need a CUDA device carry the `gpu` marker and are skipped automatically
when none is available (see `conftest.py`). `slow` marks tests that need the network or
minutes of compute (only the GPT-2 tokenizer download test carries it today); a few tests take
3 to 5 seconds and are not marked.

```bash
make test-unit          # tests/unit
make test-integration   # tests/integration
make test-regression    # tests/regression
make test               # everything above
```

## Contract suite and golden outputs

`unit/test_mixer_contract.py` is parametrised over the mixer registry: every registered
mixer is checked for shapes, causality, prefill-then-decode equivalence, cache bytes, bf16
and gradients with no new test code. A mixer opts in by adding an entry to
`MIXER_TEST_KWARGS` in `_kwargs.py`; `test_every_mixer_has_test_kwargs` fails until it does.
(`_kwargs.py` is a plain module rather than part of `conftest.py` so that
`scripts/make_goldens.py` can import it.)

`regression/golden/<mixer>.pt` pins one seeded float32 forward pass per mixer (under 20 KB
each). `test_golden_output` rebuilds the mixer under the same seed and compares with
`atol=GOLDEN_ATOL.get(name, DEFAULT_GOLDEN_ATOL)` (default `1e-5`, loose enough for BLAS
differences between macOS and Linux). Create or refresh a golden with

```bash
uv run python scripts/make_goldens.py <name>   # or --all
```

and only in a commit that explains why the numbers moved.

`unit/test_positional_contract.py` does the same for positional schemes: it is parametrised
over the positional registry through `positional_name`, and checks shapes, causality,
prefill-then-decode equivalence and bf16 for each scheme inside a small model. A scheme opts in
by adding an entry to `POSITIONAL_TEST_KWARGS` in `_kwargs.py`;
`test_every_positional_has_test_kwargs` fails until it does. A scheme whose cached decode
differs from the full forward by design (dynamic NTK) sets `exact_cached_decode = False`; the
contract skips its decode check and the scheme's own tests document the difference.

The whole suite should stay under 3 minutes per Python version on CPU. CI prints the 15
slowest tests (`--durations=15`).
