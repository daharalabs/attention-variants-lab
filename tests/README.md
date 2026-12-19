# Tests

| Directory | What belongs here | Marker |
| --- | --- | --- |
| `unit/` | Fast, isolated tests of one function or module. | `unit` |
| `integration/` | Tests that wire several components together (for example model plus training step). | `integration` |
| `regression/` | Pinned numbers and golden outputs that catch silent numerical drift. | `regression` |

Tests that need a CUDA device carry the `gpu` marker and are skipped automatically
when none is available (see `conftest.py`). Tests that take more than a few seconds
carry `slow`.

```bash
make test-unit          # tests/unit
make test-integration   # tests/integration
make test-regression    # tests/regression
make test               # everything above
```
