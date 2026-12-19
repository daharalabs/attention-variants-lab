# Attention Variants Lab

[![CI](https://github.com/sourav-dhar/attention-variants-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/sourav-dhar/attention-variants-lab/actions/workflows/ci.yml)

Every major attention mechanism from 2017 to today, implemented from scratch in PyTorch and tested, with a [knowledge base](knowledge_base/README.md) that lays them out in the order the field invented them, each date checked against its primary source. Controlled GPU experiments that compare them are planned and in progress; none have run yet.

## Status

v0.2.0: 21 token mixers and 11 positional schemes are implemented and tested on CPU, with a decoder harness, a training loop and hybrid layer schedules. The experiments come next, and no result is claimed here until they have run.

## Mixers

Each mixer is registered under the name in the first column (`attnlab.attention.registry.build_mixer`). The note links open the knowledge-base entry: the problem the mechanism answered, its cost, and a verified primary-source date.

| Family | Name | What it is | Note |
| --- | --- | --- | --- |
| Softmax | `mha` | Multi-head attention, one key/value head per query head | [note](knowledge_base/notes/scaled-dot-product-mha.md) |
| | `gqa` | Grouped-query attention, key/value heads shared by groups of query heads | [note](knowledge_base/notes/gqa.md) |
| | `mqa` | Multi-query attention, a single shared key/value head | [note](knowledge_base/notes/mqa.md) |
| | `mla` | Multi-head latent attention, one compressed latent cached per token | [note](knowledge_base/notes/mla.md) |
| | `gated_attention` | Softmax attention with a sigmoid gate on its output | [note](knowledge_base/notes/gated-attention.md) |
| | `diff` | Differential attention, the difference of two softmax maps | [note](knowledge_base/notes/differential-transformer.md) |
| Restricted reads, fixed pattern | `sliding_window` | Each query reads the last W keys; ring-buffer cache | [note](knowledge_base/notes/sliding-window-attention-mistral.md) |
| | `sliding_window_sink` | Sliding window plus a learned per-head sink logit (gpt-oss) | [note](knowledge_base/notes/gpt-oss.md) |
| | `streaming_sink` | First tokens kept forever plus a rolling window (StreamingLLM) | [note](knowledge_base/notes/attention-sinks.md) |
| | `sparse_strided` | Sparse Transformer, strided pattern | [note](knowledge_base/notes/sparse-transformer.md) |
| | `sparse_fixed` | Sparse Transformer, fixed pattern | [note](knowledge_base/notes/sparse-transformer.md) |
| Restricted reads, chosen by content | `topk` | Naive top-k: each query reads its k best-scoring keys (no note of its own yet, #28) | [note](knowledge_base/notes/sparse-transformer.md) |
| | `moba` | Mixture of block attention, a gate picks key blocks | [note](knowledge_base/notes/moba.md) |
| | `dsa` | DeepSeek sparse attention, a learned lightning indexer picks keys | [note](knowledge_base/notes/dsa.md) |
| | `nsa` | Native sparse attention, compressed, selected and window branches | [note](knowledge_base/notes/nsa.md) |
| | `csa` | DeepSeek-V4 compressed sparse attention (reduced reference) | [note](knowledge_base/notes/deepseek-v4-csa.md) |
| Fixed-size state | `linear` | Linear attention with the elu(x) + 1 feature map | [note](knowledge_base/notes/linear-attention.md) |
| | `gla` | Gated linear attention, learned per-channel decay | [note](knowledge_base/notes/gla.md) |
| | `deltanet` | Linear attention with the delta rule (overwrite, not pile up) | [note](knowledge_base/notes/deltanet.md) |
| | `gated_deltanet` | Delta rule plus a scalar forget gate per head | [note](knowledge_base/notes/gated-deltanet.md) |
| | `kda` | Kimi Delta Attention, delta rule with a per-channel gate | [note](knowledge_base/notes/kimi-linear.md) |

## Positional schemes

Registered with `attnlab.positional.registry.build_positional`.

| Family | Name | What it is | Note |
| --- | --- | --- | --- |
| None | `nope` | No positional signal; the causal mask alone | [note](knowledge_base/notes/nope-length-generalization.md) |
| Added to embeddings | `sinusoidal` | Fixed sine and cosine vectors | [note](knowledge_base/notes/sinusoidal-pe.md) |
| | `learned` | One trainable vector per position | [note](knowledge_base/notes/learned-abs-pos.md) |
| Rotary | `rope` | Rotary position embedding | [note](knowledge_base/notes/rope.md) |
| | `rope_pi` | RoPE with position interpolation | [note](knowledge_base/notes/position-interpolation.md) |
| | `rope_ntk` | RoPE with NTK-aware base scaling | [note](knowledge_base/notes/ntk-aware-rope.md) |
| | `rope_dynamic_ntk` | RoPE with a base that follows the sequence length | [note](knowledge_base/notes/dynamic-ntk-rope.md) |
| | `rope_yarn` | RoPE with YaRN's per-dimension ramp and temperature | [note](knowledge_base/notes/yarn.md) |
| Score bias | `alibi` | Linear distance penalty per head | [note](knowledge_base/notes/alibi.md) |
| | `t5` | Learned scalar per head and offset bucket | [note](knowledge_base/notes/t5-relative-bias.md) |
| | `shaw` | Learned vectors per clipped relative offset | [note](knowledge_base/notes/shaw-relative-pos.md) |

## DroPE and hybrid schedules

- **DroPE** ([note](knowledge_base/notes/drope.md)): `attnlab.positional.drope.drop_positional` replaces every rotary layer of a trained model with `nope` (optionally adding QK normalisation), and `set_logit_scale` sets the inference logit scale. `RunConfig.transforms` applies these after a checkpoint is loaded, which is the recalibration hook. `extend_context` swaps in `pi`, `ntk`, `dynamic_ntk` or `yarn` the same way.
- **Hybrid schedules** ([note](knowledge_base/notes/lightninglm-v4.md)): `ModelConfig.pattern` takes a string such as `DDDGDDDG`, where `D` is Gated DeltaNet and `G` is grouped-query attention by default (`pattern_map` changes that). `scripts/schedule_cache_table.py` reports the cache bytes of each schedule per context length.

## Not built, or reduced

- **CSA** omits HCA (the paper's heavily compressed sibling), FP8 and FP4 storage, and the grouped output projection. It adds a DSA-style KL loss for its indexer, which the paper does not specify.
- **DSA, NSA and MoBA** use reduced defaults scaled down to this lab's 1,024-token context (for example DSA `top_k=64`, where the paper uses 2048). The paper values stay available as arguments.
- **No optimised kernels.** Every mixer is a readable reference implementation, built to show the numerics rather than to be fast. The equivalence tests against the `fla` GPU kernels are written but have not been run yet ([#29](https://github.com/sourav-dhar/attention-variants-lab/issues/29)).
- **Experiments** have not run, and recall evaluation (MQAR and passkey scoring) and benchmarks are planned.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```bash
uv sync                       # install dependencies
make test                     # unit, integration and regression tests
uv run python -m attnlab.train --config configs/smoke.yaml --set results_dir=$(mktemp -d)
```

The last command trains a 2-layer model on a tiny committed corpus for 40 CPU steps (a few seconds) and prints the path of the results JSON.

## Development

```bash
make setup        # install dependencies and git hooks
make lint         # ruff check + format check
make typecheck    # mypy
make test         # unit + integration + regression tests
make cov          # tests with a coverage report
make help         # list every target
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch naming, test tiers and how a new variant ships.
