# Attention Variants Lab

[![CI](https://github.com/sourav-dhar/attention-variants-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/sourav-dhar/attention-variants-lab/actions/workflows/ci.yml)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/hero-dark.gif">
    <img alt="A 16 by 16 grid of queries against keys that changes shape from one attention mechanism to the next, in launch order: full causal attention (2017), Sparse Transformer, top-k, a fixed-size state tile for linear attention, sliding window, StreamingLLM, NSA, MoBA, DSA and CSA. Each frame names the mechanism, its year and its trade-off." src="assets/readme/hero-light.gif" width="800">
  </picture>
</p>

Every major attention mechanism from 2017 to today, implemented from scratch in PyTorch and tested, with a [knowledge base](knowledge_base/README.md) that lays them out in the order the field invented them, each date checked against its primary source. Each mixer is a short, readable reference with a decode cache whose size is checked against its formula, so you can see what a mechanism reads, what it keeps in memory and what it gives up. Controlled experiments that compare them are planned and in progress: [proxy-scale runs on a Mac and a one-seed 30M check on cloud GPUs](#e1-results-4m-13m-and-30m) are done, and the full sweep at 30M has not run.

<sub>The grids above are the allowed-key matrices of this repo's own mixers on a 16-token input, shown in launch order; the years come from the knowledge-base registry.</sub>

## The field, by launch date

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/timeline-dark.svg">
  <img alt="A timeline from 2017 to 2026 of the mechanisms implemented in this lab, coloured by family, with positional schemes below the axis. Bands show what the field was optimising: exactness, decode memory, length, the return of recurrent state, sparsity and compression." src="assets/readme/timeline-light.svg" width="100%">
</picture>

## How the families differ

The five animations below send one token at a time through the real mixers and caches, and print the live tensor shapes. Sizes are for an illustration with 6 query heads of size 64 (`configs/base_30m.yaml`; the E1 base model has 8), in bfloat16.

### Softmax: the cache grows

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/family-softmax-dark.gif">
  <img alt="The KV cache of MHA, GQA and MQA growing by one row per token, with rows coloured by key/value head." src="assets/readme/family-softmax-light.gif" width="800">
</picture>

Softmax attention keeps a key and a value for every past token, so its cache grows by one row per token and every later query reads all of it. Sharing key/value heads shrinks each row: 1,536 bytes per token and layer for MHA, 512 for GQA with two KV heads, 256 for MQA.

### Latent: cache a compressed vector

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/family-latent-dark.gif">
  <img alt="MHA caches keys and values for six heads while MLA caches one latent plus a shared rotary key, 576 bytes against 1,536 per token." src="assets/readme/family-latent-light.gif" width="800">
</picture>

MLA keeps every head distinct but caches one compressed latent plus one shared rotary key per token: 576 bytes against 1,536 for MHA at these shapes. The per-head keys and values are rebuilt from the latent when needed, so the saving is in the cache and not in the compute.

### Window: a ring buffer that wraps

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/family-window-dark.gif">
  <img alt="A sliding-window ring buffer overwriting its oldest slot as tokens arrive, next to StreamingLLM with four pinned sink slots." src="assets/readme/family-window-light.gif" width="800">
</picture>

A sliding window reads only the last W keys, so its cache is a ring buffer that stops growing once it is full, at the cost of everything older. StreamingLLM pins the first few tokens as sinks next to the window, which keeps attention stable on a long stream but still forgets what fell out.

### State: a fixed matrix

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/family-state-dark.gif">
  <img alt="Additive linear attention adds a repeated key's value to its state row, giving 95, while the delta rule overwrites it and reads 55." src="assets/readme/family-state-light.gif" width="800">
</picture>

Linear attention, GLA, DeltaNet and KDA fold the past into one fixed-size state that each token updates in place, so decode memory does not grow. Additive updates pile up (40, then 55 under the same key reads 95); the delta rule subtracts what the state already predicts and overwrites (it reads 55). The numbers come from the repo's own delta-rule test.

### Sparse: score the blocks, read the best

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/family-sparse-dark.gif">
  <img alt="MoBA scores key blocks with a mean-pooled gate and NSA ranks them by its compressed branch; each query reads only the chosen blocks." src="assets/readme/family-sparse-light.gif" width="800">
</picture>

MoBA, NSA, DSA and CSA let the content choose what each query reads: a block gate, a compressed branch or an indexer scores candidates and only the best are attended. The picture uses random seed-0 weights, so it shows the rule at work, not what a trained model would pick; the decode cache of MoBA, NSA and DSA does not shrink, because a later query may need any earlier key.

## One layer, step by step

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/matrix-flow-dark.svg">
  <img alt="The path of a token through one attention layer: x, the projections W_q, W_k and W_v, Q, K and V with their shapes, scores, mask, softmax, the weighted sum with V, merging heads and W_o. Callouts show where GQA, MLA, sliding-window and sparse masks, key-selecting mechanisms and linear state change the picture." src="assets/readme/matrix-flow-light.svg" width="100%">
</picture>

Figures are generated by `make figures` from this repo's own code and registry (`scripts/make_figures.py`), so they can be regenerated at any time. The `figures` dependency group holds the two extra packages it needs.

## Status

v0.2.0: 21 token mixers and 11 positional schemes are implemented and tested on CPU, with a decoder harness, a training loop and hybrid layer schedules. The first proxy-scale results and a one-seed 30M check are below. The full sweep at 30M, with several seeds, has not run, and no order among mechanisms is claimed for the 30M base model.

### E1 results (4M, 13M and 30M)

**Read each number with its scale.** 4M and 13M are proxy scales, not the 30M base model: 3.8M and 12.8M non-embedding parameters, trained on a Mac (MPS), with three seeds at 4M for the 10 arms that led after seeds 0 and 1, two for the others (one for `kda`) and one at 13M. The 30M check is the base model (30.4M non-embedding parameters in `mha`), one seed per arm on Modal GPUs. The tables, the tie rule and the caveats are in [`results/e1_proxy/SUMMARY.md`](results/e1_proxy/SUMMARY.md).

`gated_deltanet` has the lowest mean validation loss of the 28 arms at 4M (4.729), but its lead over `sliding_window` (4.803) and `streaming_sink` (4.815) is inside the tie threshold, twice the pooled seed standard deviation (0.096). It is also about 7% larger than `mha` and `sliding_window` in non-embedding parameters (4.09M against 3.80M at 4M, 13.77M against 12.83M at 13M), and it was the recurrent family's representative, so that family's LR was tuned on it.

A secondary, **post-hoc** Welch test, chosen after seeing the data and not replacing the tie rule, gives `gated_deltanet` against `sliding_window` p = 0.006 and against `streaming_sink` p = 0.053 (not below 0.05); both are uncorrected, with three seeds each.

The 8 arms repeated at 13M keep a similar order (Spearman rho 0.929), but 13M has one seed and so no seed spread: its top four (4.306 to 4.382) lie within the 4M tie threshold, so their order is unresolved.

At 30M, six arms (`mha`, `gqa`, `gated_attention`, `sliding_window`, `streaming_sink`, `gated_deltanet`) finish within 0.080 of each other (4.012 to 4.091), less than the 4M tie threshold, at one seed: **this check does not establish an order among them**. `gated_attention` (4.012) and `gated_deltanet` (4.027) have the two lowest losses and are also the two largest models (+6.9% and +7.3% non-embedding parameters against `mha`). The rank correlation with 4M over these six is weak (Spearman rho 0.429).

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
- **No optimised kernels.** Every mixer is a readable reference implementation, built to show the numerics rather than to be fast. The equivalence tests against the `fla` GPU kernels passed 9/9 on an H100 on 2026-12-26 ([#29](https://github.com/sourav-dhar/attention-variants-lab/issues/29)); they are skipped without a CUDA device.
- **The full sweep at 30M** has not run. So far there are the [proxy-scale results and a one-seed 30M check of six arms](#e1-results-4m-13m-and-30m). The recall scorers (MQAR and passkey accuracy) exist and are tested on small models, and the training loop can train on synthetic MQAR; the benchmarks are planned.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer.

```bash
uv sync                       # install dependencies
make test                     # unit, integration and regression tests
uv run python -m attnlab.train --config configs/smoke.yaml --set results_dir=$(mktemp -d)
```

The last command trains a 2-layer model on a tiny committed corpus for 40 CPU steps (a few seconds) and prints the path of the results JSON. A run that was interrupted continues from its newest checkpoint with the same command plus `--resume latest`, and finishes with the numbers the uninterrupted run would have had.

## Development

```bash
make setup        # install dependencies and git hooks
make lint         # ruff check + format check
make typecheck    # mypy
make test         # unit + integration + regression tests
make cov          # tests with a coverage report
make figures      # regenerate the README figures (needs the figures dependency group)
make help         # list every target
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch naming, test tiers and how a new variant ships.

Part of [Dahara AI Labs](https://daharalabs.com), an independent AI research lab. Read about [this project on the lab's site](https://daharalabs.com/work/attention-variants-lab/).
