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
- Sliding-window attention (`sliding_window`) with a ring-buffer KV cache that stops growing at
  the window, and its gpt-oss variant with a learned per-head sink logit
  (`sliding_window_sink`).
- StreamingLLM attention sinks (`streaming_sink`): the first `n_sink` tokens stay in the cache
  for good next to a rolling window, with keys cached un-rotated so positions can optionally
  be re-indexed inside the cache as in the paper's streaming mode.
- Decoder harness: a pre-norm `DecoderLM` (RMSNorm, SwiGLU, no biases, tied embeddings) whose
  layers each hold one token mixer chosen by name from the registry, so a mechanism is
  swapped in by changing a config line.
- Data pipeline: GPT-2 tokenizer wrapper, uint16 token shards with a metadata file, a
  deterministic shard loader, a tiny committed fixture corpus, and
  `scripts/prepare_fineweb_edu.py` (optional `data` extra).
- Synthetic recall tasks: Zoology-style multi-query associative recall (MQAR) and passkey
  retrieval generators.
- Evaluation helpers: validation loss, loss by position, decode throughput and measured
  cache bytes.
- Training loop: config-driven AdamW with a cosine schedule, checkpoints, a command-line
  entry point (`python -m attnlab.train`), and schema-validated run-result JSON; configs
  `configs/smoke.yaml` and `configs/base_30m.yaml`.
- Golden outputs: `tests/regression/golden/<mixer>.pt`, one seeded forward pass per
  registered mixer, regenerated only with `scripts/make_goldens.py`; CI prints the 15
  slowest tests (`--durations=15`) to keep the 3-minute test budget visible.
- Multi-head latent attention (`mla`): a cached latent plus a shared decoupled rotary key,
  with a naive full-sequence path and an absorbed-weight decode path that attends over the
  latents directly; cache bytes `(d_c + d_R) * T`.
- Additive absolute positions: fixed sinusoidal encodings (`sinusoidal`, defined past the
  training length) and a learned position table (`learned`, which raises past its length), plus
  a positional-scheme contract suite that builds a two-layer decoder for every registered
  scheme (shapes, causality, cached decode, bf16).
- Score-bias positions: ALiBi (`alibi`, fixed per-head distance slopes, with the released
  code's rule for head counts that are not a power of two), the T5 relative bias (`t5`, one
  learned scalar per head and log-spaced offset bucket, shared across layers) and Shaw relative
  positions (`shaw`, learned per-head key and value vectors per clipped offset, unique per
  layer).
- Shared kernels for fixed-size-state attention (`attention/_recurrent.py`): gated linear
  and delta-rule recurrences with their chunked forms (decay none, per head or per key
  channel), tested for exact equivalence with each other and with independent naive loops,
  including lengths that are not a multiple of the chunk and bf16 under strong decay.
- Linear attention with the `elu(x) + 1` feature map (`linear`) and gated linear attention
  (`gla`: per-key-channel, input-dependent decay and a swish output gate), both with a
  constant-size float32 decode state, plus the shared causal depthwise `ShortConv` with its
  decode state.
- DeltaNet (`deltanet`), Gated DeltaNet (`gated_deltanet`, scalar Mamba2-style decay per head)
  and Kimi Delta Attention (`kda`, low-rank decay per key channel and sigmoid output gate):
  delta-rule mixers with a short convolution on q, k and v and a constant-size decode state,
  checked against independent per-token loops of the papers' recurrences.
- Sparse Transformer strided and fixed patterns (`sparse_strided`, `sparse_fixed`: one local
  and one long-range pattern split across the heads) and naive top-k attention (`topk`: softmax
  over each query's `k` highest-scoring causal keys); `MHA` gains a `_refine_mask` hook, the
  identity by default, for selections that depend on the scores.
- Hybrid layer patterns: `ModelConfig.pattern` (for example `DDDGDDDG`, `D` = Gated DeltaNet,
  `G` = grouped-query attention) with per-symbol mixer maps, kwargs and positional schemes, and
  `schedule_cache_table` / `scripts/schedule_cache_table.py`, which report the KV and
  recurrent-state bytes of each schedule per context length (pinned by hand-computed regression
  numbers).
- RoPE length extension: position interpolation (`rope_pi`), NTK-aware scaling (`rope_ntk`),
  dynamic NTK (`rope_dynamic_ntk`) and YaRN (`rope_yarn`, the per-dimension frequency ramp plus
  the `0.1 ln(s) + 1` attention temperature), each a RoPE subclass, and
  `extend_context(model, method, scale=..., original_len=...)`, which swaps them into a trained
  model and updates its config so a saved checkpoint rebuilds the extended model. Dynamic NTK
  caches rotated keys, so its cached decode differs from the full forward by design.
- DroPE (`drop_positional`, `set_logit_scale`): replace every rotary layer of a trained model
  with `NoPE`, optionally insert unit-gain QK normalisation, and set the single inference
  logit scale (a new `logit_scale` option on the MHA family; it and `qk_norm` are recorded in
  the model config, so a saved checkpoint rebuilds the model). `RunConfig.transforms` (for
  example `[{name: drope, qk_norm: true}]`, or `extend_context`) applies such transforms after
  `init_from` is loaded, which is the recalibration hook for a RoPE checkpoint.
- Gated attention (`gated_attention`): softmax attention with the head-specific elementwise
  sigmoid gate on the attention output before the output projection (gate position G1 of Qiu
  et al.); `MHA` gains an `output_gate` option, off by default and numerically identical when
  off, that the mixer switches on.
- Differential attention (`diff`): two softmax maps per head subtracted with a learned, layer-
  shared `lambda` (re-parameterised, initialised from the layer index), per-head RMSNorm and the
  fixed `(1 - lambda_init)` output scale (Ye et al.); `MHA` gains an `_attend` hook, the single
  softmax attention by default, that the mixer overrides to combine the two maps.
- DeepSeek sparse attention (`dsa`): a lightning indexer (ReLU-scored, shared key, detached
  input) selects each query's top-k keys; the indexer is trained by a KL loss to the main
  attention (`aux_loss`), with an optional dense warm-up (`TrainConfig.indexer_warmup_steps`,
  `set_dense_warmup`) and a key-only indexer cache beside the KV cache. `MHA._refine_mask`
  now also receives the layer input, the query positions and the cache.
- Native sparse attention (`nsa`): a compressed branch (overlapping key/value blocks squeezed by
  a learned map), a selected branch (the top-n blocks scored by the compressed attention, shared
  by the query heads of a KV group) and a sliding-window branch, each with its own keys and
  values, mixed by a learned sigmoid gate. Selection-block scores sum the compressed-block
  scores whose spans overlap, the paper's prose rule (its printed eq. 9 indexing does not
  match). A mixer of its own, with a cache of two growing KV caches and a window ring.
- Mixture of block attention (`moba`): each query reads its own key block plus the best-scoring
  past blocks by inner product with the block's mean-pooled key, `top_k` blocks in all (the own
  block counts toward `top_k`); no extra parameters, the full KV cache, and exactly dense causal
  attention when a query has at most `top_k` causal blocks.
- DeepSeek-V4 compressed sparse attention (`csa`, reduced reference): a two-stream overlapping
  compressor squeezes every `m` tokens into one shared key/value entry, a lightning indexer
  (with its own compressor, trained by a DSA-style KL `aux_loss`, which the paper does not
  specify) picks the top-`k` entries, and one softmax with a learned sink runs over them and a
  window of recent raw tokens, with partial RoPE and an inverse rotation on the output. FP8/FP4
  storage, the grouped output projection and the paper's heavily compressed sibling (HCA) are
  not built.

[Unreleased]: https://github.com/sourav-dhar/attention-variants-lab/commits/main
