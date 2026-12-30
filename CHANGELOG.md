# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- E1 proxy seeds: the top 10 arms of the 4M leaderboard get a third Proxy-S seed, seed 2
  (`configs/e1_arms.yaml`), to firm up the seed-noise estimate and the tie threshold; Proxy-M
  stays at seed 0. An arm's `seeds` may now be a mapping per scale (`{s: [0, 1, 2]}`), a scale it
  leaves out keeping the scale's list. `scripts/e1_proxy_tables.py` uses a third seed once its
  result exists, pooling the seed standard deviation by degrees of freedom. Until then the summary
  names the planned runs that have no result, with a failure record's reason if there is one; its
  header now says whether `src/` differs between the result commits (#11).
- E1 proxy LR grid: 8e-3 and then 1.6e-2 added (`configs/e1_arms.yaml`). With 1e-3, 2e-3 and
  4e-3, the softmax, window and recurrent families chose 4e-3 at the grid's top edge; with 8e-3,
  recurrent improved again (4.800 to 4.730) and sat at the new edge (#11).

### Fixed

- The GPU equivalence tests against flash-linear-attention now compile Triton's float32 dot
  products in IEEE float32 (`TRITON_F32_DEFAULT=ieee`) instead of TF32, which put float32
  `linear_attn` up to 9.3e-3 off a float64 reference (#29).

### Added

- E1 third seed and 30M check (#11): seed 2 at 4M for the 10 arms that led after seeds 0 and 1
  (one run, `mha_shaw`, was retried after a macOS Metal compiler outage), and six one-seed runs on
  the 30M base model on Modal (`results/e1_confirm_30m/`: `mha`, `gqa`, `gated_attention`,
  `sliding_window`, `streaming_sink` and `gated_deltanet`, at the 4M LR choice x 256/512). The
  summary now uses three seeds for those 10, adds a 30M section (the six span less than the 4M tie
  threshold, so no order is established) and a post-hoc Welch t-test of the 4M leader against its
  tie group, labelled as decided after seeing the data. These supersede the two-seed numbers in
  the entry below.
- E1 proxy results from that phase (#11): the result files under `results/e1_proxy_s/` (28 arms
  at 4M, and the LR sweep) and `results/e1_proxy_m/` (8 arms at 13M), and
  `results/e1_proxy/SUMMARY.md`, written from them by `scripts/e1_proxy_tables.py` (`--check`
  fails if it is stale): the 4M leaderboard, the tie groups, the LR sweep and the 13M rank
  check. These are proxy-scale numbers from a Mac, not results for the 30M base model.
- E1 proxy phase, the breadth benchmark run for free on a Mac (#11): `configs/e1_proxy_s.yaml`
  (3.8M non-embedding parameters, 25M tokens) and `configs/e1_proxy_m.yaml` (12.8M, 50M);
  `configs/e1_arms.yaml`, the 28 arms with their LR grid, family representatives and seeds; and
  `scripts/run_sweep.py`, a resumable local sweep runner. It skips finished runs, picks each
  family's LR from the sweep's result files, refuses a tree with uncommitted code, records
  failed and diverged runs, and keeps smoke runs under a separate experiment name. Proxy-S
  runs seeds 0 and 1 (KDA seed 0 only), Proxy-M seed 0 only, and the slow arms run last. The
  design doc (§6.1) describes the phase.
- Sweep restarts are guarded: a diverged run is not launched again until its record is deleted;
  an interrupted run resumes only at the commit that started it; an existing result is rejected
  if the data on disk differs; a fresh result is checked before its checkpoints are cut down;
  and a per-run `flock` keeps two processes from working on one run.
- Checkpoints: `slim_checkpoint` rewrites a finished run's checkpoint to its weights, config
  and step (about a third of the size), and the sweep runner applies it once a run has its
  result. Resuming from a slimmed checkpoint is refused with a clear error.
- A modified tracked file under `results/` or `logs/` no longer marks a run `git_dirty`: run
  outputs do not change what a run executes.
- `scripts/modal_gpu_tests.py` runs the `gpu`-marked tests (the flash-linear-attention
  equivalence checks) on one Modal H100: one attempt, at most 15 minutes (#29).
- README figures, generated from the repository's own mixers, caches and knowledge-base
  registry by `scripts/make_figures.py` (`make figures`): a hero animation of the allowed-key
  matrices, a launch-date timeline, one decode animation per family (softmax, latent, window,
  state, sparse) and a matrix-flow diagram of one attention layer. Each comes in a light and a
  dark variant. The `figures` dependency group (matplotlib, pillow) is separate from the
  runtime dependencies.
- Evaluation: `attnlab.eval.recall` with `mqar_accuracy` (argmax accuracy over the labelled answer
  positions of any MQAR batches) and `passkey_accuracy` (greedy passkey retrieval per length and
  needle depth, exact token match; `on_error="record"` returns a row with `accuracy: None` and the
  error for a cell the model cannot run, such as a length past a learned position table, instead
  of aborting the sweep); `attnlab.data.synthetic.MQARBatches` serves MQAR training and
  validation batches as a pure function of `(seed, step)` (#39).
- Training: `data.source: mqar` (with `data.mqar_kv_pairs`, and no `data.data_dir`) trains the
  loop on synthetic multi-query associative recall and records `metrics.mqar_accuracy` at the end
  of the run; `configs/mqar_smoke.yaml` is a seconds-long example. `data.data_dir` is now
  optional in the config (required for the default `source: shards`), and the data source is a
  small `BatchSource` protocol that both the shard loader and `MQARBatches` satisfy (#39).
- Training: `train()` takes `git=` so a remote container without `.git` records the commit the
  launcher read; every history entry gains `train_seconds` (cumulative training time, `null` at
  step 0) and `metrics.device_name` records the CUDA device, both required in the results JSON.
  The new `attnlab.train.calibrate` turns a short run into steady tokens per second and a
  projected cost for a token budget, at the Modal H100 price from the design doc (#54).
- `scripts/modal_train.py`: runs a config on one Modal H100 with a volume for data, results and
  checkpoints. Retries resume from the latest checkpoint with identical arguments and one pinned
  commit; a dirty tree, a config typo, a local `init_from` or an existing local result is refused
  before any remote call; `--calibrate` runs about 200 steps and reports tokens per second and
  the projected cost of a token budget. Failures a retry cannot fix (a diverged run, a run name
  already on the volume, a config or data error) are returned as `{"status": "failed", ...}` so
  Modal does not retry them, and the launcher exits with status 1; only infrastructure errors are
  retried. A calibration's result is saved under `results/_calibration/<experiment>/`, and the
  local copy of a remote result carries `"remote_paths": true` because its config names paths on
  the volume. It is tested on CPU with a fake `modal` package (#54).
- Modal runner cost bounds: training is limited to 90 minutes per attempt and 2 retries (worst case
  about 19.3 USD), the calibration is its own function with 30 minutes and no retry (worst case
  about 2.1 USD), a real run without `train.checkpoint_every` between 1 and `max_steps - 1` is
  refused (a retry would restart at step 0), and the calibration budget defaults to the config's
  own token count and reports the mixer it measured (#54).
- Training: a non-finite loss or gradient raises `DivergedError` (still a `RuntimeError`, with the
  `step` attribute), so a launcher can tell a diverged run from other runtime failures (#54).
### Changed

- Evaluation: `validation_loss` now averages over labelled positions only (targets of `-100` are
  skipped and left out of the divisor; it used to divide by every position) and raises when no
  position is labelled; text runs are unaffected (#39).
- Data: `scripts/prepare_fineweb_edu.py` reads FineWeb-Edu at a pinned dataset commit and records
  the source (dataset, config, revision) in `meta.json`; `write_shard` refuses non-integer
  arrays; `meta_sha256` hashes `meta.json` so a run can name the dataset it used (#40).
- Results: the run-result JSON is schema version 2. It adds `numpy_version`,
  `data_meta_sha256`, and `metrics.num_embedding_params` and `metrics.num_non_embedding_params`
  (`num_params` stays the total); `DecoderLM` gains `num_embedding_params()` and
  `num_non_embedding_params()`. No result file existed under version 1 (#40).
### Changed

- Weight decay now follows an explicit rule: it applies to the weights of linear and convolution
  projections only. The token embedding (also the tied output head), position tables, gate and
  decay parameters, sink logits, biases and norm gains are not decayed. The new config switch
  `optim.decay_token_embedding` (default `false`) decays the token embedding when set, so every
  results file states the choice (#42).
- Training: the loop now stops at the first update whose training loss or global gradient norm is
  not finite, before `optimizer.step()` (it used to check the loss only at evaluation steps and
  never the gradients); the error names the step and the last checkpoint written. Each history
  entry gains `train_loss_avg`, the mean training loss over the updates since the previous entry,
  and `metrics.final_train_loss_avg` records the last one (#38).
- Checkpoints: a checkpoint now also stores the training loop's state (`loop_state`);
  `restore_training()` returns it with the step and saved config, `latest_checkpoint()` finds the
  file to resume from, and the new `train.keep_last_checkpoints` keeps only the newest periodic
  checkpoints (`0` keeps all) (#25).
- Training: `train.resume_from` (CLI `--resume PATH|latest`) continues an interrupted run from a
  checkpoint with the same final numbers, including from the middle of an eval window; a
  checkpoint saved from a different config is refused with the first differing key before any
  update. `train()` takes an `on_checkpoint` callback, and the results JSON gains a required
  top-level `resumes` list (empty for an uninterrupted run) whose entries record the git commit,
  dirty flag and data hash of the session that resumed; pruning never deletes the checkpoint just
  written, and a checkpoint saved without loop state is refused with a clear error (#25).
- Configs: `configs/e1_base.yaml`, the E1 base model: d 512, 8 layers, 8 heads of 64, SwiGLU 1,792,
  about 30.4M non-embedding parameters (30,417,408; 56,148,992 with the tied embedding), and 1,526
  updates of 65,536 tokens (about 100M). It writes `optim.decay_token_embedding: false` explicitly
  and never sets a mixer `impl`, so every softmax arm runs the reference softmax and GPU speeds
  compare like with like. The results JSON gains the required `metrics.softmax_impls` (sorted
  distinct `impl` of the model's mixers, from the new `DecoderLM.softmax_impls()`) (#53).

## [0.2.0] - 2026-12-19

v0.1.0 (the scaffold and the knowledge base) was never tagged, so the first release, v0.2.0,
includes both.

### Added

- Summary: 21 token mixers and 11 positional schemes, written from scratch and tested on CPU
  (each against an independent naive reference, with seeded golden outputs); a pre-norm decoder
  harness with hybrid layer schedules; the DroPE and RoPE-extension transforms; a data pipeline,
  training loop and results schema; and a knowledge base of 75 mechanisms. What is not built or
  reduced (CSA without HCA, FP8/FP4 and the grouped output projection; DSA, NSA and MoBA defaults
  scaled to the 1,024-token context) is listed in the README. The GPU equivalence tests against
  the `fla` kernels are written but not run yet (#29), and no experiment has run.
- Knowledge base: a registry of 75 mechanisms (`knowledge_base/registry/`, three eras) with a
  primary-source launch date for each, one note per mechanism (the problem it answered, its
  cost, complexity and sources), and errata for course claims that did not check out. The index
  `knowledge_base/README.md` is generated by `scripts/build_kb_index.py`, and CI fails if it is
  out of date. `scripts/verify_kb_dates.py` re-checks dates, titles and first authors against
  the arXiv API; a weekly workflow (`verify-dates.yml`) runs it. `attnlab.kb` loads and
  validates the registry.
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
  over each query's `k` highest-scoring causal keys); `topk` narrows the mask through the `MHA`
  `_refine_mask` hook, for selections that depend on the scores (the identity by default).
- Hybrid layer patterns: `ModelConfig.pattern` (for example `DDDGDDDG`, `D` = Gated DeltaNet,
  `G` = grouped-query attention) with per-symbol mixer maps, kwargs and positional schemes, and
  `schedule_cache_table` / `scripts/schedule_cache_table.py`, which report the KV and
  recurrent-state bytes of each schedule per context length (pinned by hand-computed regression
  numbers).
- RoPE length extension: position interpolation (`rope_pi`), NTK-aware scaling (`rope_ntk`),
  dynamic NTK (`rope_dynamic_ntk`) and YaRN (`rope_yarn`, the per-dimension frequency ramp plus
  the `0.1 ln(s) + 1` attention temperature), each a RoPE subclass, and
  `extend_context(model, method, scale=..., original_len=...)` (`method` is `pi`, `ntk`,
  `dynamic_ntk` or `yarn`, naming the schemes above), which swaps them into a trained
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
  et al.); it is the `MHA` `output_gate` option (off by default, where the computation is
  unchanged) switched on by the mixer.
- Differential attention (`diff`): two softmax maps per head subtracted with a learned, layer-
  shared `lambda` (re-parameterised, initialised from the layer index), per-head RMSNorm and the
  fixed `(1 - lambda_init)` output scale (Ye et al.); the mixer overrides the `MHA` `_attend`
  hook (a single softmax attention by default) to combine the two maps.
- DeepSeek sparse attention (`dsa`): a lightning indexer (ReLU-scored, shared key, detached
  input) selects each query's top-k keys; the indexer is trained by a KL loss to the main
  attention (`aux_loss`), with an optional dense warm-up (`TrainConfig.indexer_warmup_steps`,
  `set_dense_warmup`) and a key-only indexer cache beside the KV cache. It selects keys
  through `MHA._refine_mask`, which receives the layer input, the query positions and the
  cache, and may write its own cache.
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

[Unreleased]: https://github.com/sourav-dhar/attention-variants-lab/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/sourav-dhar/attention-variants-lab/releases/tag/v0.2.0
