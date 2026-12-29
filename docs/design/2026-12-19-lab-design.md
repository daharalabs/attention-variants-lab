# Attention Variants Lab — design

Status: approved 2026-12-19 · owner: Sourav Dhar

## 1. Intent

Two reasons, in this order:

1. **Learn every modern attention mechanism by building it.** Reading papers and watching lectures is not enough; each mechanism gets a from-scratch PyTorch implementation that is tested against a reference, trained, and measured.
2. **Show the work publicly.** A repo, a GitHub Pages site and a LinkedIn post that a recruiter or ML engineer can read and trust: real experiments with seeds and controls, honest trade-offs, dates checked against primary sources, and normal engineering practice (issues, PRs, reviews, CI, releases).

The spine comes from the ERA V5 Session 8 assignment: present the mechanisms **in the order they were launched**, each as an answer to the bill the field faced at that moment (compute, KV memory, position, length), with **pros and cons written honestly** and **every date checked against the paper or release**.

## 2. Goals, non-goals, anti-goals

**Goals**
- ~25 mechanisms implemented in one shared decoder harness, each swappable by config.
- Every mechanism has: a readable reference implementation, a unit test against a naive formula, and (where a fast kernel exists) an equivalence test against it.
- A matched-budget breadth benchmark across all mechanisms (quality, length generalisation, recall, speed, KV memory).
- Three to four deep ablations answering open questions from the lesson (Section 16) plus a replication of *The Depth Delusion* (arXiv 2601.20994).
- A knowledge base: a verified-date registry plus a written note per paper.
- A GitHub Pages site: a chronological timeline, a companion page per mechanism (matrix-level token flow, code walk-through, trade-offs, our measured results), animations.
- An animated README that is kept up to date with results, and tagged releases.

**Non-goals**
- State-of-the-art results or large-scale pretraining. The point is controlled comparison at small scale, not a leaderboard against published models.
- Custom CUDA/Triton kernels. We use PyTorch SDPA and, on CUDA, `flash-linear-attention` kernels for speed; our own code is the readable reference.
- Mixture-of-Experts, tokenizer research or post-training.

**Anti-goals (would make this a failure even if it "works")**
- A date taken from memory or an agent without a primary source.
- A mechanism presented with only advantages.
- A ranking claimed from one seed, or a difference smaller than the seed noise presented as a win.
- Plots without the config, seed list and commit that produced them.
- Fake engagement: invented reviewers, padded issue threads, or results that were not run.

## 3. Constraints

- Hardware: Apple M6 / 32 GB for development, tests, synthetic tasks and small sweeps (measured: ~16.6K tok/s at 30M params, ~4.4K tok/s at 124M, bf16, MPS). Modal GPUs (H100 at $0.001192/s ≈ $4.29/h on 2026-12-18) for language-model sweeps. Kaggle free GPUs for overflow.
- Every paid run is priced before it starts; a ~$1 calibration run measures real throughput first.
- Commits use the GitHub noreply address and carry no AI attribution.

## 4. Approaches considered

| Approach | What it is | Trade-off |
|---|---|---|
| A. Breadth only | All mechanisms, one matched benchmark | Easy to compare; shallow, no research question |
| B. Depth only | Only the lesson's open questions, properly ablated | Strong research story; leaves most mechanisms untested |
| **C. Breadth + depth (chosen)** | The matched benchmark is the backbone; 3–4 deep ablations on top | Most work; gives both a leaderboard and findings |

Scale: **screen small, confirm big.** All sweeps at the small scale (Section 6.1); the top mechanisms re-run at ~125M to check the ranking survives. Sizes: ≈30M non-embedding parameters on ≈100M tokens for sweeps, ≈125M for the scale check (Section 11).

## 5. The mechanisms

Ordered by launch date (dates are filled from `knowledge_base/registry/*.yaml`, never by hand). Family in brackets.

Foundations and positions: scaled dot-product + causal mask + multi-head [exact-softmax], sinusoidal positions, learned absolute positions, relative position (Shaw), T5 relative bias, RoPE, ALiBi, NoPE (no positions, as a control).
KV-memory: MQA, GQA, MLA (compressed latent + decoupled RoPE).
Restricting what is read: sliding window, attention sinks (StreamingLLM; also gpt-oss style learned sink logit), strided/fixed sparse (Sparse Transformer), top-k, NSA (compressed + selected + sliding branches), DeepSeek sparse attention (lightning indexer + top-k), DeepSeek compressed sparse attention.
Fixed-size state: linear attention (elu+1 feature map), delta rule / DeltaNet, Gated DeltaNet, plus one of RetNet / GLA as the decay-gated baseline.
Length extension (applied to a trained RoPE model): Positional Interpolation, NTK-aware, dynamic NTK, YaRN, DroPE.
Hybrids: DeltaNet/Gated DeltaNet layers interleaved with softmax or sparse layers (`DDDGDDDG` and neighbours).
Additions beyond the course minimum (each with date, motivation, mechanism, cost): Differential attention, gated attention (output gate), MoBA, Kimi Delta Attention. Final list follows the knowledge base.

## 6. Experiments

All experiments share one harness: a pre-norm decoder (RMSNorm, SwiGLU, no biases, tied embeddings), GPT-2 tokenizer, FineWeb-Edu sample, AdamW, cosine schedule with warm-up. Only the token mixer and the positional scheme change between arms. Every run logs its config, seed, commit hash and metrics to `results/<experiment>/<run>.json`; tables and plots are generated from those files only.

### 6.1 E1 — Breadth benchmark (the backbone)

- **Arms:** every mechanism in Section 5 that is a token mixer or positional scheme (~20 arms).
- **Scale:** small model (≈30M non-embedding parameters), fixed token budget (≈100M), context 1,024 or 2,048, 2 seeds; top ~5 + baseline re-run at ≈125M as the scale check.
- **Fairness:** same width, depth, heads, tokens, schedule. Mechanisms that change the parameter count (MQA, GQA, MLA) report parameters next to loss; one param-matched control (MHA with smaller FFN) checks the confound. Learning rate: a 3-point sweep per family on one seed, then the best LR for both seeds.
- **Metrics:** validation loss at train length; loss vs. token position out to 4×–16× train length (length generalisation); MQAR accuracy; passkey retrieval; training tokens/s; decode tokens/s and **measured** KV/state bytes per token; peak memory.
- **Done when:** a leaderboard table with mean ± std over seeds, and a cost-vs-quality scatter (KV bytes/token vs. loss).

**Proxy phase (owner, 2026-12-24).** E1 runs first as free proxy runs on the Mac (Apple M6, MPS), in place of the full-size Modal batch.
- **Scales.** Proxy-S: d 256 × 4 layers, about 3.8M non-embedding parameters, 25M tokens per run, all 28 arms (`configs/e1_arms.yaml`). Proxy-M: d 384 × 6 layers, about 12.8M non-embedding parameters, 50M tokens per run, 8 of the arms. Context 1,024.
- **Learning rate and seeds.** At Proxy-S each family's representative is tried at 1e-3, 2e-3, 4e-3, 8e-3 and 1.6e-2 on seed 0 (8e-3 and then 1.6e-2 were added on 2026-12-26, each time a family chose the grid's top edge; the grid grows until every family's best LR is interior or the next point up diverges); the LR with the lowest final validation loss is used for the whole family, on seeds 0 and 1. The 10 arms with the lowest mean loss over those two seeds also run seed 2 (added 2026-12-30, owner-approved, to firm up the seed-noise estimate and the tie threshold). KDA runs seed 0 only (its pure-PyTorch kernels are far slower on MPS than the other arms). Proxy-M runs seed 0 only and is not swept: it uses the Proxy-S choice × 256/384 (the 1/width rule for Adam on hidden matrices).
- **Rank stability.** Proxy-M checks that the ranking holds as the model grows: report the Spearman rank correlation between the two scales over the arms run at both. With one seed at Proxy-M this checks the ordering; it carries no seed noise of its own.
- **Confirmation.** Later, and priced and approved like any paid run: the top 5 plus the MHA baseline at 30M on Modal, one seed. One seed checks the proxy ranking; it is not a ranking of its own (Section 2).
- **Labelling.** Every reported number names its scale, and arms within seed noise of each other are reported as ties. A number from a single seed is labelled as one.

### 6.2 E2 — The Depth Delusion, replicated

The paper claims a critical depth `D_crit ≈ 2.43 · ln W` (also stated as `D_crit ∝ W^0.44`) beyond which adding layers raises loss. Its headline evidence at W = 512 is a 0.033-nat gap (16L 3.435 vs 24L 3.468) from a single seed, with the deeper model also 25% larger, and a partial recovery at 32L.

- **Grid:** W ∈ {256, 384, 512} × D ∈ {4, 8, 12, 16, 24, 32}, 3 seeds, fixed tokens.
- **Controls:** (a) param-matched pairs, holding parameters fixed while trading depth for width, to separate "deeper" from "bigger"; (b) the paper's gradient-persistence measurement τ(W), computed directly from per-layer gradient signal.
- **Extension (new question):** repeat the W = 384 depth sweep with Gated DeltaNet and with the `DDDG` hybrid. Does the critical depth move when the token mixer changes?
- **Honest limit:** the paper trains on 6.4B tokens per run; we use far fewer, so we test whether the effect exists in the low-budget regime, not their regime.
- **Done when:** loss-vs-depth curves per width with seed bands, fitted D_crit with a bootstrap interval, and a verdict: replicated / not replicated / inconclusive at our budget.

### 6.3 E3 — Depth schedule (lesson Section 16: "the schedule and its ratio")

- Hybrid stacks of Gated DeltaNet (D) and softmax or sparse attention (G) layers; G per 8 layers ∈ {0, 1, 2, 4, 8}; for G = 2, placement `DDDGDDDG` vs `GGDDDDDD` vs `DDDDDDGG`.
- Metrics: loss, MQAR, passkey, KV bytes/token. **Done when:** a Pareto plot of KV memory vs. quality with the V4 default marked.

### 6.4 E4 — Train short, then stretch (lesson Sections 9 and 17)

- Train a RoPE model at a short context (e.g. 512), then extend 8×–32× with PI, NTK-aware, dynamic NTK, YaRN (each with and without a short fine-tune) and DroPE (remove RoPE, recalibrate with a short low-LR phase, as described in arXiv 2512.12167). ALiBi and NoPE trained at the short length are the natural-extrapolation baselines.
- Metrics: loss vs. position out to 32×, passkey accuracy vs. length. **Done when:** a "defined is not proven" plot: where each method's quality actually breaks.

### 6.5 E5 — Recall vs. state size (runs on the Mac)

- MQAR (Zoology protocol): softmax, sliding window, linear attention, DeltaNet, Gated DeltaNet, MLA; sweep model width (state size) and number of key-value pairs.
- **Done when:** accuracy vs. state-size curves showing where fixed-state memory falls behind exact softmax, and how much the delta rule closes the gap.

### 6.6 E6 — Sparsity budget (lesson Section 16, optional if time allows)

- Top-k and indexer-based sparse attention with k ∈ {16, 32, 64, 128, 256} at long context. Metrics: passkey, loss, measured time.

## 7. Engineering

- `src/attnlab/attention/<mechanism>.py`: one module per mechanism, one shared interface (`forward(x, positions, cache) -> (y, cache)`), registered by name.
- Test tiers: **unit** (each mechanism against a naive formula; causality; shape and dtype; cache-vs-no-cache decode equivalence), **integration** (a 2-layer model trains for a few steps on CPU and loss drops; save/load round trip), **regression** (golden outputs for fixed seeds and inputs, so refactors cannot silently change numerics), **gpu** (equivalence with fast kernels; skipped in CI).
- CI on every PR (lint, typecheck, tests on 3.11 and 3.12). Work lands through issues → branches → PRs with a written review; experiment PRs carry their result files.
- Releases: `v0.1.0` scaffold + knowledge base · `v0.2.0` all mechanisms + tests · `v0.3.0` E1 results · `v0.4.0` ablations · `v1.0.0` site + full write-up.

## 8. Presentation

- **Knowledge base:** `knowledge_base/registry/*.yaml` (verified dates, sources, trade-offs) and `knowledge_base/notes/*.md`. PDFs stay local (licences), and the registry links to them.
- **Site (GitHub Pages):** a timeline in launch order, with the field's shifting priorities visible (exactness → decode memory → length → recurrent state returns → sparsity → compression). Each mechanism gets a companion page: the problem at that moment, the matrix-level token flow (Q, K, V shapes, what is stored per token), annotated code, buys/costs/pick-when, and our measured numbers. The visual style follows the explainers of Sebastian Raschka, Maarten Grootendorst and Vizuara: clean diagrams, shapes on every arrow.
- **README:** hero animation, timeline strip, a GIF per family, a live results table, and a sources section that names the source of every date.

## 9. Settled details (from the builder check)

- **Timing.** The course deadline (22 Aug 2026) has passed; this is a portfolio project. Target: foundation, mechanisms, tests, CI and site skeleton in the first night; sweeps run overnight; the write-up follows the results. The LinkedIn post is in scope: drafted here, published by the owner.
- **Source material.** The lesson, transcript and widgets live in the course repo at `ERA-V5-Complete-Course/session-08-modern-attention-variants/` (lesson Sections 9, 13, 16, 17 define E4, E3 and the open questions). "V4" in this doc means the course's own LightningLM V4, not DeepSeek: its schedule is `DDDGDDDG` (D = DeltaNet, G = sparse-attention layer), kept from 1.78B to 120B and never ablated.
- **E3's G layer (owner's call to change).** G = full causal softmax attention with GQA in the main grid, so the ablation isolates the D:G ratio; one extra arm repeats `DDDGDDDG` with sliding-window G layers to match V4 more closely.
- **Recall metrics (owner's call to change).** At the small scale, zero-shot passkey and MQAR on FineWeb-trained models are likely to sit at the floor. So E1's recall column comes from a separate Zoology-style synthetic MQAR training per arm (tiny models, minutes each, run on the Mac); passkey stays a zero-shot column, and a floor result is reported as a finding, not hidden.
- **Sources for newer mechanisms.** Citations for DeepSeek compressed sparse attention, Kimi Delta Attention and the rest come from the knowledge base. Any mechanism without a public, implementable description is dropped from the arm list and named in the README as excluded, with the reason.
- **Repo and reviews.** Public repo `sourav-dhar/attention-variants-lab`, MIT licence, created 2026-12-19. This is a solo project, so PR reviews are self-reviews, labelled as such in the review text. The process is the point: a written review, a CI gate and a linked issue for every change. Issues, PRs and merges into this repo go ahead without per-item approval. Release tags, the Pages launch and any public post wait for the owner's go.
- **Spend.** No paid run starts without the owner's approval of a priced batch. If budget runs short, the cut order is: E6 first, then the 125M scale check, then E3's placement arms. E1 and E2 are protected.

## 10. Left to the builder

- Site framework and animation tooling (they must deploy to GitHub Pages from CI and render the matrix-flow diagrams cleanly).
- Exact LR values, batch sizes and warm-up, within the fairness rules above.
- Which of RetNet / GLA joins as the decay-gated baseline.

## 11. Decisions (owner, 2026-12-19)

- **Design approved** as written above.
- **Compute:** the recommended plan. Sweeps use ≈30M-parameter models on ≈100M tokens each on Modal (estimate ~$40–60), and the top ~5 mechanisms plus the baseline re-run at ≈125M as the scale check (estimate ~$25–35). The Mac handles development, tests, E5 and the synthetic MQAR runs. Each paid batch is still priced and approved before it starts (Section 9).
- **Model size counts non-embedding parameters (owner, 2026-12-19).** With the GPT-2 vocabulary, a 30M-total model at d = 384 is about 19M of tied embedding and only about 10.6M in the layers where mechanisms differ. "≈30M" therefore means ≈30M non-embedding parameters. Per-token compute is roughly 3× the 30M-total model, so the E1 batch is re-priced before approval. Results report both counts.
- **E1 runs as a proxy phase first (owner, 2026-12-24).** Free Mac runs at two small scales (Section 6.1), then a paid 30M confirmation of the top 5 plus the baseline.
