# LightningLM (course "V4"): DDDG DeltaNet / sparse schedule and Memory Stream

Page numbers are PDF pages of arXiv 2606.07404 v1. This is a course-internal model, but a public primary source exists (below). The course lesson calls it "LightningLM V4"; the public paper calls the family "LightningLM 0.1V". Do not confuse it with DeepSeek-V4 (`deepseek-v4-csa`).

## Citation
Rohan Shravan (The School of AI, Bengaluru). "Reversible Foundations: Training a 120B Sparse MoE through State-Preserving Scaling." Technical report, arXiv:2606.07404, v1 2026-06-05 (arXiv API; the PDF itself is dated June 8, 2026, a three-day difference I could not explain). Code: https://github.com/The-School-of-AI/LLM. Weights: HF `theschoolofai/LightningLM-0.1V-{2B, 5B-MoE, 9B-MoE, 120B-MoE}` (repos created 2026-05-25). The course reference is `ERA-V5-Complete-Course/session-08-modern-attention-variants/lesson.md`, sections 9, 13, 14. Venue: none.

## The problem at that moment
Training a 100B+ sparse MoE on one 8-GPU node needs constant activation memory and cheap long-context state; a purely quadratic stack does not fit (abstract, p. 1).

## Mechanism
Plain words: a repeating 8-layer motif `D D D G D D D G`: D = gated linear attention (DeltaNet family), G = learnable top-k sparse attention (GSA). A fixed-size Memory Stream vector crosses chunk boundaries. Three recurrences at three scales (p. 8): token (Gated DeltaNet matrix state), layer (mHC doubly-stochastic mixing across 4 streams) and chunk (Memory Stream).

- Backbone (Table 1, p. 7): residual width 4096, vocabulary 131,072, DeltaNet 32 heads x head dim 128, GSA 16 heads x head dim 256, multi-token prediction at t+2 with weight 0.3.
- G-layer top-k with per-token adaptive budget (p. 9): `k(t) = clip( k_base . var(t) / var_EMA , k_min, k_max )` with `k_base = 128`, `k_min = 32`, `k_max = 256`; `var(t)` is the per-token variance of indexer match logits and `var_EMA` a running average (momentum 0.99). `k_max` was cut from 1024 to 256 to limit atomic-add contention in the backward kernel; at 4096 context that is about 0.8% of keys for easy tokens, at most about 6%.
- Memory Stream (p. 8): `x_inject = x + lambda_r . g_t . LN(m_prev)`, `m_out = stop_grad(h_main[:, T-1, :])`; one 4096-vector per sequence (O(1)); `lambda_r` initialised near 0.078 (softplus of -2.5), `g_t in [0,1]` a per-token content gate; at the end of 2B training `lambda_r` is about 0.391 and the average injected magnitude is about 6% of the chunk embedding (0.391 x 0.5 x 0.295 = 0.058).
- DroPE before annealing (Sec. 5.3, p. 16-17): drop the rotary encoding mid-9B stage, recalibrate at the original context, add QKNorm; replication of Gelberg et al. in a DeltaNet/sparse hybrid.

## Complexity
- D layers (6 of every 8): constant matrix state per head. G layers (2 of every 8): KV cache grows with context; sparse top-k keeps per-query reads at most 256.
- Depth schedule (Table 5, p. 11): 2B/5B models have 8 layers (6:2 D:G); 9B and 120B have 20 layers (15:5).

## What it buys / what it costs
Buys: a 120B MoE (118.67B stored, 5.93B active, 460 routed experts, top-12) trained on a single eight-GPU node, training loss 1.78 at 120B (abstract, p. 1).
Costs: the authors call the paper "a systems and experience report rather than a benchmark paper" (abstract); the D:G ratio is a design choice, not an ablated optimum (the course lesson says the same); the DroPE long-context reach is "reported ... as theoretical for this model rather than measured" (p. 17).

## When I would pick it
As a small-scale reference for an interleaved linear/sparse hybrid with a trivial cross-chunk state, not as evidence about frontier quality.

## Implementation notes for our PyTorch reproduction
- Motif `DDDGDDDG`; D-layer = gated delta rule (`gated-deltanet`); G-layer = indexer + variance-adaptive top-k (`dsa`-style).
- Memory Stream: detach last-token hidden state, inject with learned scalar and gate before stream expansion.
- Production models were trained and evaluated at 4K and 8K context (p. 17).
- Growth rules (depth 8 to 20, experts 20 to 460): the paper's Sections 5-6.

## Reported results worth reproducing
- Table 5 (p. 11): parameter counts per stage; active per token 1.78B, 2.24B, 3.92B, 5.93B.
- Memory Stream trained values (p. 8).
- Depth-mapping sweep (Table 11, p. 16).

## Connections
Uses `gated-deltanet`, DSA-style sparse attention (`dsa`), `drope` (applied before annealing) and the critical-depth rule of `depth-delusion` (p. 11). Contrast `qwen3-next`, `kimi-linear` (3:1 hybrids with softmax/MLA).
