# Differential Transformer (DIFF attention)

Page numbers are PDF pages of arXiv v2 (2410.05258).

## Citation
Tianzhu Ye, Li Dong, Yuqing Xia, Yutao Sun, Yi Zhu, Gao Huang, Furu Wei. "Differential Transformer." arXiv:2410.05258, v1 2024-10-07. Venue: ICLR 2025, oral (arXiv comment: "Accepted as an Oral Presentation at ICLR 2025").

## The problem at that moment
Softmax attention gives every token non-zero weight, so a share of probability mass lands on irrelevant context ("attention noise"), which the authors tie to poor retrieval and hallucination (p. 1-2). Earlier fixes were sparsity or sinks; this paper cancels the noise by subtraction.

## Mechanism
Plain words: compute two softmax attention maps from two halves of the queries and keys, and subtract the second (scaled by a learned `lambda`) from the first, like a differential amplifier cancelling common-mode noise (p. 2).

For input `X in R^{N x d_model}`, with `W^Q, W^K, W^V in R^{d_model x 2d}` and the projected Q, K split into `[Q1; Q2], [K1; K2]` (each `N x d`), `V in R^{N x 2d}`:

- `DiffAttn(X) = ( softmax(Q1 K1^T / sqrt(d)) - lambda softmax(Q2 K2^T / sqrt(d)) ) V` (eq. 1, p. 2)
- `lambda = exp(lambda_q1 . lambda_k1) - exp(lambda_q2 . lambda_k2) + lambda_init`, learnable vectors in `R^d` (eq. 2, p. 2)
- `lambda_init = 0.8 - 0.6 exp(-0.3 (l - 1))`, with l the layer index starting at 1 (p. 2)
- Multi-head: `head_i = (1 - lambda_init) . LN(DiffAttn(X; W_i^Q, W_i^K, W_i^V, lambda))`, `MultiHead = Concat(head_1..head_h) W^O` (eq. 3, p. 3). `LN` is RMSNorm applied per head. `lambda` is shared across heads within a layer. Heads: `h = d_model / 2d`, so parameters and FLOPs match a standard Transformer.

## Complexity
- Training: two softmax maps per head instead of one, but with half as many heads at the same d_model; the paper aligns FLOPs and parameters with the baseline (p. 3). Attention score cost is still `O(T^2)` in T.
- Decode KV cache: same as MHA at equal d_model (my arithmetic: h heads of K at width 2d and V at width 2d gives `2 * d_model` elements per layer per token). No cache saving.

## What it buys / what it costs
Buys: higher retrieval accuracy in distracting context; the paper reports 30% accuracy gap at N = 6 needles, R = 2 queries in 4K context (Table 2, p. 6); attention to the answer span 0.27-0.40 versus 0.03-0.09 for the Transformer, noise 0.01-0.02 versus 0.49-0.54 (Table 3, p. 7); scaling: matches Transformer with about 65% of parameters or tokens (Figure 3, p. 5).
Costs: two softmax maps (extra memory traffic unless fused); extra GroupNorm; the shared `lambda` reparameterisation is delicate; no inference-memory benefit; most evidence is from the authors' 3B/1T-token runs.

## When I would pick it
When retrieval from noisy long context and hallucination matter more than raw throughput, and you can afford to retrain the attention layers.

## Implementation notes for our PyTorch reproduction
- 3B setup (p. 4): hidden 3072, 28 layers, head dim d = 128, 24 heads for Transformer and 12 for DIFF, total about 2.8B parameters, sequence length 4096, batch 4M tokens, 1T tokens, AdamW (0.9, 0.95), peak LR 3.2e-4, 1000 warm-up steps decaying linearly to 1.28e-5, `tiktoken cl100k_base`.
- Scaling runs (p. 5): 830M to 13.1B, sequence length 2048, batch 0.25M, 40K steps; LLaMA-style baseline with RMSNorm, SwiGLU, no bias.
- Ablations, 1.4B models (Table 6, p. 10): validation loss Transformer 3.087, DIFF 3.062, DIFF without GroupNorm 3.122 (training instability), DIFF with constant `lambda_init` 0.8 or 0.5 gives 3.065 / 3.066 (so the exponential per-layer schedule is only marginally better). The fixed `(1 - lambda_init)` multiplier after the head norm aligns gradient flow with a Transformer (p. 3).

## Reported results worth reproducing
- DIFF-3B versus StableLM-3B-4E1T-style baselines on the LM Eval Harness (Table 1, p. 4); the numeric columns did not extract cleanly from the text layer, so read them from the PDF page before quoting.
- 6.8B DIFF matches 11B Transformer (62.2% of parameters); 160B tokens matches 251B (63.7%) (p. 5).
- Multi-needle retrieval at 64K (Figure 5, p. 6).

## Connections
Conceptual neighbour of `gated-attention` (both change the post-softmax signal, both reduce attention sinks); orthogonal to MLA/GQA (cache) and to sparse methods. Shares the headwise-norm idea with RetNet/GroupNorm designs.
