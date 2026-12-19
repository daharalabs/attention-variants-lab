# LLaMA: RoPE plus RMSNorm and SwiGLU in an open decoder (added entry)

## Citation
Touvron et al. (14 authors). "LLaMA: Open and Efficient Foundation Language Models." arXiv:2302.13971, v1 27 Feb 2023 (arXiv API `<published>`; first author Hugo Touvron). Technical report; no venue. This entry covers only the attention and position choices that every 2023 context-extension paper (PI, NTK, YaRN) had to work around.

## The problem at that moment
Strong open models were scarce; the goal was the best model at a given inference budget by training small models on more tokens (p. 1, following Hoffmann et al. 2022).

## Mechanism
Plain words: a standard decoder-only Transformer with three changes (p. 3): pre-normalisation with RMSNorm on the input of each sub-layer, SwiGLU feed-forward with hidden size `(2/3)*4d` instead of `4d` (the text prints "2 3 4d"), and rotary position embeddings (RoPE) at every layer instead of absolute embeddings. Attention is plain multi-head attention with a causal mask. The paper credits GPTNeo for the rotary choice.
RoPE as in the RoFormer note: `q_m^T k_n` depends on `m - n`; base 10000.

## Complexity
Training O(T^2 d) with an efficient causal attention that avoids storing attention weights and skips masked scores (Section 2.4, p. 4: the xformers causal multi-head attention, inspired by Rabe and Staats 2021 and using the backward of FlashAttention, does not store attention weights and skips masked scores). Decode KV cache per token per layer `2 * H * d_head * bytes` (MHA, no GQA at any size).

## What it buys / what it costs
Buys: a strong open base model (7B to 65B, 1.0T-1.4T tokens) whose RoPE made it the target of PI/NTK/YaRN.
Costs: a 2048-token context (as stated by the PI paper, p. 1: LLaMA inputs "must be fewer than 2048 tokens"); plain RoPE fails past it (perplexity above 10^3 in the PI paper, p. 3); MHA only, so the KV cache is the largest of the era.

## When I would pick it
As the reference decoder architecture for a from-scratch reproduction: RMSNorm + SwiGLU + RoPE + MHA, then swap in GQA, YaRN etc.

## Implementation notes for our PyTorch reproduction
- Table 2 (p. 3): 6.7B: d=4096, 32 heads, 32 layers, lr 3.0e-4, batch 4M tokens, 1.0T tokens; 13.0B: 5120, 40, 40, 3.0e-4, 4M, 1.0T; 32.5B: 6656, 52, 60, 1.5e-4, 4M, 1.4T; 65.2B: 8192, 64, 80, 1.5e-4, 4M, 1.4T.
- Optimiser (p. 4): AdamW beta1 0.9, beta2 0.95; cosine schedule to 10% of peak; weight decay 0.1; gradient clipping 1.0; 2,000 warm-up steps.
- RoPE at each layer, applied to q and k; base 10000 is the RoFormer default (this paper does not restate it).
- The 33B model is labelled 32.5B in Table 2.

## Reported results worth reproducing
- Training-loss curves for the four sizes (Fig. 1, p. 4): 7B/13B at 1.0T tokens, 33B/65B at 1.4T tokens, batch 4M tokens.
- Benchmark tables are in Section 3 and are not reproduced here.

## Connections
RoPE paper (2104.09864); GPT-J/GPT-NeoX introduced RoPE into open LLMs (per the ALiBi paper, p. 4, "popularized by ... GPT-J"). Followed by Llama 2 (4k context, GQA at 34B/70B), then PI, NTK-aware, YaRN and Code Llama.
