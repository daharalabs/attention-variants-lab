# T5 relative position bias (scalar logit bias with log-spaced buckets)

## Citation
- **Title:** Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer
- **Authors:** Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu
- **arXiv:** [1910.10683](https://arxiv.org/abs/1910.10683), v1 submitted 2019-10-23 (cached PDF is v4, 19 Sep 2023)
- **Venue:** Journal of Machine Learning Research 21 (2020) 1-67 (first page of the PDF: "Submitted 1/20; Revised 6/20; Published 6/20")

## The problem at that moment
Absolute position embeddings (sinusoidal or learned) fix a maximum length and treat every position as a distinct token-like input; Shaw et al. (2018) showed relative embeddings help but add a position-dependent vector into keys and values at a memory and speed cost. T5 needed a cheap, length-tolerant position signal for a large text-to-text encoder-decoder (p. 5).

## Mechanism
Plain words: drop position embeddings at the input. Inside every attention layer, add a **scalar** learned bias to each attention logit, chosen by the offset between the key and the query. Offsets are grouped into 32 buckets whose widths grow logarithmically up to offset 128; every larger offset shares the last bucket. Each head has its own bias per bucket, and the bias table is shared across all layers (p. 5).

$$\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\big(QK^\top+B\big)V,\qquad B^{(h)}_{ij}=b^{(h)}_{\mathrm{bucket}(j-i)}$$

Shapes: table `b [H, 32]` (one per model, shared across layers), bias `B [1, H, T, T]` broadcast over the batch, added to scores `[B, H, T, T]`. The paper states the construction in words only (p. 5): "each 'embedding' is simply a scalar that is added to the corresponding logit used for computing the attention weights". The exact bucket function (including bidirectional vs causal splits) is in the released code, not the paper; it is not reproduced here. Scaling note: the paper does not say whether `1/√d_k` is applied to `QKᵀ`; check the released code before reproducing numbers.

## Complexity
Compute O(T²·d) as the dense Transformer, with an extra `[H, T, T]` add per layer (computed once and reused across layers since the table is shared). Parameters: `H × 32` scalars in total. Decode KV cache: unchanged, `2·L·H·d_k·bytes`; keys are not position-modified, so cached K/V stay valid as the window slides.

## What it buys / what it costs
- Buys: tiny parameter cost; no maximum length by construction; relative bias keeps keys position-free so caches are reusable; works at 11B scale (the paper's largest models).
- Costs: a layer is "insensitive to relative position beyond 128 tokens, but subsequent layers can build a sensitivity to larger offsets" (p. 5), so long-range ordering is indirect; the bias matrix prevents plain fused attention kernels unless they accept a bias; the paper does not ablate this choice ("we leave the ablation of their impact for future work", p. 5).

## When I would pick it
Encoder-decoder or encoder models of moderate length where a learned relative bias and bias-capable attention kernels are available; ALiBi is the fixed-slope variant when training length extrapolation matters.

## Implementation notes for our PyTorch reproduction
- Baseline: encoder and decoder each 12 blocks, d_model = 768, d_ff = 3072 (ReLU), d_kv = 64, 12 heads, about 220M parameters, dropout 0.1 (p. 11).
- Simplified layer norm: rescale only, no additive bias; placed **outside** the residual path (pre-norm) (p. 4).
- Pre-train 2^19 = 524,288 steps, max length 512, batch 128 sequences packed to about 65,536 tokens (about 34B tokens); Adafactor; inverse square-root learning rate `1/√max(n, k)` with k = 10⁴ warm-up steps (constant 0.01) (pp. 11-12).
- Output softmax shares weights with input embedding (p. 5).
- Bias table is per head and shared across layers; compute it once per forward.

## Reported results worth reproducing
The paper's headline: GLUE average 90.3 for the 11B model (p. 38, state of the art at submission). There is no positional-scheme ablation to reproduce, so a reproduction should compare against a sinusoidal baseline on our own task.

## Connections
- Fixed from Shaw et al.: replaces vector edge embeddings by scalar biases; shared across layers. Cites Shaw et al. (2018) and Huang et al. (2018) as the relative-position precedents (p. 5).
- Later: ALiBi (fixed linear bias, no learned table), RoPE (relative via rotation, no logit add), and DeBERTa-style disentangled biases.
