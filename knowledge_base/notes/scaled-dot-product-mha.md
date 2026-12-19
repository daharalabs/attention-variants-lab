# Scaled dot-product attention and multi-head attention (the Transformer)

## Citation
- **Title:** Attention Is All You Need
- **Authors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
- **arXiv:** [1706.03762](https://arxiv.org/abs/1706.03762), v1 submitted 2017-06-12 (cached PDF is v7, 2 Aug 2023)
- **Venue:** NeurIPS (then "NIPS") 2017, 31st Conference, Long Beach (footer of p. 1). Not 2018.

## The problem at that moment
Recurrent seq2seq models, even with Bahdanau/Luong attention, process tokens one after another: O(n) sequential operations per layer, hard to parallelise across a sequence, and long paths between distant positions. Convolutional models (ConvS2S) parallelise but need stacks of layers to connect far positions (p. 6-7).

## Mechanism
Plain words: every position produces a query, a key and a value. The dot product of a query with all keys, scaled down by √d_k, goes through a softmax and weights the values. Doing this in `h` parallel subspaces ("heads") and concatenating lets each head learn a different relation. Encoder-decoder, encoder self- and masked decoder self-attention all use the same operation (p. 5). The scaling counteracts large dot products pushing the softmax into regions with "extremely small gradients" (p. 4).

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$
$$\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)W^O,\quad \mathrm{head}_i=\mathrm{Attention}(QW_i^Q,KW_i^K,VW_i^V)$$

Shapes: `Q [B, H, T, d_k]`, `K [B, H, T, d_k]`, `V [B, H, T, d_v]`, scores `[B, H, T, T]`, `W_i^Q ∈ R^{d_model×d_k}`, `W^O ∈ R^{h d_v × d_model}`; base model `d_k = d_v = d_model / h = 64` (p. 5).

## Complexity
Table 1 (p. 6): self-attention O(n²·d) per layer, O(1) sequential operations, O(1) maximum path length (recurrent: O(n·d²), O(n), O(n)). Decode KV cache per generated token: `2 · L · h · d_k · bytes` = `2 L d_model · bytes`; for the base decoder (L = 6, d_model = 512, fp16) that is 12,288 B per token (my arithmetic; the paper does not discuss caching). Cache grows linearly with context.

## What it buys / what it costs
- Buys: full parallelism across positions in training; any two tokens one hop apart; strong BLEU at lower training FLOPs (Table 2).
- Costs: quadratic time and memory in n; order-blind without positional information; the KV cache grows with context, which dominates inference cost for long contexts (the problem MQA and GQA later target).

## When I would pick it
Default for any sequence model up to the context length where n² dominates; it is the reference every variant is measured against.

## Implementation notes for our PyTorch reproduction
- Base: N = 6, d_model = 512, d_ff = 2048, h = 8, P_drop = 0.1, label smoothing 0.1; big: d_model 1024, d_ff 4096, h = 16, P_drop 0.3 (Table 3, p. 9). The En-Fr big model used P_drop = 0.1 instead of 0.3 (§6.1, p. 8).
- Adam β₁ = 0.9, β₂ = 0.98, ε = 1e-9; `lrate = d_model^-0.5 · min(step^-0.5, step · warmup^-1.5)`, warmup = 4000 (p. 7).
- Post-layer-norm residual blocks `LayerNorm(x + Sublayer(x))`; dropout on each sub-layer output and on embeddings + positions (p. 8).
- Embedding and pre-softmax weights shared, embeddings multiplied by √d_model (p. 5).
- Causal mask sets illegal softmax inputs to −∞ (p. 5); beam 4, length penalty 0.6; average last 5 checkpoints (base) or 20 (big) (p. 8).
- Footnote on p. 4: the √d_k argument assumes components with mean 0 and variance 1.

## Reported results worth reproducing
WMT'14 En-De BLEU 27.3 (base) and 28.4 (big); En-Fr 38.1 (base) and 41.8 (big) in 3.5 days on 8 P100s; training FLOPs 3.3e18 (base En-De) and 2.3e19 (big) (Table 2, p. 8). The §6.1 body text says the En-Fr big BLEU is 41.0, while Table 2 and the abstract say 41.8; the paper is internally inconsistent, and Table 2 is used here. Ablation (Table 3): single head 0.9 BLEU below the best setting; shrinking d_k hurts.

## Connections
- Fixed from earlier work: recurrence (sequential), Bahdanau's additive scoring (slower than a matrix multiply), Luong's unscaled dot product.
- Fixed in it later: positional handling (RoPE, ALiBi), O(n²) cost (sparse, linear variants), KV-cache size (MQA, GQA, MLA), post-norm training instability.
