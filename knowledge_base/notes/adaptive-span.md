# Adaptive Attention Span (learned per-head sliding window)

## Citation
- **Title:** Adaptive Attention Span in Transformers
- **Authors:** Sainbayar Sukhbaatar, Edouard Grave, Piotr Bojanowski, Armand Joulin (Facebook AI Research)
- **arXiv:** [1905.07799](https://arxiv.org/abs/1905.07799), v1 submitted 2019-05-19
- **Venue:** ACL 2019 (arXiv comment: "Accepted to ACL 2019")

## The problem at that moment
Every head in every layer of a standard Transformer attends over the same maximum span S, and cost grows linearly with it, which "drastically limits the maximum attention span used in Transformers" (typically 512 tokens, 12 layers x 8 heads, p. 2). Yet a look at two heads of a trained model shows one using only recent steps and the other uniform over the whole context (Fig. 1, p. 2).

## Mechanism
Plain words: keep ordinary causal attention but multiply each head's attention weights by a **soft, learned window mask** that decays from 1 to 0 as the distance grows. Each head learns its own span `z` by gradient descent, and an L1 penalty on `z` pushes unused heads to short spans. The model keeps the relative-position-embedding scores `s_tr = x_tᵀ W_qᵀ (W_k x_r + p_{t−r})` of Transformer-XL-style attention (Eq. 1, p. 2).

$$m_z(x)=\min\!\Big(\max\!\big(\tfrac{1}{R}(R+z-x),0\big),1\Big),\qquad a_{tr}=\frac{m_z(t-r)\exp(s_{tr})}{\sum_{q=t-S}^{t-1}m_z(t-q)\exp(s_{tq})},\qquad L=-\log P(w_1..w_T)+\lambda\sum_{i=1}^{M}z_i$$

Shapes: per head scalar `z_i ∈ [0, S]` (reparameterised as `z = S·z'`, `z' ∈ [0,1]`), mask `[T, S]` broadcast over batch. A **dynamic** variant makes the span input-dependent: `z_t = S·σ(vᵀx_t + b)` (p. 3).

## Complexity
Training cost per head O(T·z_i) instead of O(T·S); heads in a layer share state vectors, so the layer's memory and FLOPs are set by its **maximum** head span (p. 4). Decode KV cache: each layer must keep the last `max_h z_h` keys and values, `2·H·d_k·max_h(z_h)·bytes` per layer; average spans in the paper are small (314 for the small text8 model with limit S = 8192, Table 1).

## What it buys / what it costs
- Buys: spans up to 8192 at nearly constant FLOPs ("reduction of up to 70% in FLOPS" at large limits, p. 3); state of the art on text8 and enwik8 with fewer parameters at publication; reveals structure (lower 5 layers use the minimum span, p. 3).
- Costs: needs a span regulariser (λ tuned, reduced to 0.5e-6 at S = 8192 because z stopped growing, p. 3) and a soft ramp R; the layerwise maximum limits memory savings; the paper is character-level LM only; uses relative positions inside attention.

## When I would pick it
When you want a learned, per-head sliding window rather than a hand-set one; the idea is the direct ancestor of layer-varying windows in Longformer.

## Implementation notes for our PyTorch reproduction
- Small model: 12 layers, d_h = 512, FFN 2048, 8 heads; large: 24 layers, d_h = 768, FFN 4096, 8 heads (p. 3).
- Init: token and position embeddings N(0, 1); `W_{q,k,v,o}` from U(−1/√d_h, 1/√d_h); one position-embedding set shared across heads; `z'` initialised to 0; dynamic-span bias b = −4 (p. 3).
- λ = 2e-6, R = 32 (λ = 0.5e-6 when S = 8192); Adagrad, batch 64, fixed LR 0.07, 32K linear warmup, gradient clip 0.03 per module; blocks of 512 characters (p. 3).
- Dropout 0.3 (small, applied to attention and ReLU activations), 0.4 (large); small models 600K steps (900K when S = 8192) on 8 V100s (p. 3).
- Crop each head's key/value window to `ceil(z)+R` positions at inference to realise the saving.

## Reported results worth reproducing
text8 (Table 1, p. 4): small T12 test 1.18 bpc vs Adaptive-Span 1.11 (avg span 314, 38M params); large T-XL 1.08 vs Adaptive 1.07 (avg span 245). enwik8 (Table 2): small T-XL 1.06 vs Adaptive 1.02; large T-XL (24 layers, 277M) 0.99 vs Adaptive (209M) 0.98.

## Connections
- Fixed from Transformer-XL and fixed-window attention: per-head, learned span.
- Cited and extended by Longformer (different window sizes per layer, p. 5 of that paper) and by Routing Transformer as a strong baseline.
- Later: attention-sink and sliding-window serving, where the window is fixed but a few global tokens are kept.
