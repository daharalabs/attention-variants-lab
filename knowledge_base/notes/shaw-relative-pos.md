# Relative position representations (Shaw et al.)

## Citation
- **Title:** Self-Attention with Relative Position Representations
- **Authors:** Peter Shaw, Jakob Uszkoreit, Ashish Vaswani
- **arXiv:** [1803.02155](https://arxiv.org/abs/1803.02155), v1 submitted 2018-03-06
- **Venue:** NAACL 2018 (arXiv comment "NAACL 2018")

## The problem at that moment
The Transformer injects absolute positions (sinusoidal or learned) once at the input. Self-attention is otherwise order-blind, and absolute encodings tie the representation to a fixed sequence length; the sinusoidal version only "hypothesized" better generalisation to longer sequences (p. 2).

## Mechanism
Plain words: treat the pair (i, j) as an edge with a learned vector that depends only on the clipped offset j − i. Add that vector to the key when computing the attention score, and optionally to the value when accumulating the output. All offsets beyond ±k share one vector, so there are only 2k + 1 distinct vectors, and the model sees the same relation regardless of absolute position (p. 3).

$$e_{ij}=\frac{x_iW^Q\,(x_jW^K+a^K_{ij})^\top}{\sqrt{d_z}},\qquad z_i=\sum_j\alpha_{ij}\,(x_jW^V+a^V_{ij})$$
$$a^K_{ij}=w^K_{\mathrm{clip}(j-i,k)},\quad a^V_{ij}=w^V_{\mathrm{clip}(j-i,k)},\quad \mathrm{clip}(x,k)=\max(-k,\min(k,x))$$

Shapes: tables `w^K, w^V ∈ R^{(2k+1) × d_a}` with `d_a = d_z`; per head `Q, K [B, H, T, d_z]`, relative gather `[T, T, d_a]`. Efficient form: split `e_ij` into the usual `Q Kᵀ` term plus a second term `x_iW^Q (a^K_ij)ᵀ`, computed by reshaping `[B·H, d_z]` against `[d_z, T]` per position (pp. 3-4).

## Complexity
Training compute stays O(T²·d). Extra memory O(T²·d_a) shared across heads and sequences, raising the self-attention space from O(b h T d_z) to O(b h T d_z + T² d_a) (p. 3). Decode KV cache: unchanged per token (still `2·L·H·d_k`); the relative table is a fixed constant (`2·(2k+1)·d_a` per layer). The authors report "a modest 7% decrease in steps per second" (p. 3).

## What it buys / what it costs
- Buys: invariance to total sequence length; no length-bound position table; clipping lets it handle lengths unseen in training (p. 3); measurable BLEU gain.
- Costs: the score is no longer a single batched `QKᵀ` matmul, so it is slower, and it does not compose with the efficient fused attention kernels that came later; adds `a^K` and `a^V` memory.

## When I would pick it
When length generalisation matters and you are willing to pay a per-layer position lookup; today I would choose a cheaper bias (T5, ALiBi) or rotation (RoPE).

## Implementation notes for our PyTorch reproduction
- Base: 6 layers, d_x = 512, d_z = 64, 8 heads, 1024 feed-forward inner dim, P_dropout = 0.1, clipping k = 16, unique edge representations **per layer and per head** (p. 4). Big: d_x = 1024, 16 heads, 4096 inner, k = 8, unique per layer only (shared over heads).
- 100K steps on 8 K40s (base), 300K on 8 P100s with last-20 checkpoint averaging (big) (p. 4).
- Same Adam/warmup/label smoothing 0.1 as the Transformer; 32,768 word-piece vocab (p. 4).
- Drop absolute position encodings when using relative ones; sinusoids added no gain (p. 4).
- Relative index tensor `clip(arange(T)[None] − arange(T)[:, None], −k, k) + k` indexes the table; for causal decoding only j ≤ i is used.

## Reported results worth reproducing
Table 1 (p. 4), newstest2014 BLEU, absolute vs relative: base En-De 26.5 -> 26.8, base En-Fr 38.2 -> 38.7, big En-De 27.9 -> 29.2, big En-Fr 41.2 -> 41.5. Table 2 (dev En-De, base): k = 0 gives 12.5; k = 1 25.5; k = 2 25.8; k = 4 25.9; 16, 64, 256 give 25.8-25.9. Table 3: dropping `a^V` leaves BLEU 25.8 (using `a^K` only); dropping `a^K` gives 25.3; dropping both 12.5 (no position info at all).

## Connections
- Fixed from the Transformer: length-bound absolute table and the input-only position signal.
- Fixed later: Transformer-XL (relative terms with a recurrent segment memory), T5 (a scalar bias per bucket, cheaper), RoPE (relative via rotation, no extra score term), ALiBi (a fixed linear bias).
