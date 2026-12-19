# Transformer-XL: segment recurrence and relative positional attention

## Citation
- **Title:** Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context
- **Authors:** Zihang Dai, Zhilin Yang, Yiming Yang, Jaime Carbonell, Quoc V. Le, Ruslan Salakhutdinov
- **arXiv:** [1901.02860](https://arxiv.org/abs/1901.02860), v1 submitted 2019-01-09 (cached PDF is v3, 2 Jun 2019)
- **Venue:** ACL 2019 (long paper; arXiv comment)

## The problem at that moment
Transformer language models were trained on fixed-length segments, so no information flowed across segment boundaries ("context fragmentation") and dependencies longer than the segment were invisible. Absolute positions also cannot be reused across segments without confusing the model (pp. 1-3).

## Mechanism
Plain words: when processing a new segment, keep the hidden states of the previous segment as a read-only memory (no gradient into it) and let queries of the new segment attend to memory plus the current segment. This creates a recurrence at segment level, so the effective context grows with depth (about `N × M`, layers times memory). Because absolute position embeddings would then collide (position 1 in both segments), positions are encoded **relatively**: the score is decomposed into content and position terms using the sinusoid `R_{i−j}` plus two learned global vectors `u, v` (pp. 3-5).

$$\tilde h^{\,n-1}_{\tau+1}=[\mathrm{SG}(h^{\,n-1}_\tau)\circ h^{\,n-1}_{\tau+1}],\quad q=h^{n-1}_{\tau+1}W_q,\ k=\tilde h^{n-1}_{\tau+1}W_k,\ v=\tilde h^{n-1}_{\tau+1}W_v$$
$$A^{rel}_{i,j}=\underbrace{E_{x_i}^\top W_q^\top W_{k,E}E_{x_j}}_{(a)}+\underbrace{E_{x_i}^\top W_q^\top W_{k,R}R_{i-j}}_{(b)}+\underbrace{u^\top W_{k,E}E_{x_j}}_{(c)}+\underbrace{v^\top W_{k,R}R_{i-j}}_{(d)}$$

SG is stop-gradient. `R` is a fixed sinusoid matrix (not learned); `W_{k,E}` and `W_{k,R}` are separate key projections for content and position (p. 5). Shapes: memory `[B, M, d]`, current segment `[B, L, d]`, scores `[B, H, L, M + L]`.

## Complexity
Per segment: O(L·(M + L)·d) attention, plus a linear-cost trick for the relative term (Appendix B: relative distances range 0 to M + L − 1, so the `W_{k,R}R` products are computed once and shifted instead of per pair). Decode KV cache: the memory is exactly a KV cache of the last `M` positions per layer, `2·L_layers·M·d·bytes` (my arithmetic). Evaluation is up to 1,800+ times faster than the vanilla sliding evaluation because states are reused (abstract).

## What it buys / what it costs
- Buys: dependency length 80% longer than RNNs and 450% longer than vanilla Transformers (abstract); no context fragmentation; huge evaluation speedup.
- Costs: memory of `M` states per layer; extra projections and four-term score (not a plain `QKᵀ`, so incompatible with fused attention kernels); the memory carries no gradient, so long-range credit assignment is limited to the current segment; positional term not rotary.

## When I would pick it
For long-document LM where a cheap rolling memory helps and fused-kernel speed is not the constraint; its ideas (relative positions, cached memory) survive in later designs.

## Implementation notes for our PyTorch reproduction
- WikiText-103: attention length 384 train, 1600 evaluation; adaptive softmax and inputs (p. 6). enwik8: 12-layer model; deeper 18/24-layer models used attention length 784 train, 3,800 eval (p. 7).
- The memory is `detach()`ed (SG); concatenate memory then current states **before** the key/value projections, not the query.
- `u` and `v` are per-head global vectors shared across positions (p. 5).
- Relative index runs 0 to `M + L − 1`; implement with the "rel-shift" skew from Appendix B.
- Reported variational dropout for PTB (p. 7); remaining optimiser detail is in the appendix tables.

## Reported results worth reproducing
WikiText-103 perplexity 18.3 (previous SoTA 20.5, p. 6); enwik8 0.99 bpc; text8 1.08 bpc; One Billion Word 21.8; Penn Treebank 54.5 without fine-tuning (abstract). Evaluation speed relative to Al-Rfou et al.: 1,874x at attention length 3,800 (Table 9).

## Connections
- Fixed from Shaw et al. (2018): replaces per-pair learned embeddings by sinusoid `R` plus global biases `u, v`, and adds recurrence.
- Fixed from the vanilla Transformer: fixed context and fragmentation.
- Fixed later: Compressive Transformer (older memories compressed), Longformer/BigBird (sparse patterns instead of memory), RoPE (position without a separate score term), sliding-window caches.
