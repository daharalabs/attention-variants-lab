# Landmark Attention

## Citation
Mohtashami, Jaggi. "Landmark Attention: Random-Access Infinite Context Length for Transformers." arXiv:2305.16300, v1 25 May 2023 (arXiv API `<published>`); PDF read is v2 (20 Nov 2023). NeurIPS 2023 (arXiv comment and PDF footer "37th Conference on Neural Information Processing Systems (NeurIPS 2023)"). Code: github.com/epfml/landmark-attention.

## The problem at that moment
Context beyond training length needed either recurrence (Transformer-XL), which loses random access to individual past tokens, or an external retriever, which is not the model's own attention (p. 1). Fixed windows and sparse patterns (Longformer, BigBird) likewise limit which tokens can be read.

## Mechanism
Plain words: split the input into blocks of 50 tokens and insert a special landmark token after each. Train attention so that a landmark's score acts as a gate for its whole block: a token's attention to something in another block is multiplied by its attention to that block's landmark. At inference, the stored cache is searched with the landmarks only; the top-k blocks are retrieved and attended in full alongside the local window, so cost is independent of how long the past is, except for the landmark scan.
Grouped Softmax (Eq. 1, p. 5): softmax separately within groups, `sigma_G(v, g)_x = e^{v_x} / sum_{y: g_y = g_x} e^{v_y}`. Regular tokens of a block share a group; other blocks' landmarks share the query's own group; the query's own block landmark is ignored (Eq. 2). Weights (Eq. 4): own-group tokens use `S_ij`; tokens in other blocks use `S_ij * S_{i, p_j}` (`p_j` = landmark of j's block); landmarks get weight 0; weights sum to 1.

## Complexity
Training overhead negligible (just the grouped softmax, p. 7); training length decoupled from inference length. Inference per token: scan the landmarks, O(T / l_block) (about 1 per 51 tokens), plus a constant-size attention over retrieved blocks (k blocks of 50). The paper cites roughly a 50x reduction in computation and memory for l_block = 50 (p. 2). KV cache: regular-token KV pairs can be offloaded to CPU or disk, keeping only landmark KV pairs hot (p. 7).

## What it buys / what it costs
Buys: random access to any past token through the model's own attention (p. 1); on PG19 a local window of 250 plus 2 retrieved blocks reaches ppl 15.14 at length 2048 versus 16.76 for a 360-token baseline (Table 1, p. 8); LLaMA 7B fine-tuned for 15,000 steps retrieves a passkey at over 32k tokens (Fig. 3, p. 10).
Costs: positions of retrieved blocks are approximated ("stingy position mapping", p. 6) because RoPE cannot extrapolate, so retrieval is semantic, not exact-distance (p. 9); needs training or fine-tuning with landmark tokens; block granularity of 50 may drag in irrelevant tokens; sharing retrieved blocks across heads or tokens costs up to 0.23 ppl (Table 2, p. 9).

## When I would pick it
Retrieval-style long-context extension where you can fine-tune and want the model itself to choose which blocks matter; a precursor of top-k/block-sparse attention.

## Implementation notes for our PyTorch reproduction
- Insert a landmark token every `l_block = 50` regular tokens (new vocabulary entry) both in training data and at inference (p. 4).
- Implement Grouped Softmax with a group-id matrix `G` (Eq. 2) and masking for causality; weights per Eq. 4.
- Inference: chunks of `l_local` = 250; top `k` blocks per head and token; cache keys un-rotated and apply RoPE at retrieval time (p. 7).
- Stingy position mapping (p. 6): allocate a prefix of `(k+1)(l_block+1)` positions before the chunk; the last k blocks keep their relative places, older blocks map to the first prefix block.
- Settings (pp. 8-9): from scratch lr 4e-4, batch 128, bf16, 240K steps at `l_seq = 512`; LLaMA 7B fine-tune 15,000 steps at context 512 on a RedPajama sample.

## Reported results worth reproducing
- Table 1 (p. 8), ppl PG19/arXiv: eval length 512: baseline 16.12/4.01, baseline with 360 attended 16.76/4.31, landmarks (local 250, 10 blocks, k=2) 16.23/4.01. Length 2048: Transformer-XL 14.72 (PG19); landmarks (40 blocks, k=4) 14.92/3.35. Length 4096: Transformer-XL 14.55; landmarks (80 blocks, k=4) 14.72/3.18.
- Passkey: base LLaMA 7B fails beyond its trained length; landmark model retrieves with high accuracy to over 30k tokens, averaged over 50 random keys (Fig. 3, p. 10).

## Connections
Ancestors: Memorizing Transformers, Transformer-XL, Longformer/BigBird. Relatives: H2O (KV eviction, 2306.14048), StreamingLLM. YaRN reuses the passkey task from this paper.
