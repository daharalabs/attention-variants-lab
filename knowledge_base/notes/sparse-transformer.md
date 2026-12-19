# Sparse Transformer: strided and fixed factorised attention

## Citation
- **Title:** Generating Long Sequences with Sparse Transformers
- **Authors:** Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever
- **arXiv:** [1904.10509](https://arxiv.org/abs/1904.10509), v1 submitted 2019-04-23
- **Venue:** none stated (arXiv only; no journal ref or venue line in the PDF)

## The problem at that moment
Dense self-attention costs O(n²) time and memory, which "excludes their use on long sequences" (p. 2). Raw images, audio and long text were therefore modelled with convolutions or multi-scale tricks. Inspecting a 128-layer attention network trained on CIFAR-10 showed most layers learned sparse, structured patterns anyway (Fig. 2, p. 3-4).

## Mechanism
Plain words: replace one dense attention step by `p` cheaper steps (heads or layers), each looking at a small subset `A_i` of positions of size about `n^{1/p}`, chosen so that any earlier position reaches any later one in at most `p + 1` hops (p. 4). With p = 2 two patterns are used:

- **Strided:** head 1 attends to the previous `l` positions (`A^{(1)}_i = {max(0, i−l), …, i}`), head 2 to every `l`th position (`A^{(2)}_i = {j : (i − j) mod l = 0}`), with `l ≈ √n`. Suits images and music with periodic structure (p. 4).
- **Fixed:** head 1 attends within its own block (`⌊j/l⌋ = ⌊i/l⌋`); head 2 attends to `c` "summary" columns at the end of each block (`j mod l ∈ {l − c, …, l}`). Suits text, where a stride does not align with content (p. 4). With stride 128, c = 8 means later positions see positions 120-128, 248-256, …

Attention weights stay `softmax(QKᵀ/√d)` but restricted to `A_i`. Shapes: mask `[T, T]` (block sparse), `Q, K, V [B, H, T, d]`.

## Complexity
Training compute O(n·√n) for p = 2 (general O(n · n^{1/p}) as stated, p. 2). Decode KV cache: each layer still stores keys and values of all previous tokens (the sparse patterns read subsets of the cache), so memory per token is the dense `2·L·H·d·bytes`; the saving is in compute per step, not cache size. Memory during training is cut by recomputing attention and feed-forward blocks in the backward pass (p. 6).

## What it buys / what it costs
- Buys: sequence lengths of 12,288 on text and up to 65,536 in samples (p. 1, 7); sparse patterns converged to lower loss than dense on CIFAR-10 (Table 2, p. 8, authors suggest a useful inductive bias); custom block-sparse kernels.
- Costs: the patterns are hand designed for the data (strided fails on text, p. 4); needs custom kernels (p. 6) to realise any speedup; fixed pattern ignores content; cache not reduced.

## When I would pick it
When the data has a known layout (images, audio, fixed-stride) and a custom block-sparse kernel is available.

## Implementation notes for our PyTorch reproduction
- Pre-activation residual block: `a = dropout(attention(norm(H)))`, `b = dropout(ff(norm(H + a)))`, `block = a + b`; final `softmax(norm(H_N) W_out)` (Eq. 9-14, p. 6). GELU as `x · sigmoid(1.702x)`; FFN inner width 4d (or 2d "half-size").
- Scale init of `W_2` and `W_p` by `1/√(2N)` for N layers (p. 6). Embeddings `N(0, 0.125/√d)`, positions `N(0, 0.125/√n_emb)`, weights `N(0, 0.125/√d_in)`, output logits matrix zero-init (p. 7).
- Positions are learned embeddings encoding data structure (e.g. row/column) or the attention pattern, not a single index (p. 6).
- Adam, 5000-iteration warmup, gradient clip 1.0, weight decay 0.01, cosine decay; fp16 with dynamic loss scaling; cast Q and K to fp32 when sampling because the QK product can overflow (p. 7).
- Merged head variant (one head attends to the union) was used for enwik8 (p. 5, 7).

## Reported results worth reproducing
Bits per byte (Table 1, p. 8): CIFAR-10 2.80 (59M, strided, 128 layers, d = 256, 2 heads, dropout 0.25; previous best 2.85); enwik8 0.99 (95M, fixed, 30 layers, 8 heads, d = 512, dropout 0.40, stride 128, c = 32, context 12,288); ImageNet 64x64 3.44 (152M strided; previous 3.52); classical music 1.97.

## Connections
- Fixed from the dense Transformer: quadratic cost. Built on Image Transformer (2018) local attention.
- Later: Longformer and BigBird (sliding window plus global tokens, with content-independent patterns for NLP), Reformer and Routing Transformer (content-dependent sparsity), and the block-sparse kernels of today.
