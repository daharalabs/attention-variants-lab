# Reformer: LSH attention, reversible layers, chunked feed-forward

## Citation
- **Title:** Reformer: The Efficient Transformer
- **Authors:** Nikita Kitaev, Łukasz Kaiser, Anselm Levskaya
- **arXiv:** [2001.04451](https://arxiv.org/abs/2001.04451), v1 submitted 2020-01-13
- **Venue:** ICLR 2020 (first page: "Published as a conference paper at ICLR 2020")

## The problem at that moment
Training long-sequence Transformers is blocked by three bills: attention memory and time `O(L²)`, activations stored for each of `n_l` layers (`b·L·d_model·n_l`), and the `d_ff`-wide feed-forward activations (`b·L·d_ff·n_l`). With `d_ff = 4K`, `n_l = 16`, `L = 64K` the paper computes an "impractical 16GB" (p. 6).

## Mechanism
Plain words: three tricks. (1) **LSH attention:** softmax is dominated by the largest dot products, so each query only needs its nearest keys. Share Q and K (`k_j = q_j/‖q_j‖`), hash vectors with random rotations, sort positions by bucket, cut into chunks of `m` and let each chunk attend to itself and the chunk before (pp. 3-4). (2) **Reversible layers:** recover each layer's input from its output so activations need not be stored (p. 6). (3) **Chunking** feed-forward and output-loss computation along the sequence (p. 6).

$$h(x)=\arg\max([xR;\,-xR]),\ R\in\mathbb{R}^{d_k\times b/2};\qquad o_i=\sum_{j\in\tilde P_i}\exp\!\big(q_i\!\cdot\!k_j-m(j,P_i)-z(i,P_i)\big)v_j$$
$$P_i=\{j: h(q_i)=h(q_j)\};\quad \tilde P_i=\{j:\lfloor s_i/m\rfloor-1\le\lfloor s_j/m\rfloor\le\lfloor s_i/m\rfloor\};\quad Y_1=X_1+\mathrm{Attention}(X_2),\ Y_2=X_2+\mathrm{FF}(Y_1)$$

Shapes: `Q = K [B, L, d_model]` (shared), chunk size `m = 2L/n_buckets`, per round attention `[B, H, n_chunks, m, 2m]`. The reversible form keeps two streams `X_1, X_2` both of size `d_model`.

## Complexity
Table 1 (p. 5): scaled dot-product time and memory `max(b n_h L d_k, b n_h L²)`; LSH `max(b n_h L d_k, b n_h L n_r (4L/n_c)²)`. With the paper's `n_c = L/32`, `4L/n_c = 128`, so cost is linear in `L` for fixed chunk size and `n_r` rounds (Table 3, p. 7). Decode KV cache is not addressed; hashing needs all keys, so the cache stays `2·L_layers·H·d_k·bytes` per token. Training memory becomes independent of the number of layers (p. 6).

## What it buys / what it costs
- Buys: O(L log L)-style attention with controlled approximation (more hashing rounds, more accuracy, tunable at eval time, Table 2); reversible layers match the baseline accuracy (Fig. 3); long sequences (64K) on one accelerator.
- Costs: shared QK constraint and a modified mask that forbids attending to oneself (p. 5); LSH is probabilistic, so similar items can land in different buckets, which needs multiple rounds (cost × `n_r`); sort and gather kernels are awkward on accelerators; no benefit for short inputs, which the authors skipped for WMT because sentences are under 128 tokens (p. 9).

## When I would pick it
Only for very long inputs where memory, not quality, is the limit and you can afford a bespoke implementation; later benchmarks favour window plus global patterns.

## Implementation notes for our PyTorch reproduction
- Sort by `(bucket, position)`, un-sort the output; mask uses position indices permuted with the same sort (p. 4).
- Chunk size `m = 2L / n_buckets`; typical setting chunks of 128 tokens after sorting (p. 9).
- Forbid self-attention except when a token has no other valid target (e.g. first token) (p. 5).
- Layer norm moves **inside** the reversible residual blocks (p. 6).
- Synthetic duplication task: `0w0w`, `w` of length 511 over N = 127 symbols, one layer, `d_model = d_ff = 256`, 4 heads, 150K steps (p. 5).
- Full attention-trained models can run with LSH attention at some accuracy loss; eval with more hashes helps (Table 2).

## Reported results worth reproducing
Table 2 (p. 5): train LSH-4 evaluated with LSH-8 / 4 / 2 / 1: 100% / 99.9% / 99.4% / 91.9%; train full attention evaluated with LSH-8 gives 94.8%. Table 4 (p. 8): WMT14 En-De BLEU 27.6 (reversible base, 100K steps), 28.0 (500K, no weight sharing), 29.1 (big, 300K). enwik8: 12-layer Reformer 1.19 bits/dim after 20K steps, 1.05 with further tuning (p. 9).

## Connections
- Fixed from the dense Transformer and Sparse Transformer (hand-designed patterns): content-based sparsity. Reversibility comes from RevNets (Gomez et al., 2017).
- Later: Routing Transformer (k-means instead of LSH), Longformer and BigBird (static patterns, simpler to kernelise), FlashAttention (exact attention made memory-efficient).
