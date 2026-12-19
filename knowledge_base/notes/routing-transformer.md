# Routing Transformer: content-based sparse attention via online k-means

## Citation
- **Title:** Efficient Content-Based Sparse Attention with Routing Transformers
- **Authors:** Aurko Roy, Mohammad Saffar, Ashish Vaswani, David Grangier (Google Research)
- **arXiv:** [2003.05997](https://arxiv.org/abs/2003.05997), v1 submitted 2020-03-12 (cached PDF is a later version; the arXiv comment says "v5 has a random attention baseline")
- **Venue:** Transactions of the Association for Computational Linguistics, vol. 9, 2021 (confirmed on ACL Anthology, 2021.tacl-1.4; the arXiv comment says "TACL 2020; pre-MIT Press publication version")

## The problem at that moment
Fixed sparsity patterns (local windows, strides) are cheap but content-blind and "can limit its ability to pool in information from large contexts" (p. 2). Content-based sparsity (sparsemax/entmax) can learn arbitrary patterns but must instantiate the full attention matrix first, so it saves nothing (p. 2-3). Reformer (LSH) was contemporaneous and used fixed random hyperplanes.

## Mechanism
Plain words: learn `k` cluster centroids shared across sequences. Assign each query and each key to its nearest centroid (spherical k-means on layer-normalised vectors). A query attends only to keys in its own cluster (and to earlier positions when causal). This approximates maximum inner product search, since for unit vectors `‖Q − K‖² = 2 − 2QᵀK`, so nearby vectors have large dot products (p. 5). The model mixes routing heads with ordinary local-attention heads (half and half in the large experiments).

$$X'_i=\sum_{j:\,K_j\in\mu(Q_i),\ j<i}A_{ij}V_j,\qquad \mu\leftarrow\lambda\mu+\tfrac{1-\lambda}{2}\!\!\sum_{i:\mu(Q_i)=\mu}\!\!Q_i+\tfrac{1-\lambda}{2}\!\!\sum_{j:\mu(K_j)=\mu}\!\!K_j$$

with decay λ = 0.999 (p. 5). Queries and keys are "projected onto the unit ball" by a LayerNorm with scale and bias disabled, and the same normalised vectors are used in the dot product (p. 5). Clusters are balanced by top-k membership per centroid (each cluster has about n/k members), so a token may belong to several clusters (p. 5). Shapes: `Q, K, V [B, H, n, d]`, centroids `[H, k, d]`, per cluster attention `[B, H, k, n/k, n/k]`.

## Complexity
O(n·k·d + n²·d/k) per layer; optimum `k = √n` gives O(n^{1.5}·d) versus O(n²·d); the top-k sorting adds O(n log n) (p. 5). Decode KV cache: all keys must be kept (cluster membership is content-dependent), `2·L·H·d_k·bytes` per token, plus centroids.

## What it buys / what it costs
- Buys: content-aware sparsity with natively sparse (not densify-then-sparsify) computation; beats Reformer's LSH on ImageNet-64 (3.43 vs about 3.65 bits/dim); new state of the art at the time on Wikitext-103, PG-19 and ImageNet-64 (p. 2).
- Costs: centroid learning is online and approximate; top-k balancing can drop or duplicate tokens; causal clustering needs care ("an additional nuance ... when using causal attention", p. 5); gather/sort kernels; and the paper's own finding that scaled-up local attention is "a surprisingly strong baseline" (p. 4) (3.48 vs 3.44 bits/dim on images; Local Transformer with Shaw relative positions 19.8 PPL on Wikitext-103).

## When I would pick it
Long-context generative models where relevant context is semantically (not positionally) clustered and you can afford irregular kernels; otherwise start from local windows.

## Implementation notes for our PyTorch reproduction
- Adam, lr 2e-4, β₁ 0.9, β₂ 0.98 with the Transformer schedule; 128 TPUv3 cores (pp. 6-7). No dropout or weight decay on PG-19 (App.).
- Wikitext-103 (Table 2): 10 layers, 16 heads, k = 16, attention window 256 (p. 7). CIFAR-10 ablations: 12 layers, 8 heads, batch 32, 200K steps, k = 6 (p. 7). enwik-8: k = 32 (p. 8). ImageNet-64: k = 8, window 2048, batch size 1 (p. 8).
- Use relative positional encoding (Shaw et al.) in the local heads (p. 4).
- Exclude padding tokens from the centroid EMA (p. 5).
- Balanced assignment: for each centroid sort tokens by distance and keep the top `n/k`; do this separately for causal prefixes during training and decoding.

## Reported results worth reproducing
Wikitext-103 test perplexity 15.8 vs Transformer-XL 18.3 (Table 2); PG-19 33.2 for a 22-layer model vs 33.6 Compressive Transformer (Table 5, p. 8); ImageNet-64 3.43 bits/dim vs 3.44 Sparse Transformer (abstract; 3.425 in Table 4); enwik-8 0.99 bpc vs 0.98 Adaptive (Table 3).

## Connections
- Contemporaneous with Reformer (2020-01): learned spherical k-means instead of random-hyperplane LSH.
- Builds on Sparse Transformer's fixed patterns and Adaptive Span; later work mostly returned to static or block patterns (Longformer, BigBird, native sparse attention in 2024-25 with learned block selection).
