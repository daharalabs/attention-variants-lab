# Linear attention: "Transformers are RNNs"

## Citation
- **Title:** Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention
- **Authors:** Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, François Fleuret
- **arXiv:** [2006.16236](https://arxiv.org/abs/2006.16236), v1 submitted 2020-06-29
- **Venue:** ICML 2020 (arXiv comment: "ICML 2020")

## The problem at that moment
Softmax attention costs O(N²) time and memory, and autoregressive sampling is slow because each step attends to all previous positions: "the cost per timestep for transformers is not constant; instead, it scales with the square of the current sequence length" (p. 4). Sparse and hashed variants (Reformer) reduced cost but with approximations or custom structure.

## Mechanism
Plain words: softmax attention is `sim(q, k) = exp(qᵀk/√D)`. Replace it by any non-negative kernel `φ(q)ᵀφ(k)`. Because matrix multiplication is associative, `(φ(Q) φ(K)ᵀ) V = φ(Q) (φ(K)ᵀ V)`: first sum the `D×M` matrix `φ(K)ᵀV` once, then multiply each query by it. With causal masking, the sums become running prefix sums, so the layer is exactly an RNN with a matrix-valued state `S` and a vector normaliser `z` (pp. 3-5).

$$V'_i=\frac{\phi(Q_i)^\top\sum_{j\le i}\phi(K_j)V_j^\top}{\phi(Q_i)^\top\sum_{j\le i}\phi(K_j)},\qquad \phi(x)=\mathrm{elu}(x)+1$$
$$S_i=S_{i-1}+\phi(x_iW_K)(x_iW_V)^\top,\quad z_i=z_{i-1}+\phi(x_iW_K),\quad y_i=f_l\!\Big(\tfrac{\phi(x_iW_Q)^\top S_i}{\phi(x_iW_Q)^\top z_i}+x_i\Big)$$

Shapes: `φ(Q), φ(K) [B, H, N, C]` (C = D for elu+1), `V [B, H, N, M]`, state `S [B, H, C, M]`, `z [B, H, C]`. The gradients of the causal numerator are derived as cumulative sums so training needs constant extra memory in N (Eqs. 13-15, p. 4).

## Complexity
Time O(N·C·M), memory O(N·max(C, M)) for the gradient pass (p. 4). Decode: constant per token, state `H·(C·M + C)` numbers per layer regardless of context, i.e. `L·H·(D·M + D)·bytes` (my arithmetic). For D = M = 64 per head, one layer-head holds 4,160 numbers in fp32 = 16,640 B total, fixed. Softmax's KV cache grows linearly.

## What it buys / what it costs
- Buys: O(N) training, O(1) per-token decode, parallel training and recurrent inference from the same weights, 317x (MNIST) and 4,462x (CIFAR-10) faster image generation (Tables 1, 2, p. 7).
- Costs: elu+1 is an approximation of the exponential kernel and is less sharp (softmax is the stronger model on ASR: PER 5.12 vs 8.08, Table 3); state is finite, so recall of specific tokens degrades (later formalised as a capacity limit); gradient code is hand-written cumsum, not a simple matmul; the paper's results are small-scale (MNIST, CIFAR-10, WSJ).

## When I would pick it
When per-token decode memory and latency must be constant and tasks are not heavy on exact retrieval; modern variants (delta rule, gating) fix the recall weakness.

## Implementation notes for our PyTorch reproduction
- Feature map `elu(x) + 1` (strictly positive, avoids zero gradients for negative inputs, p. 4). Polynomial degree-2 kernel is possible with `O(N D² M)` cost, favourable when N > D² (p. 3).
- Causal training: compute prefix sums with `cumsum` over `φ(K)_jV_jᵀ` (memory heavy) or a chunked scan; the paper's custom kernel avoids storing every `S_i`.
- Normalise by `φ(Q)ᵀ z` (do not drop the denominator; add a small epsilon).
- Image experiments: 8 layers, 8 heads, embedding 256 (32 per head), FFN 4x, mixture of 10 logistics output, RAdam lr 1e-4, 250 epochs MNIST (p. 7). Duplication task: 4 layers, 8 heads, batch 64, RAdam lr 1e-3 then 1e-4 after 3000 updates (p. 6). ASR: 9 layers, 6 heads (p. 8).

## Reported results worth reproducing
MNIST bits/dim and images/s (Table 1): softmax 0.621 / 0.45; LSH-4 0.676 / 0.27; linear 0.644 / 142.8 (317x). CIFAR-10 (Table 2): softmax 3.47 / 0.004; LSH-1 3.39 / 0.015; linear 3.40 / 17.85 (4,462x). WSJ ASR (Table 3): PER softmax 5.12, linear 8.08, LSH-4 9.33, Bi-LSTM 10.94; time per epoch 2711 s, 824 s, 2250 s, 1047 s.

## Connections
- First appearance of the idea predates this paper: linear (outer-product) attention is formally the Fast Weight Programmer of Schmidhuber (1991, 1992), as shown by Schlag et al. (arXiv 2102.11174, p. 1); Ba et al. (arXiv 1610.06258, 2016) used fast weights "to attend to the recent past". The kernel view is credited to Tsai et al. (2019, cited p. 3).
- Fixed from Reformer/Sparse: no hashing or patterns; one equation. Later: Performer (unbiased random features for softmax), DeltaNet and Gated DeltaNet (delta rule corrects the additive state), RetNet, Mamba-style gated recurrences.
