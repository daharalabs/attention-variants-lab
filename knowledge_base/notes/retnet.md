# RetNet: Retentive Network

## Citation
Sun, Dong, Huang, Ma, Xia, Xue, Wang, Wei. "Retentive Network: A Successor to Transformer for Large Language Models." arXiv:2307.08621, v1 17 Jul 2023 (arXiv API `<published>`); PDF read is v4 (9 Aug 2023). First author Yutao Sun; 8 authors. Code in microsoft/torchscale (repo created 2022-11-17, the retention code itself landed later; commit date not checked). No venue on the arXiv record.

## The problem at that moment
The "impossible triangle" (Fig. 2, p. 2): training parallelism, good performance, and low-cost O(1) inference. Transformers have the first two but need an O(N) KV cache; linear attention is cheap but weaker; recurrent models (RWKV) lose training parallelism; S4-style models had no clear winner (p. 2).

## Mechanism
Plain words: retention is linear attention with a fixed exponential decay on the past instead of softmax. Each head keeps a state matrix that is multiplied by a decay `gamma` and receives a new key-value outer product every token; reading is `q S`. The same formula can be computed in parallel (a masked `QK^T` with a decay matrix) for training, in recurrent form (O(1) per token) for decoding, or chunkwise for long sequences. Per-head decay rates give multiple "scales".
Recurrent (Eq. 6, p. 4): `S_n = gamma S_{n-1} + K_n^T V_n`, `Retention(X_n) = Q_n S_n`. Parallel (Eq. 5, p. 3), with `Q = (X W_Q) * Theta`, `K = (X W_K) * conj(Theta)`, `Theta_n = e^{i n theta}`:
$$\mathrm{Retention}(X) = (QK^\top \odot D)V,\qquad D_{nm}=\gamma^{\,n-m}\ (n\ge m),\ 0\ \text{else}$$
Chunkwise (Eq. 7, p. 4): inner-chunk parallel form plus cross-chunk `R_i = K_[i]^T (V_[i] ⊙ ζ) + γ^B R_{i-1}`. Gated multi-scale retention (Eq. 8, p. 4): `gamma_h = 1 - 2^(-5 - arange(0,h))`, output through GroupNorm per head, `MSR(X) = (swish(X W_G) ⊙ Y) W_O`. Shapes: state `S: [B, H, d_qk, d_v]`.

## Complexity
Training: parallel O(N^2 d) like attention without softmax, or chunkwise O(N B d) linear. Decode: constant O(1) time per token; state bytes per layer `H * d_qk * d_v * bytes`, independent of T (no per-token cache growth). For their 7B at 8k input: 8.4x faster decoding and 70% less memory than Transformer with KV cache (p. 2).

## What it buys / what it costs
Buys: constant decode cost and memory; training throughput above FlashAttention Transformers at 1.3B-13B (Table 4: 73,344.8 vs 63,965.2 wps at 1.3B, p. 8); competitive perplexity scaling, better than Transformers above about 2B parameters (Fig. 5, p. 7); zero-shot average 69.51 vs 66.07 at 6.7B (Table 3, p. 8).
Costs: fixed, data-independent decay (gamma fixed across layers, p. 4), so no selective forgetting or overwrite as in the delta rule or Mamba; no softmax sharpness, so far exact recall is likely weak (not tested); own Transformer baselines (p. 7); 100B tokens only.

## When I would pick it
When you want a recurrent state with constant decode cost, a parallel training form and a simple recipe. Prefer gated or delta variants when recall matters.

## Implementation notes for our PyTorch reproduction
- Parameter allocation (p. 7): retention uses `W_Q, W_K: d x d`, `W_G, W_V: d x 2d`, `W_O: 2d x d`; FFN intermediate dimension `2d`; head dim 256 for q/k and 512 for v.
- Decay: the formula `gamma = 1 - 2^(-5 - arange(0,h))` (Eq. 8) is the default; for the language-model experiments they set `gamma = 1 - exp(linspace(log(1/32), log(1/512), h))` identical across sizes (p. 7).
- Use GroupNorm (not LayerNorm) per head; swish gate; xPos-style rotation `e^{i n theta}`.
- Training (p. 7): AdamW (0.9, 0.98), weight decay 0.05, 375 warm-up steps, linear decay, DeepNet init; batch 4M tokens at 2048 max length; 100B tokens; LR 6e-4 (1.3B), 3e-4 (2.7B, 6.7B); append `<bos>`.
- Check the parallel, recurrent and chunkwise forms agree numerically.

## Reported results worth reproducing
- Table 3 (p. 8), 6.7B: zero-shot avg Transformer 66.07, RetNet 69.51; 4-shot 66.44 vs 69.76.
- Table 4 (p. 8): training memory/throughput; at 6.7B RetNet 48.0 GB, 17,458.6 wps vs Transformer+FlashAttention 51.4 GB, 16,230.1 wps.
- Inference at 8k, 7B: 8.4x decode speed-up, 70% memory saving (p. 2).

## Connections
Derivation links retention to xPos (decaying RoPE) and linear attention (p. 6); close relatives: GLA (data-dependent decay), Mamba (selective SSM), RWKV (recurrent with decay), delta rule (overwrite instead of decay). Same lab as xPos.
