# GLA: Gated Linear Attention

## Citation
Yang, Wang, Shen, Panda, Kim. "Gated Linear Attention Transformers with Hardware-Efficient Training." arXiv:2312.06635, v1 11 Dec 2023 (arXiv API `<published>`); PDF read is v6 (27 Aug 2024). ICML 2024 (PMLR 235, per the PDF first page: "Proceedings of the 41st International Conference on Machine Learning, Vienna, Austria. PMLR 235, 2024"). Code: sustcsonglin/flash-linear-attention.

## The problem at that moment
Linear attention could decode in O(1), but (a) it underperformed softmax attention, (b) its implementations were not I/O-aware and so slower than FlashAttention-2 even at 1K length, and (c) RetNet-style fixes used one global, data-independent decay, although data-dependent gates are known to matter in RNNs (p. 1). Mamba had data-dependent gating but a non-matmul scan that could not use tensor cores or large states (p. 5).

## Mechanism
Plain words: linear attention whose forgetting is controlled per token and per key channel by a learned gate, trained with a hardware-friendly chunkwise algorithm. The state matrix is decayed row-wise by `alpha_t` (a vector over the key dimension) before each new key-value write.
Recurrent form (Eq. 3, p. 5), `S_t: [d_k, d_v]` per head:
$$S_t = \mathrm{Diag}(\alpha_t)\,S_{t-1} + k_t^\top v_t,\qquad o_t = q_t S_t,\qquad \alpha_t=\sigma\!\big(x_tW_\alpha^1W_\alpha^2+b_\alpha\big)^{1/\tau}$$
Chunkwise form (Sec. 4.2, p. 6): with `b_t = prod_{j<=t} alpha_j`, inter-chunk `S_[i+1] = (gamma^T 1) ⊙ S_[i] + (K_[i+1] ⊙ Gamma_[i+1])^T V_[i+1]`, `O_inter = (Q ⊙ Lambda) S_[i]`; intra-chunk uses the parallel form `((Q ⊙ B)(K / B)^T ⊙ M) V`, computed in log space (Eq. 4) for stability, with secondary-level sub-chunking so most FLOPs run as half-precision matmuls (p. 6). Block: per-head LayerNorm, Swish output gate `r_t`, then `W_O` (p. 6), plus a SwiGLU FFN.

## Complexity
Training: linear in L with chunkwise computation (my derivation: per chunk of size C, intra-chunk O(C^2 d_k) plus inter-chunk O(C d_k d_v)); the paper's FlashLinearAttention is faster than FlashAttention-2 as a stand-alone layer even at 1K (abstract). Decode state per layer: `H * d'_k * d'_v` numbers, independent of T; no KV cache. Their config has `d_k = d/2`, `d_v = d`, giving about `4 d^2` parameters per layer like softmax attention (p. 6).

## What it buys / what it costs
Buys: competitive with Transformer++ and better recall than RetNet/Mamba on the three recall-intensive tasks (Table 3, p. 8); length generalisation: trained on 2K, it holds up to over 20K tokens (abstract; Fig. 5); higher training throughput than a similar Mamba (abstract); a family view: Table 1 (p. 5) recasts Mamba, Mamba-2, RetNet, mLSTM, GateLoop, HGRN-2, RWKV-6 as different `G_t` parameterisations.
Costs: still behind the Transformer on FDA and SWDE information extraction (Table 3); results at 340M/15B and 1.3B/100B tokens only (p. 7); the gate is a low-rank sigmoid per key channel, not full content selection; no overwrite rule (delta rule) so it cannot correct a stored association.

## When I would pick it
When you want a recurrent, constant-memory layer trainable with tensor-core matmuls and need better recall than RetNet; a base for delta-rule variants.

## Implementation notes for our PyTorch reproduction
- Gate: rank-16 bottleneck, `alpha = sigmoid(x W1 W2 + b)^(1/tau)` with `tau = 16` (slower forgetting), p. 6.
- Dimensions: `d_k = d/2`, `d_v = d`, per-head `d'_k = d_k/H`, `d'_v = d_v/H`; use full-rank `W_Q, W_K, W_V, W_O, W_r` (p. 6).
- Do the intra-chunk term in log space: `P_ij = sum_k Q_ik K_jk exp(log B_ik - log B_jk)` for i >= j; the naive `K / B` explodes because `B` is a cumulative product (p. 5).
- Training data: SlimPajama with the Mistral tokenizer; 340M models on 15B tokens, 1.3B on 100B tokens (Table 2, p. 7). Exact optimiser settings are in Appendix; read before claiming parity.

## Reported results worth reproducing
- Table 2 (p. 7), 340M/15B tokens: Wiki ppl Transformer++ 28.39, RetNet 32.33, Mamba 28.39, GLA 28.65; avg acc 41.2/41.0/41.8/41.5.
- 1.3B/100B: Wiki ppl Transformer++ 16.85, RetNet 18.64, Mamba 17.06, GLA 17.22; avg 50.9/48.9/50.0/51.0.
- Table 3 (p. 8), 1.3B: FDA/SWDE/SQuAD Transformer++ 27.4/66.6/31.5; RetNet 14.3/42.8/34.7; Mamba 6.2/41.4/35.2; GLA 19.9/50.6/42.6.

## Connections
Parent: linear attention, RetNet (fixed decay), Mamba (selective), Mamba-2 (scalar gate). Child: DeltaNet / Gated DeltaNet add the delta write. Same author as the 2024 hardware-efficient DeltaNet (2406.06484).
