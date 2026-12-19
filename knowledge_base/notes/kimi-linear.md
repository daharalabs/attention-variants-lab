# Kimi Linear and Kimi Delta Attention (KDA)

Page numbers are PDF pages of arXiv v2 (2510.26692).

## Citation
Kimi Team (60 authors in the arXiv API, first listed Yu Zhang). "Kimi Linear: An Expressive, Efficient Attention Architecture." arXiv:2510.26692, v1 2025-10-30 (arXiv comment: "Kimi Linear tech report"). The tech report PDF was first committed to `MoonshotAI/Kimi-Linear` on 2025-10-30T12:01Z and the HF repo `moonshotai/Kimi-Linear-48B-A3B-Instruct` was created 2025-10-30T12:37Z. Venue: none.

## The problem at that moment
Gated DeltaNet decays the whole state of a head with one scalar `alpha_t`, a coarse "forget gate". The authors want per-channel forgetting (finer control of the finite-state memory) without paying the heavy cost of the general diagonal-plus-low-rank (DPLR) form (p. 2, 4).

## Mechanism
Plain words: same delta-rule write as Gated DeltaNet, but the decay is a vector, one value per key channel. Because the same `k_t` is used for both sides of the rank-1 update, the chunkwise algorithm needs far fewer matmuls than general DPLR.

With state `S_t in R^{d_k x d_v}` (p. 4):

- `S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T`, `o_t = S_t^T q_t in R^{d_v}`, `alpha_t in [0,1]^{d_k}`, `beta_t in [0,1]`
- Chunkwise: WY representation (following Comba) and UT transform: `M_{[t]} = (I + StrictTril(diag(beta) (Gamma (.) K) K^T))^{-1}`, `W_{[t]} = M (Gamma (.) K)`, `U_{[t]} = M V` (eq. 3-7, p. 4)
- Efficiency: binding both rank-1 vectors `a, b` of DPLR to `k` cuts second-level chunk matmuls from four to two and removes three more; about 100% operator-efficiency gain over DPLR (p. 5)
- Neural parameterisation (p. 5): `q, k = L2Norm(Swish(ShortConv(W x_t)))`, `v = Swish(ShortConv(W x_t))`, `alpha_t = f(W_alpha^up W_alpha^down x_t)` (low-rank, rank = head dim), `beta_t = Sigmoid(W_beta x_t)`; `d_k = d_v = 128`; output `o_t = W_o ( Sigmoid(W_g^up W_g^down x_t) (.) RMSNorm( KDA(q,k,v,alpha,beta) ) )` (p. 5-6).
- Architecture: layerwise hybrid with 3 KDA layers per 1 full MLA layer; the MLA layers use **no position encoding (NoPE)**, with KDA providing positional awareness (p. 6).

## Complexity
- KDA: training chunkwise, same order as Gated DeltaNet; decode state `d_k x d_v` per head per layer.
- Hybrid KV cache: only 1 in 4 layers has a cache (MLA latent, `(d_c + d_h^R)` elements per token per MLA layer, see `mla`); the paper reports up to 75% lower KV cache and up to 6x higher decode throughput at 1M context (p. 1-2). TPOT at 1M tokens: 1.84 ms vs 11.48 ms for MLA, 6.3x (Fig. 1, p. 1).

## What it buys / what it costs
Buys: with the same recipe and 1.4T tokens, 48B-total / 3B-active Kimi Linear beats full MLA and the GDN-H hybrid on MMLU-Pro (51.0) and RULER at 128K (84.3, 3.98x acceleration) (Fig. 1, p. 1).
Costs: custom Triton kernels; still a fixed-size state for 75% of layers; NoPE on the global layers puts all positional work on KDA.

## When I would pick it
When you want the Qwen3-Next hybrid recipe but with a stronger, finer-grained recurrent layer, and a ready serving implementation (vLLM kernels released).

## Implementation notes for our PyTorch reproduction
- Hybrid ratio ablation (Table 1, p. 8): train/val PPL 3:1 = 9.23/5.65, 1:1 = 9.29/5.66, 7:1 = 9.23/5.70, 15:1 = 9.34/5.82; 3:1 chosen. Output gate: sigmoid beat Swish and none (e.g. none 9.25/5.67, swish 9.43/5.81 on the table row).
- Model (p. 9-10): MoE with 8 of 256 experts active including one shared (sparsity 32), first layer dense, 48B total / 3B active. Pretraining at 4,096 tokens, MuonClip optimiser, WSD schedule, LR 1.1e-3, batch 32M tokens, 1.4T tokens for the fair comparison; the released checkpoint saw 5.7T tokens and supports 1M context (p. 10).
- NoPE vs RoPE: KDA + NoPE MLA is better on long-context evaluations (Table 5, p. 8-9).

## Reported results worth reproducing
- Figure 1 (p. 1): MMLU-Pro 51.0, RULER-128K 84.3, 3.98x speed-up; TPOT 6.3x at 1M.
- Scaling: about 1.16x compute efficiency versus MLA (Figure 5, p. 9).
- Synthetic Palindrome / MQAR / Stack tasks comparing KDA, GDN, Mamba2 (Sec. 5.1, p. 7).

## Connections
Refines `gated-deltanet` (scalar to channel-wise decay); same hybrid philosophy as `qwen3-next`; global layers are `mla`. Compare `rwkv7` (vector-valued decay and in-context learning rate).
