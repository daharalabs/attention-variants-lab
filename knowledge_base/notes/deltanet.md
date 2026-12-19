# DeltaNet, parallelised over sequence length

Page numbers are PDF pages of arXiv v6 (2406.06484).

## Citation
Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. "Parallelizing Linear Transformers with the Delta Rule over Sequence Length." arXiv:2406.06484, v1 2024-06-10. Venue: NeurIPS 2024 (stated in the PDF header, "38th Conference on Neural Information Processing Systems"). The delta rule itself for fast-weight memories is older (Schlag et al. 2021, cited on p. 3); this paper contributes the parallel training algorithm.

## The problem at that moment
Linear attention gives O(1) decode state, but plain additive updates cannot overwrite old associations. The delta rule fixes that and beats ordinary linear transformers on small-scale LM and synthetic recall (p. 3), but its original training algorithm is strictly sequential and hardware-inefficient, so nobody scaled it.

## Mechanism
Plain words: keep a matrix memory `S`. For each token, read what the memory currently returns for key `k_t`, then replace that old value with a blend of old and new value, controlled by a write strength `beta_t`. In effect: remove the old, write the new (p. 3).

With `S_t in R^{d_v x d_k}` (state per head), `q_t, k_t in R^{d_k}`, `v_t in R^{d_v}`:

- `S_t = S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`, `o_t = S_t q_t`, `beta_t = sigmoid(W_beta x_t)` in (0, 1) (p. 3)
- Equivalent view: `v_old = S_{t-1} k_t`, `v_new = beta_t v_t + (1 - beta_t) v_old`, `S_t = S_{t-1} - v_old k_t^T + v_new k_t^T` (p. 3)

Parallelisation trick: the product of Householder-like factors admits the compact WY representation, so `S_t = sum_i u_i k_i^T` with pseudo-values `u_t = beta_t (v_t - sum_{i<t} u_i k_i^T k_t)`. Chunkwise form for chunk t of length C (p. 4-5):

- `S_{[t+1]} = S_{[t]} + (U_{[t]} - W_{[t]} S_{[t]}^T)^T K_{[t]}` (eq. 8)
- `O_{[t]} = Q_{[t]} S_{[t]}^T + (Q_{[t]} K_{[t]}^T (.) M)(U_{[t]} - W_{[t]} S_{[t]}^T)` (eq. 9)
- UT transform: `T_{[t]} = (I + tril(diag(beta) K K^T, -1))^{-1} diag(beta)`, `W = T K`, `U = T V` (eq. 10-11), inverse by forward substitution. Shapes: Q, K, W in `R^{C x d_k}`, U, V in `R^{C x d_v}`.

## Complexity
- Training: chunkwise `O(L C d + L d^2)` for sequence length L, chunk C, head dim d (p. 3, for linear attention; DeltaNet adds the C x C triangular solve per chunk, p. 5).
- Decode: no growing KV cache; state is `d_k x d_v` per head per layer. In bytes: `H * d_k * d_v * bytes` per layer per sequence, independent of context length.

## What it buys / what it costs
Buys: associative recall that additive linear attention lacks; stable training at 1.3B; parity or better than Mamba and GLA on perplexity (p. 8).
Costs: state size is `d x d`, so recall-heavy tasks scale poorly with state (the paper says DeltaNet underperforms GLA on SWDE/SQuAD/FDA at 1.3B, p. 7); scalar `beta` only, no forgetting gate (added by Gated DeltaNet, see `gated-deltanet`); no exact token access.

## When I would pick it
Long-context decode where memory must not grow, and the workload is associative recall rather than exact copy; ideally in a hybrid with some softmax layers.

## Implementation notes for our PyTorch reproduction
- q and k: SiLU feature map then L2 normalisation (L2 beat L1 in ablation; SiLU beat ReLU and 1+ELU) (p. 6, 8).
- Short depthwise-separable convolution after q, k, v projections, kernel size 4 (p. 6, 22).
- Head dim 128; AdamW, peak LR 3e-4, cosine to 3e-5, weight decay 0.01, grad clip 1.0; 340M model: 15B tokens, batch 0.5M, warm-up 0.5B tokens; 1.3B model: 100B tokens, batch 2M, warm-up 1B tokens (App. A.1, p. 22).
- Chunk size C is a free parameter; the paper's pseudocode (Listing 8, p. 25) takes `C` as an argument and the text I read gives no fixed value.
- Recompute hidden states in backward to save memory (p. 5).
- Hybrids tested: DeltaNet + sliding-window attention, and DeltaNet + two global attention layers; both beat Transformer++ (p. 7).

## Reported results worth reproducing
- 1.3B / 100B tokens, Table 1 (p. 8): DeltaNet w/ conv Wiki ppl 16.87, LAMBADA ppl 12.21; Mamba 17.06 / 13.89; GLA (w/ conv) 17.25 / 14.92.
- 3B / 1T tokens slightly under a Transformer baseline (Table 5, p. 7).
- Training throughput close to GLA (Figure 6, p. 8).

## Connections
Direct parent of `gated-deltanet` (adds decay), `kimi-linear` (channel-wise decay), `qwen3-next` (hybrid) and the D-layers of `lightninglm-v4`. Related: RWKV-7 (`rwkv7`) generalises the delta rule.
