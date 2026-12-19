# Gated DeltaNet

Page numbers are PDF pages of arXiv v3 (2412.06464).

## Citation
Songlin Yang, Jan Kautz, Ali Hatamizadeh. "Gated Delta Networks: Improving Mamba2 with Delta Rule." arXiv:2412.06464, v1 2024-12-09. Venue: ICLR 2025 (arXiv comment "ICLR 2025 camera ready"; PDF header "Published as a conference paper at ICLR 2025"). Work done during an internship at NVIDIA (p. 1).

## The problem at that moment
Mamba2 forgets fast via a data-dependent decay but cannot overwrite a specific association; DeltaNet overwrites precisely but cannot clear stale memory quickly (p. 1-2). Each is good at one half of "forget fast, update precisely".

## Mechanism
Plain words: apply a Mamba2-style scalar decay `alpha_t` to the whole state, then do the DeltaNet targeted write. `alpha_t -> 0` wipes memory; `alpha_t -> 1` is a pure delta rule (p. 2).

With `S_t in R^{d_v x d_k}`:

- `S_t = S_{t-1} ( alpha_t (I - beta_t k_t k_t^T) ) + beta_t v_t k_t^T`, `o_t = S_t q_t` (eq. 10, p. 4)
- `alpha_t in (0,1)` scalar per head per token (Mamba2 parameterisation, p. 6 footnote 4); `beta_t in (0,1)` write strength.
- Online-learning view: Mamba2 minimises `||S_t - alpha_t S_{t-1}||_F^2 - 2<S_t k_t, v_t>`; Gated DeltaNet minimises `||S_t - alpha_t S_{t-1}||_F^2 - 2<S_t k_t, beta_t (v_t - alpha_t S_{t-1} k_t)>` (table, p. 5).
- Chunkwise training keeps the WY / UT transform of DeltaNet with decay terms: `U_{[t]} = [I + strictLower(diag(beta) (Gamma (.) K K^T))]^{-1} diag(beta) V`, where `Gamma` collects cumulative decay ratios (Sec. 3.3, p. 6).

## Complexity
- Training: chunkwise, same order as DeltaNet: `O(L C d + L d^2)` plus per-chunk triangular solve.
- Decode: constant state `d_k x d_v` per head per layer; no KV cache growth. Hybrids add only the window KV of the SWA layers.

## What it buys / what it costs
Buys: best-in-class recurrent baseline at 1.3B/100B tokens: Table 3 (p. 7) Wiki ppl 16.42, avg accuracy 55.32 vs Mamba2 16.56 / 54.89 and DeltaNet 17.71 / 52.14. Better S-NIAH-2/3 than Mamba2 (Table 2, p. 5).
Costs: still fixed-size state, so exact long-range retrieval is weaker than softmax; the paper itself builds hybrids (p. 6). More kernel complexity than Mamba2.

## When I would pick it
As the linear layer in a hybrid stack: 3 linear : 1 global attention, as in Qwen3-Next, and the stateful D-layers in LightningLM.

## Implementation notes for our PyTorch reproduction
- Block (Fig. 1, p. 7): q, k via linear projection, short conv, SiLU, L2 norm; v via linear, short conv, SiLU; alpha, beta by linear projection only; output: norm then gate (linear + SiLU) then output projection (p. 6).
- Macro architecture follows Llama (token mixer + SwiGLU MLP).
- Training recipe (p. 6-7): 1.3B parameters, 100B FineWeb-Edu tokens, AdamW peak LR 4e-4, weight decay 0.1, clip 1.0, cosine schedule, 1B-token warm-up, batch 0.5M tokens, Llama2 tokenizer (vocab 32,000), training length 4K, SWA window 2K for Samba and the hybrids.
- Hybrids: Gated DeltaNet-H1 = Gated DeltaNet + SWA; H2 = Mamba2 + Gated DeltaNet + SWA (p. 6-7).

## Reported results worth reproducing
- Table 3 (p. 7), 1.3B: Gated DeltaNet-H1 Wiki ppl 16.07, avg 56.40; H2 15.91, 56.18; Samba 16.13, 54.00; Transformer++ 18.53, 52.25.
- Table 2 (p. 5): S-NIAH suite, 1.3B models.
- Throughput comparison: Figure 3 (p. 9).

## Connections
Parent: `deltanet`. Descendants and users: `qwen3-next` (3:1 with gated attention), `kimi-linear` (channel-wise decay, KDA), `lightninglm-v4`. Competes with `mamba2`, `rwkv7`.
