# Performer: FAVOR+ random-feature attention

## Citation
- **Title:** Rethinking Attention with Performers
- **Authors:** Krzysztof Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song, Andreea Gane, Tamas Sarlos, Peter Hawkins, Jared Davis, Afroz Mohiuddin, Lukasz Kaiser, David Belanger, Lucy Colwell, Adrian Weller (13 authors; first author Choromanski)
- **arXiv:** [2009.14794](https://arxiv.org/abs/2009.14794), v1 submitted 2020-09-30
- **Venue:** ICLR 2021, oral (first page of the PDF; arXiv comment)

## The problem at that moment
Linear attention (Katharopoulos et al., 2006.16236) and Linformer had made attention O(L) but changed the function (a different kernel, or a learned projection), so pretrained softmax Transformers could not be reused and quality depended on the chosen feature map. Sparse methods needed task-specific patterns. The paper wants an **unbiased, provably accurate** linear-time estimator of the actual softmax attention matrix (p. 1-3).

## Mechanism
Plain words: softmax attention's kernel `exp(qᵀk)` has no finite feature map, but it has a random one. Draw `m` Gaussian vectors `ω_i`, make them exactly orthogonal, and map each query and key to positive features so that `E[φ(q)ᵀφ(k)] = exp(qᵀk)`. Then use associativity (as in linear attention): compute `K'ᵀV` once, multiply by `Q'`. This is FAVOR+: Fast Attention Via positive Orthogonal Random features (p. 1, 5).

$$SM(x,y)=\exp(x^\top y)=\mathbb{E}_{\omega\sim N(0,I_d)}\!\Big[\exp\!\big(\omega^\top x-\tfrac{\|x\|^2}{2}\big)\exp\!\big(\omega^\top y-\tfrac{\|y\|^2}{2}\big)\Big]\quad(\text{Lemma 1, p. 4})$$
$$\widehat{\mathrm{Att}}_{\leftrightarrow}(Q,K,V)=\hat D^{-1}\big(Q'((K')^\top V)\big),\quad \hat D=\mathrm{diag}\big(Q'((K')^\top\mathbf 1_L)\big)$$

Positive features: `φ(x) = exp(-‖x‖²/2)/√m · (exp(ω_1ᵀx), …, exp(ω_mᵀx))`; a hyperbolic variant with `exp(±ω_iᵀx)` has lower variance (p. 4). Shapes: `Q', K' [B, H, L, r]` with `r = m`, `V [B, H, L, d]`, `K'ᵀV [B, H, r, d]`.

## Complexity
Time O(L·r·d), space O(L·r + L·d + r·d) versus O(L²·d) and O(L² + L·d) for softmax (p. 3). Causal case via prefix sums (Appendix B.1). Decode: constant state per head, `r·d + r` numbers (e.g. r = 256, d = 64 gives 16,640 numbers per head), independent of context length (my arithmetic from the prefix-sum form). Random-feature approximation needs `m = Θ(d log d)` (p. 5-6, App. F).

## What it buys / what it costs
- Buys: the first effective **unbiased** linear-time estimator of softmax attention (conclusion, p. 8); backwards compatible with pretrained Transformers after a small finetune (Fig. 5 left); generalised attention with any kernel (ReLU works best on proteins, p. 8).
- Costs: needs positive features; trigonometric features give "negative-diagonal-values renormalizers" and unstable training (p. 4, D.3); random features must be **redrawn** periodically on larger data (p. 7); extra hyper-parameters `m`, orthogonality, redraw schedule; approximation error compounds through layers (Fig. 14); linear attention variants are weaker at exact recall.

## When I would pick it
Very long sequences where reusing softmax weights matters (proteins, images); not when a sparse or sliding-window pattern with a plain kernel already works.

## Implementation notes for our PyTorch reproduction
- Orthogonalise the `ω` blocks by Gram-Schmidt (one-time O(m d²), p. 5, App. B), the ORF construction requires `m ≤ d` (p. 5), so stack independent orthogonal blocks if you need more features.
- Positive features: `exp(ωᵀx − ‖x‖²/2)`; subtract a per-row (or global) max inside the exponent for numerical stability before the exp.
- Renormalise with `D̂^{-1}` and drop explicit `√d` by scaling `q, k` by `d^{-1/4}` (p. 4).
- Redraw `ω` every few hundred steps on long-training tasks (Fig. 5, right; App. B.2).
- Reference settings (App. A.2-A.3, p. 15): 256 features, `ortho_features=True`, `renormalize_attention=True`, numerical stabiliser 1e-6, ReLU-kernel epsilon 1e-3 for the ReLU variant; training defaults grad clip 0.5, weight decay 0.1, dropout 0.1, fixed LR 1e-3, Adam β = (0.9, 0.98), ε = 1e-9. TrEMBL model (n_heads, n_layers, d_ff, d) = (8, 36, 1024, 512) (p. 8).
- Unidirectional case uses prefix sums, not a masked L×L matrix.

## Reported results worth reproducing
ImageNet64 (L = 12,288, Fig. 7 left): Performer with 6 layers matches Reformer with 12; Performer 12 matches Reformer 24 (p. 8). Concatenated TrEMBL (L = 8,192, Fig. 7 right): the small regular Transformer saturates near 19% accuracy while the Performer reaches about 24% (p. 8). Fig. 4 (p. 7): MSE lower for orthogonal than i.i.d. features and for positive than trigonometric features (L = 4096, d = 16).

## Connections
- Fixed from Linear Attention: unbiased estimator of the true softmax kernel rather than a different kernel.
- Fixed from Reformer/Linformer: approximates softmax directly with no hashing or fixed-length projection; Reformer and Linformer drop in accuracy on proteins (Fig. 6).
- Later: delta-rule and gated linear attention moved away from approximating softmax and toward better recurrent memory updates.
