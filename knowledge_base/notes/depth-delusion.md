# The Depth Delusion: why transformers should be wider, not deeper

Not an attention mechanism: an architecture-shape scaling-law paper. It is included (family `foundation`) because the repo replicates it. Page numbers are PDF pages of arXiv v1 (2601.20994). The text layer is two-column and partly interleaved, so I re-extracted it in reading order and checked every number below against that extraction.

## Citation
Md Muhtasim Munif Fahim, Md Rezaul Karim (Data Science Research Lab, Department of Statistics, University of Rajshahi, Bangladesh). "The Depth Delusion: Why Transformers Should Be Wider, Not Deeper." arXiv:2601.20994, v1 2026-01-28 (PDF header: "Preprint. January 30, 2026"). Venue: none (preprint). Code and logs "will be released upon acceptance" (p. 11), so no public reference implementation exists.

## The problem at that moment
Neural scaling laws predict loss from parameters N and tokens T but not from how parameters are arranged. Practitioners kept growing depth (GPT-3 96 layers, PaLM 118). The authors ask whether more layers keep helping (p. 1).

## Mechanism (claim)
Gradient starvation: the gradient at layer l decays exponentially with distance from the top: `||grad_l L|| ~ ||grad_D L|| exp(-(D - l)/tau(W))` (eq. 2, p. 3), with a "gradient persistence length" `tau(W)` that grows with width. When `D > tau(W)`, early layers learn poorly.

## The two critical-depth formulas (both appear; they are different functional forms)
1. **Power law** (Hypothesis 3.3, eq. 4, p. 4): `D_crit(W) ∝ W^0.44` ("sublinear"). Supported by a fit of the measured persistence length, `tau = c W^a` with `c = 2.06, a = 0.44, R^2 = 0.982` (p. 6); the log alternative `tau = c ln W`, `c = 5.79`, fits worse, `R^2 = 0.595` (p. 6). The paper gives no proportionality constant for `D_crit` itself.
2. **Log fit** used for every number in the paper: `D_crit ≈ 2.43 ln W` ("a practical approximation in our experimental range W in [256, 1536]", p. 4; `kappa = 2.43`, 95% CI [2.09, 2.77], Table 1, p. 5). Values: W = 512 -> 15.2, W = 1024 -> 16.9, W = 1536 -> 17.8 (p. 5). Audit values (Table 4, p. 6): GPT-3 (W = 12,288) 22.9, PaLM (18,432) 23.9, Llama-3 70B (8,192) 21.9, versus actual depths 96, 118, 80 (ratio 3.6-4.9x).

My check (see ERRATA): the two forms agree only near W = 512. Anchoring a power law to 15.2 at W = 512 gives `D_crit` of about 24.6 at W = 1536 and 61.5 at W = 12,288, versus 17.8 and 22.9 from the log fit.

## Loss model (Ansatz 3.4, p. 4)
`L(D, W, T) = A/N^alpha + B/T^delta + Phi(D, W)`, `Phi = (gamma / W^mu) max(0, (D - D_crit)/D_crit)`, `N ≈ 12 D W^2 (+ 2 V W embeddings)`, `C ≈ 6 N T`. Fitted (Table 1, p. 5): `a = 0.44 [0.38, 0.50]`, `kappa = 2.43 [2.09, 2.77]`, `alpha = 0.22 [-0.21, 0.65]`, `gamma = 0.18 [0.05, 0.31]`, `mu = 0.35 [0.12, 0.58]`. Fit quality `R^2 = 0.922`, RMSE 0.113 nats over 30 architectures (p. 5). Corollary 3.5 (eq. 7): `D* ∝ C^0.12`, `W* ∝ C^0.34`, so width grows `0.34/0.12 ≈ 2.8x` faster in exponent.

## Complexity / cost
Parameter count `N ≈ 12 D W^2 + 2 V W` (V = 50,257 GPT-2 BPE). No attention change; every model is a pre-LN decoder with RoPE, GELU, no dropout (p. 4).

## What it buys / what it costs
Buys: a falsifiable, cheap-to-test rule for choosing shape. Costs: one seed, a handful of points per width, a fit of a post-hoc functional form, and the inconsistencies listed in `era3_ERRATA.md`; the extrapolation to 70B-540B models is explicitly "theoretical" (Table 4 caption, p. 6).

## When I would pick it
As a hypothesis to test in our own sweep, not as a design rule, until the sweep reproduces the U-shape at fixed width.

## Implementation notes for our PyTorch reproduction (sweep spec from the paper)
- Data: SlimPajama-627B, GPT-2 BPE (vocab 50,257), single pass; `seq = 1024`, batch 256 sequences (262,144 tokens) (p. 4, Table 5 p. 12).
- Optimiser (p. 4, 12): AdamW, `beta = (0.9, 0.95)`, `eps = 1e-8`, peak LR 3e-4, cosine to 3e-5, 2,000 warm-up steps, weight decay 0.1, grad clip 1.0, bf16, no dropout; gradient checkpointing for 1B-7B.
- Grid (p. 4): baseline depths `{2, 4, 8, 12, 16, 24, 32}` x widths `{256, 512, 1024, 1536}` (18 of the 28 combinations are actually run, 27M-609M parameters); large-scale depths `{12, 16, 24, 32, 40, 48, 56, 64, 72, 80}` with widths 1584-4096 (12 configurations); total 30. The configurations actually listed (Table 6, p. 13): baseline W = 256: D in {2, 8, 16}; W = 512: D in {2, 4, 8, 12, 16, 24, 32}; W = 1024: D in {2, 8, 16}; W = 1536: D in {2, 4, 8, 12, 16} (so 18 of the 28 grid points); 1B: (12,2560), (24,1792), (48,1280), (64,1152), (80,1024); 3B: (16,3840), (24,3072), (40,2432), (56,2176), (72,1792); 7B: (32,4096), (64,2816).
- Tokens: baselines 6.4B tokens (about 1% of the corpus); large-scale "up to 140B" (p. 5); the appendix instead says Chinchilla-optimal tokens for each size (p. 17), and per-model token counts are not tabulated. Footnote 2 (p. 6) gives training FLOPs 5.89e21 (32L) and 5.30e21 (64L); with `C = 6 N T` that implies about 143B and 138B tokens for the two 7B runs (my arithmetic).
- Seeds: a single fixed seed, 42, for init and shuffling in all runs (p. 5, 12). Standard errors for large runs come from variance over the final 10% of tokens of a single seed (Table 3 caption, p. 6).
- Verify parameter counts with `12 D W^2 + 2 V W`: 16 x 512 gives 101.8M vs 102.1M reported.

## Reported results worth reproducing
- Table 2 (p. 5): W = 512: 16L 102.1M loss 3.435; 24L 127.3M (+25%) 3.468; 32L 152.4M (+50%) 3.441.
- Fixed depth 16 (p. 5): W = 256 / 512 / 1024 / 1536 -> 38.5M / 102M / 305M / 609M parameters, loss 3.929 / 3.435 / 3.128 / 3.049.
- Fixed width 512 (p. 5): D = 2 / 8 / 16 / 24 -> loss 3.945 / 3.543 / 3.435 / 3.468.
- Best architecture 16L x 1536W, 609M, loss 3.049 (p. 5).
- Table 3 (p. 6): 1B 24L/1792 2.821 +/- 0.008 vs 80L/1024 2.978 +/- 0.011 (+0.16); 3B 40L/2432 2.519 +/- 0.006 vs 72L/1792 2.681 +/- 0.009 (+0.16); 7B 32L/4096 2.298 +/- 0.006 vs 64L/2816 2.417 +/- 0.008 (+0.12).
- Table 6 (p. 13): 7B rows 6,863.1M / loss 2.298 and 6,379.7M / 2.417 (abstract quotes 6.86B and 6.38B). Footnote 2 (p. 6): training FLOPs 5.89e21 vs 5.30e21.
- Table 8 (appendix, p. 18) "Audit of Flagship Models": GPT-3 depth 96, width 12,288, predicted D_crit about 23 ("4x too deep"); PaLM 118, 18,432, about 24 ("5x"); Llama 2 70B 80, 8,192, about 22 ("3.6x"), using `D_crit ≈ 2.4 log W`.

## Connections
Cited by `lightninglm-v4` (p. 11) to fix depths (8 and 20 layers) and spend capacity on width and experts. Related scaling-law context (Kaplan, Chinchilla) is in earlier eras; there is no attention-mechanism connection beyond shape choice for attention stacks.
