# Test-Time Training layers (TTT-Linear, TTT-MLP)

Added by the KB. Page numbers are PDF pages of arXiv v4 (2407.04620).

## Citation
Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, et al. (12 authors). "Learning to (Learn at Test Time): RNNs with Expressive Hidden States." arXiv:2407.04620, v1 2024-07-05. Venue: none confirmed (arXiv comment: "The current version contains updates on related work and limitations. All experiments were completed in the first version").

## The problem at that moment
RNN layers have linear complexity but their fixed-size hidden state limits how much long context they can use; Mamba stops improving with context beyond 16K in the paper's plots (p. 1-2).

## Mechanism
Plain words: make the hidden state a small model (a linear layer or a two-layer MLP) and make the state update one step of gradient descent on a self-supervised reconstruction loss, so the hidden state is "trained" while processing even a test sequence (abstract, p. 1).

- Hidden state = weights `W_t` of an inner model; update `W_t = W_{t-1} - eta grad l(W_{t-1}; x_t)` with a self-supervised reconstruction loss `l(W; x_t) = || f(x~_t; W) - x_t ||^2`, where the corrupted input is a learnable low-rank projection `x~_t = theta_K x_t` (Sec. 2.3); output `z_t = f(x_t; W_t)`.
- Mini-batch TTT: gradients are taken per mini-batch of size `b`; `b = 1` is online GD, `b = T` batch GD; the paper chooses `b = 16` for all experiments (p. 7-8).
- Dual form: an equivalent matmul-based computation inside each mini-batch that makes TTT hardware-efficient (p. 3, 9).
- Instantiations: **TTT-Linear** (inner model linear) and **TTT-MLP** (two-layer MLP), evaluated from 125M to 1.3B parameters against a strong Transformer and Mamba (p. 1).

## Complexity
Linear in T for training with mini-batch size `b` and dual form; decode state is the inner model's parameters (constant in T), so no KV cache growth.

## What it buys / what it costs
Buys: TTT-Linear and TTT-MLP match Mamba at 8K context, and TTT-MLP keeps reducing perplexity with more context while Mamba does not after 16K (Fig. 2, p. 2); TTT-Linear is competitive in wall-clock. Costs: TTT-MLP "still faces challenges in memory I/O" (abstract, p. 1); engineering complexity of the inner loop; the authors note limitations in the updated version.

## When I would pick it
As the research-grade alternative to a fixed-matrix state when you want the memory to be a learnable function; see Titans for the momentum-and-forgetting extension.

## Implementation notes for our PyTorch reproduction
`b = 16` mini-batch; dual-form matmuls for output tokens; ablation in Figure 7 (p. 8) trades speed against quality via `b`.

## Reported results worth reproducing
Figure 2 (p. 2) and later figures: perplexity vs context at 125M-1.3B; ablation on mini-batch size (Fig. 7, p. 8).

## Connections
Parent of `titans` (adds surprise momentum and forgetting). DeltaNet-style updates are TTT with a linear inner model and a squared loss (`deltanet`). Compared against by `gated-deltanet`.
