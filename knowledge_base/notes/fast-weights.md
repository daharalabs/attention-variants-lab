# Fast weights: attending to the recent past with an outer-product memory

## Citation
- **Title:** Using Fast Weights to Attend to the Recent Past
- **Authors:** Jimmy Ba, Geoffrey Hinton, Volodymyr Mnih, Joel Z. Leibo, Catalin Ionescu
- **arXiv:** [1610.06258](https://arxiv.org/abs/1610.06258), v1 submitted 2016-10-20
- **Venue:** NeurIPS (NIPS) 2016 (listing on proceedings.neurips.cc under /paper/2016; the arXiv entry carries no venue field)

## The problem at that moment
Recurrent networks keep temporary memory only in neural activities (O(H) capacity), which is too fast for long-term synaptic plasticity and, the authors argue, inconsistent with short-term synaptic plasticity in the brain (p. 2). Memory-augmented models (Neural Turing Machine, Memory Network) need explicit decisions of where and when to read or write.

## Mechanism
Plain words: keep an extra, rapidly decaying weight matrix `A` that stores recent hidden states by a Hebbian outer-product rule. The next hidden state is a settling process in which `A` feeds back the stored past. Unrolled, this is "a kind of attention to the recent past", with attention strength set by the scalar product between the current hidden vector and each earlier one, decayed by `λ^{age}` (p. 3). That is exactly an unnormalised linear (kernel-free) attention over past states.

$$A(t)=\lambda A(t-1)+\eta\,h(t)h(t)^\top,\qquad h_{s+1}(t+1)=f\big(\mathrm{LN}[Wh(t)+Cx(t)+A(t)h_s(t+1)]\big)$$
$$A(t)=\eta\sum_{\tau=1}^{t}\lambda^{t-\tau}h(\tau)h(\tau)^\top$$

`W, C` are the slow weights (trained by SGD); `A` is the fast memory, `h_0(t+1) = f(Wh(t)+Cx(t))` initialises the inner loop of `S` steps (Eq. 1-5, pp. 3-4). Shapes: `h [B, H]`, `A [B, H, H]` (never materialised when T < H, because `A h = η Σ λ^{t-τ} h(τ)(h(τ)·h)` can be computed from stored vectors, p. 3).

## Complexity
Per step O(H²) if `A` is stored, or O(t·H) from the unrolled sum; state is O(H²) per sequence, independent of how many steps have been written (no growing cache). Decode: constant state `H²`.

## What it buys / what it costs
- Buys: O(H²) temporary memory instead of O(H); no read/write controller; trained end to end; outperforms LSTM at equal hidden size on associative retrieval (Table 1).
- Costs: memory capacity still bounded by `H²`; decay is fixed (λ), so no selective forgetting; the inner loop adds cost; results are on small tasks (associative retrieval, MNIST glimpses, facial expressions); layer normalisation inside the loop is needed for stability (p. 4).

## When I would pick it
As the conceptual ancestor of linear attention, DeltaNet and other matrix-state recurrent layers; not for competitive language modelling.

## Implementation notes for our PyTorch reproduction
- Fast learning rate η = 0.5; decay λ = 0.95 in the main text (p. 4) and 0.9 in the appendix hyper-parameter list (p. 10): the paper is internally inconsistent, so treat both as candidates.
- Layer normalisation inside every inner-loop iteration makes the memory "more robust to the choice of learning rate and decay hyper-parameters" (p. 4).
- Slow recurrent weights initialised to scaled identity (0.05) with ReLU; IRNN baseline uses 0.5 scaling (p. 10).
- One fast-weight update per time step; more inner-loop iterations performed similarly (p. 10).

## Reported results worth reproducing
Associative retrieval error (Table 1, p. 5), R = 20 / 50 / 100: IRNN 62.11% / 60.23% / 0.34%; LSTM 60.81% / 1.85% / 0%; A-LSTM 60.13% / 1.62% / 0%; Fast weights 1.81% / 0% / 0%.

## Connections
- First appearance of the principle: Hinton and Plaut (1987) proposed fast weights and Schmidhuber (1991-93) fast-weight programmers trained end to end, which this paper cites on pp. 1-2; Schlag et al. (arXiv 2102.11174, 2021) show linearised attention equals Schmidhuber's fast weight programmers.
- Fixed in later work: Katharopoulos et al. (2020) make it parallelisable over time with kernelised attention; the delta rule (DeltaNet, Gated DeltaNet) replaces the pure additive outer product with an error-correcting update.
