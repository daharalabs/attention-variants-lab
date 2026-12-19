# Hyena Hierarchy (added entry)

## Citation
Poli, Massaroli, Nguyen, Fu, Dao, Baccus, Bengio, Ermon, Re. "Hyena Hierarchy: Towards Larger Convolutional Language Models." arXiv:2302.10866, v1 21 Feb 2023 (arXiv API `<published>`; first author Michael Poli, 9 authors). The PDF read is a later version compiled April 21, 2023, labelled "submitted draft". No venue is stated on the arXiv record or first page, so none is recorded.

## The problem at that moment
Subquadratic approximations (low-rank, sparse) "need to be combined with dense attention layers to match Transformers" (abstract). SSM-based long convolutions (S4, GSS, H3) were a step but still needed attention layers or lost on recall and reasoning.

## Mechanism
Plain words: replace attention by a short chain of two ingredients: (1) long convolutions whose filters are generated implicitly by a small network (so filter length is decoupled from parameter count), and (2) element-wise gating by data-dependent projections. Each gate multiplies the running signal, each convolution mixes along the sequence, so the operator is data-controlled like attention but never forms an L x L matrix.
Definition 3.1 (order-N Hyena operator, Eq. 4, p. 6): projections `(v, x^1, ..., x^N)` of the input and learnable filters `h^1, ..., h^N`:
$$z^1_t=v_t,\qquad z^{n+1}_t=x^n_t\,(h^n * z^n)_t,\quad n=1..N,\qquad y_t=z^{N+1}_t$$
Equivalently `y = D_x^N S_h^N ... D_x^2 S_h^2 D_x^1 S_h^1 v` with Toeplitz `S_h` and diagonal `D_x` (p. 6). Filter parametrisation (Fig. 3.1, p. 7): a feed-forward network on a positional encoding of t times an exponential-decay window `exp(-alpha t)`, with alpha varied across channels, plus a bias so filters do not vanish past a length (p. 7). H3 is the N = 2 case with SSM filters (Remark 3.2). Shapes: `u: [B, L, D]`, convolutions per channel via FFT.

## Complexity
`O(N L log^2 L)` per operator (Remark 3.1, p. 6), using FFT convolution `iFFT(DH FFT(pad(u)))` (p. 4). The paper reports Hyena operators twice as fast as highly optimised attention at length 8K and 100x faster at 64K (abstract). Decode: a convolutional model needs the whole history (or a distilled recurrent form); there is no constant-size state in this paper, so per-token decode cost grows with length unlike RWKV/RetNet/Mamba.

## What it buys / what it costs
Buys: more than 50 accuracy points over SSM and other implicit/explicit operators on recall and reasoning tasks at thousands to hundreds of thousands of tokens (abstract); state of the art among dense-attention-free models on WikiText-103 and the Pile, with Transformer quality at 20% less training compute at length 2K (abstract); speed at long lengths.
Costs: FFT convolution is memory-bound at moderate lengths and lacks tensor-core use unless fused; no constant-state recurrent decoding in this paper; results are at modest scale (up to the 1.3B range in follow-up work, not read here); a time-invariant filter, so the selection comes only from gating.

## When I would pick it
Very long sequences (genomics, audio) where O(L log L) convolutions are acceptable and constant-state decoding is not required.

## Implementation notes for our PyTorch reproduction
- Zero-pad to `2L` before FFT; use causal filters (`h_t = 0` for t < 0).
- Implicit filter: FFN(positional encoding of t) times `exp(-alpha t)`, with a per-channel alpha spread over a range, and a bias term (Fig. 3.1, p. 7).
- Order N = 2 recovers H3's structure with free-form filters; the paper's experiments vary the order (not reproduced here).
- Apply a short convolution on projections as in H3 (the exact kernel size is in the appendix, not read).
- Keep the long-convolution FFTs in fp32 for stability.

## Reported results worth reproducing
- Abstract (p. 1): over 50 points of accuracy improvement on recall/reasoning; Transformer quality with 20% less training compute at 2K; 2x faster than optimised attention at 8K and 100x at 64K.
- Numeric tables (WikiText-103 and Pile perplexities) were not read in detail here; see Sections 4-5 of the paper before quoting figures.

## Connections
Generalises H3 and GSS (Remark 3.2); compared against S4, RWKV and RetNet in later papers (Mamba Sec. 2, p. 4). Same group as FlashAttention and H3 (Dao, Fu, Re).
