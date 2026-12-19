# Mamba-2 and State Space Duality (SSD)

Added by the KB (not on the original candidate list). Page numbers are PDF pages of arXiv v1 (2405.21060).

## Citation
Tri Dao, Albert Gu. "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality." arXiv:2405.21060, v1 2024-05-31. Venue: ICML 2024 (arXiv comment "ICML 2024").

## The problem at that moment
Mamba (Dec 2023, covered in the 2021-2023 notes) matched Transformers on language modelling with a linear-time selective SSM, but its scan could not use matrix-multiplication units, and the theory of SSMs and attention was disconnected (p. 1-2).

## Mechanism
Plain words: restrict the SSM's state matrix `A_t` to a scalar times identity and use a larger head dimension `P`. The sequence map is then a semiseparable matrix `M`, which can be computed either as a linear recurrence (SSM view) or as masked attention-like matmul `(L (.) Q K^T) V` with a 1-semiseparable decay mask `L` (quadratic view). A chunked algorithm uses the quadratic form inside chunks and the recurrence between chunks (p. 18-20).

- SSD layer = selective SSM with (i) `A_t` scalar-times-identity, (ii) head dimension `P in {64, 128}` instead of `P = 1` (p. 5).
- Matrix form `y = M x`, `M` N-semiseparable: every lower-triangular submatrix has rank at most N (Definition 3.1, p. 7).
- Chunkwise: for chunk length Q, diagonal blocks via dual quadratic form, off-diagonal blocks through the hidden state; each chunk step is an `(N, Q) x (Q, P)` matmul (p. 19-20).

## Complexity
- Training `O(T N P)` through chunked matmuls; state per head `N x P` at decode, constant in T; no KV cache.
- Dedicated SSD kernel is 2-8x faster than Mamba's selective scan, allows state sizes up to 8x larger, crosses over FlashAttention-2 at sequence length 2K and is 6x faster at 16K (p. 2).

## What it buys / what it costs
Buys: tensor-core-friendly SSM training; a clear bridge between attention and SSMs; Mamba-2 2.7B on 300B Pile tokens beats Mamba-2.8B, Pythia-2.8B and Pythia-6.9B (p. 3). Costs: scalar-per-head decay is less expressive than Mamba's diagonal (the paper says the change slightly decreases expressive power, p. 5); fixed-size state hurts exact recall (why hybrids exist).

## When I would pick it
As the efficient linear-state baseline; Gated DeltaNet extends its scalar decay with a delta-rule write (`gated-deltanet`).

## Implementation notes for our PyTorch reproduction
Scalar `a_t` per head per step; head dim 64 or 128; state size N is a free hyper-parameter; use the chunked SSD algorithm (diagonal quadratic + low-rank off-diagonal) rather than a sequential scan.

## Reported results worth reproducing
Speed comparison versus FlashAttention-2 and Mamba scan (p. 2); Pile scaling and zero-shot evaluations (p. 3 and experiments).

## Connections
Gated DeltaNet's decay term is "the Mamba2 gating" (`gated-deltanet`, p. 1); Griffin and Samba-style hybrids (`griffin`); Titans (`titans`) and TTT (`ttt`) compare against it.
