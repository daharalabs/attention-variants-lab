# Mamba: selective state space model

## Citation
Gu, Dao. "Mamba: Linear-Time Sequence Modeling with Selective State Spaces." arXiv:2312.00752, v1 1 Dec 2023 (arXiv API `<published>`); PDF read is v2 (31 May 2024). Venue not on the arXiv record or PDF first page. The reference code repo state-spaces/mamba was created 2023-12-01 (GitHub API). An earlier double-blind conference submission may exist but could not be checked (the OpenReview API demands a bot challenge), so the launch date stays at the arXiv date.

## The problem at that moment
Subquadratic models (linear attention, gated convolutions, S4 and other structured SSMs) had not matched attention on language. The paper's diagnosis: they are linear time-invariant (LTI), so the dynamics `(A, B)` cannot depend on the token, and they fail at tasks needing content-based selection such as Selective Copying and Induction Heads (Fig. 2, p. 6). Selective models cannot use the global convolution trick, so a naive recurrence would be slow (Sec. 3.3).

## Mechanism
Plain words: a per-channel linear recurrence with a state of size N, whose step size `Delta` and projections `B`, `C` are computed from the current token. A large `Delta` resets and writes the new token; a small `Delta` ignores it, so the model chooses what to remember or forget. Training uses a fused parallel scan on GPU that never writes the expanded state to HBM.
Discretised recurrence per channel: `h_t = Abar_t h_{t-1} + Bbar_t x_t`, `y_t = C_t h_t`, with `Abar = exp(Delta A)`.
Selection (Algorithm 2, p. 6), `x: [B, L, D]`:
$$B,C:[B,L,N]\leftarrow s_B(x),s_C(x),\quad \Delta:[B,L,D]\leftarrow\mathrm{softplus}(\mathrm{Param}+s_\Delta(x)),\ s_\Delta(x)=\mathrm{Broadcast}_D(\mathrm{Linear}_1(x))$$
`A: [D, N]` is a (diagonal) parameter, S4D-Real init `A_n = -(n+1)` (p. 5). Architecture (Sec. 3.4, p. 7): one homogeneous block with expansion `E = 2` and a SwiGLU-style gate, two stacks of the block match the `12 D^2` parameters of attention+MLP; no attention and no separate MLP.

## Complexity
Training: O(B L D N) time with a work-efficient parallel scan; the fused kernel is 40x faster than a standard implementation (Fig. 8 caption, p. 15) and uses memory comparable to FlashAttention (p. 7). Decode: constant per token; state `D * N` per layer (times E), no KV cache. Paper claims 5x higher inference throughput than Transformers (abstract, p. 1).

## What it buys / what it costs
Buys: linear scaling in length, results improving up to million-token sequences on real data, Mamba-3B beats same-size Transformers and matches ones twice its size (abstract); Mamba-2.8B Pile ppl 6.22, LAMBADA ppl 4.23, average zero-shot 63.3 vs GPT-J-6B 63.0 (Table 3, p. 12).
Costs: no convolution mode, so the scan must be a custom kernel; hardware-specific; a finite state compresses context, so exact long-range recall and copying are weaker than attention (the paper's own motivation, Sec. 3.1, p. 5); evidence at up to about 3B parameters and 300B tokens (Table 3); selection works through three input-dependent parameters whose individual contributions are only ablated on small models (Sec. 4.6).

## When I would pick it
When you need constant-memory decoding and linear training cost and can accept a custom kernel; hybrids with attention layers are the safer pick when recall matters.

## Implementation notes for our PyTorch reproduction
- Reference defaults in the public code (state-spaces/mamba `mamba_simple.py`, read from GitHub): `d_state=16`, `d_conv=4` (causal depthwise conv before the SSM), `expand=2`, `dt_rank=ceil(d_model/16)`, `dt_min=0.001`, `dt_max=0.1`, `dt_init_floor=1e-4`.
- `Delta` init: sample from Uniform([0.001, 0.1]) then invert the softplus for the bias (p. 9).
- `A = -exp(A_log)` with `A_log = log(1..N)` repeated per channel; keep A, D in fp32.
- Write a plain sequential reference scan first (loop over L), check against any fused kernel; the naive path materialises `[B, L, D, N]`.

## Reported results worth reproducing
- Selective Copying and Induction Heads solved with selection; induction heads trained at length 256 extrapolate to 1,048,576 (Tables 1-2, p. 11).
- Table 3 (p. 12): Mamba-2.8B Pile ppl 6.22, LAMBADA ppl 4.23 / acc 69.2, HellaSwag 66.1, PIQA 75.2, Arc-E 69.7, Arc-C 36.3, WinoGrande 63.5, average 63.3 vs GPT-J-6B 63.0.

## Connections
Successors in this knowledge base: Gated Linear Attention, Gated DeltaNet; compared against H3, Hyena, RetNet, RWKV (Sec. 2, p. 4). Parent: S4 (2111.00396) and H3 (2212.14052). Same group as FlashAttention (Dao).
