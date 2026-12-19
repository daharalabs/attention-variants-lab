# Titans: Learning to Memorize at Test Time

Page numbers are PDF pages of arXiv v1 (2501.00663).

## Citation
Ali Behrouz, Peilin Zhong, Vahab Mirrokni. "Titans: Learning to Memorize at Test Time." arXiv:2501.00663, v1 submitted 2024-12-31 (arXiv API `published` 2024-12-31T22:32:03Z; the arXiv ID is 2501 but the date is December 2024). Venue: none confirmed in the PDF or API.

## The problem at that moment
Attention is an accurate but short-window memory with quadratic cost; linear recurrent models compress history into a fixed matrix that saturates on long inputs (p. 1). Titans asks for a separate long-term memory that keeps learning at inference time.

## Mechanism
Plain words: a small neural network (the "neural memory") is trained online while the sequence streams by. The "surprise" of a token is the gradient of an associative-memory loss; momentum carries surprise across tokens; a decay gate forgets. Attention (windowed) acts as short-term memory (p. 3).

With keys and values `k_t = x_t W_K`, `v_t = x_t W_V` (`d_in x d_in`, eq. 11) and memory network `M`:

- loss `l(M_{t-1}; x_t) = || M_{t-1}(k_t) - v_t ||^2` (eq. 12, p. 6)
- surprise with momentum: `S_t = eta_t S_{t-1} - theta_t grad l(M_{t-1}; x_t)` (eq. 14, p. 6); `eta_t` is data-dependent surprise decay, `theta_t` the data-dependent step size
- update with forgetting: `M_t = (1 - alpha_t) M_{t-1} + S_t` (eq. 13, p. 6); `alpha_t in [0,1]` forgets
- retrieval: `y_t = M*(q_t)` without a weight update
- training parallelism: split the sequence into chunks of size `b`; mini-batch gradients are computed with matmuls, and momentum via a parallel associative scan (p. 7-8)

Three ways to wire memory with attention (p. 8-11): **MAC** (retrieve a memory summary, prepend persistent tokens and memory to each segment, run full causal attention inside the segment, write back), **MAG** (sliding-window attention branch gated against the memory branch) and **MAL** (memory layer feeding attention). Persistent memory: `N_p` learnable, input-independent tokens prepended.

## Complexity
- Training: windowed attention `O(T w)` plus memory updates that are linear in T with chunked matmuls.
- Decode state: constant: the window KV cache plus the parameters of the memory network `M` (memory depth `L_M` layers; the paper studies `L_M = 1..4`, p. 15). Cache bytes do not grow with context.

## What it buys / what it costs
Buys: reports scaling beyond 2M tokens with higher needle-in-a-haystack accuracy than baselines (p. 1, 17); deeper memory improves perplexity at long lengths (Figure 7, p. 15).
Costs: inner-loop optimisation inside the forward pass is harder to implement and kernelise; deeper memory is slower (linear trend in training throughput with `L_M`, p. 15); results are at 170M-760M parameters on FineWeb-Edu only.

## When I would pick it
For extreme-length streaming where a constant-size, learned, writable memory beats a KV cache, and you can accept research-code maturity.

## Implementation notes for our PyTorch reproduction
- Scales and data (p. 12): 170M/340M/400M trained on 15B tokens, 760M on 30B tokens, FineWeb-Edu.
- Use 1D depthwise-separable convolutions after q, k, v projections (p. 11).
- Make `alpha, theta, eta` functions of the chunk instead of the token for speed (p. 8); data-dependent per-token versions are more expressive.
- Baselines to match: Transformer++, RetNet, GLA, Mamba, Mamba2, DeltaNet, TTT, Gated DeltaNet, Samba.

## Reported results worth reproducing
- Table 1 (p. 13), 760M / 30B tokens, average accuracy: Titans MAC 52.51, MAG 52.50, MAL 50.97, LMM-only 51.56; Gated DeltaNet-H2 51.49; Samba 51.08; Gated DeltaNet 49.69; Transformer++ 48.69.
- Wiki ppl at 760M: MAG 18.61, MAC 19.93, Gated DeltaNet-H2 19.88.
- BABILong (Figure 6, p. 14) and S-NIAH (Table 2).

## Connections
Builds on `ttt` (test-time training layers), `deltanet` / `gated-deltanet` (memory as online regression with decay). Compared head-to-head with Gated DeltaNet. See also the LightningLM Memory Stream (`lightninglm-v4`) for a far simpler cross-chunk state.
