# RWKV-7 "Goose": generalised delta rule

Added by the KB. Page numbers are PDF pages of arXiv v2 (2503.14456).

## Citation
Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Xingjian Du, Haowen Hou, Jiaju Lin, Jiaxing Liu, et al. (18 authors). "RWKV-7 'Goose' with Expressive Dynamic State Evolution." arXiv:2503.14456, v1 2025-03-18. Venue: none confirmed.

## The problem at that moment
Linear RNN layers (Mamba2, DeltaNet, Gated DeltaNet) use a scalar or restricted decay and a scalar learning rate; the authors want a more expressive transition that can do state tracking beyond TC^0 while staying parallelisable (abstract, p. 1).

## Mechanism
Plain words: a delta-rule state update in which the decay is a vector, and the "in-context learning rate" is also a vector, with a relaxed value-replacement rule, so each channel can forget and overwrite at its own rate.

State update (Table 1, p. 3; shapes follow the paper's `wkv_t` convention, value-by-key matrix per head):

- RWKV-7: `S_t = S_{t-1} ( diag(w_t) - kappa-hat_t^T (a_t (.) kappa-hat_t) ) + v_t^T k_t` (Table 1, p. 3; eq. 17, p. 8), with vector-valued decay `w_t`, vector in-context learning rate `a_t`, and a replacement key `kappa-hat_t` that is distinct from the written key `k_t` (the relaxed value-replacement rule).
- The paper's general family in Table 1: `S_t = S_{t-1} ( diag(w_t) + z_t^T b_t ) + v_t^T k_t`; Gated DeltaNet is the special case with scalar decay and scalar learning rate.
- Equivalent statement (p. 3): "we add a vector-valued state gating mechanism ... Second, we expand the in-context learning rate from a scalar to become vector-valued".

## Complexity
Linear in T for training with chunkwise parallel algorithms; decode state is a matrix per head, constant in T; no KV cache.

## What it buys / what it costs
Buys: a 2.9B-parameter model reaches a new 3B state of the art on multilingual tasks and matches the English 3B state of the art while trained on far fewer tokens than comparable models (p. 1); the authors show it can track state and recognise all regular languages, beyond the TC^0 limit of standard Transformers (p. 1). Costs: more intricate kernel; 3.1T-token RWKV World v3 corpus built by the authors (p. 3); results are the authors' own.

## When I would pick it
When you want the most expressive recurrent layer in the delta-rule family and have the engineering budget for non-standard kernels.

## Implementation notes for our PyTorch reproduction
Follow the paper's Table 1 recurrence and its chunkwise algorithm (eq. 17-18, p. 8); the decay `w_t` is parameterised to favour "a smaller condition number for diag(w_t)" for training stability (p. 7).

## Reported results worth reproducing
Table of RWKV-7 vs other 3B models on multilingual and English suites; associative-recall results (Sec. 7.3).

## Connections
Generalises `deltanet` and `gated-deltanet` (vector decay, vector learning rate); `kimi-linear` makes a similar channel-wise decay choice; earlier RWKV versions are in the 2021-2023 notes.
