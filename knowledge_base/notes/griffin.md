# Griffin: gated linear recurrences mixed with local attention

Added by the KB. Page numbers are PDF pages of arXiv v1 (2402.19427).

## Citation
Soham De, Samuel L. Smith, Anushan Fernando, Aleksandar Botev, George Cristian-Muraru, Albert Gu, Ruba Haroun, Leonard Berrada, et al. (17 authors; Google DeepMind). "Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models." arXiv:2402.19427, v1 2024-02-29. Venue: none confirmed (arXiv comment: "25 pages, 11 figures").

## The problem at that moment
Transformers' KV cache grows with context; RNNs have constant state but had been hard to train at scale and were weaker at recall. The paper proposes a gated linear recurrence (RG-LRU) and combines it with local attention (p. 1-2).

## Mechanism
Plain words: a diagonal real-valued linear recurrence with input and recurrence gates, stacked in blocks with 1D convolution; every third temporal-mixing block is a local sliding-window multi-query attention.

RG-LRU (eq. 1-4, p. 4):

- `r_t = sigmoid(W_a x_t + b_a)` (recurrence gate), `i_t = sigmoid(W_x x_t + b_x)` (input gate)
- `a_t = a^{c r_t}`, with `a = sigmoid(Lambda)` and constant `c = 8`
- `h_t = a_t (.) h_{t-1} + sqrt(1 - a_t^2) (.) (i_t (.) x_t)`, `y_t = h_t`; the recurrence is diagonal, so every op is element-wise.
- Model layout (p. 5): "alternating two residual blocks with one local attention block" (recurrent, recurrent, local MQA); local attention window 1024 tokens unless stated; training sequence 2048.

## Complexity
- Training: linear in T for the recurrence (custom TPU kernel since diagonal RNNs are memory-bound, p. 2); local attention `O(T w)`.
- Decode state: constant: RG-LRU hidden state plus a KV cache bounded by the 1024-token window.

## What it buys / what it costs
Buys: Hawk-3B exceeds the reported Mamba-3B on downstream tasks with half the tokens; Griffin-7B and -14B match Llama-2 while trained on about 7x fewer tokens (300B tokens, p. 2); training efficiency comparable to Transformers on TPU-v3 (p. 2). Costs: real-valued diagonal recurrence has no delta-rule overwrite; local window limits exact recall beyond 1024 tokens.

## When I would pick it
For a first hybrid recurrent + local attention design with a clean decode-memory bound.

## Implementation notes for our PyTorch reproduction
Compute `a^{c r_t}` in log space for stability (App. A); residual block: RMSNorm, temporal-mixing block, RMSNorm, gated MLP; recurrent block has a conv branch (Conv1D before RG-LRU) and a GeLU gate branch.

## Reported results worth reproducing
Scaling curves up to 14B and 300B-token comparisons with Llama-2 and Mamba (Fig. 1, p. 2; Section 3.2).

## Connections
Direct ancestor of Gated DeltaNet-H1 (`gated-deltanet`: "following Griffin and Samba, we combine linear recurrent layers with sliding window attention", p. 6) and the SWA hybrids `gemma3` and `mimo-v2-flash`.
