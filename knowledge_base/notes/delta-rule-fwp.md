# Delta rule for linear attention (Fast Weight Programmers)

## Citation
Schlag, Irie, Schmidhuber. "Linear Transformers Are Secretly Fast Weight Programmers." arXiv:2102.11174, v1 22 Feb 2021 (arXiv API `<published>`). ICML 2021 (Proceedings of the 38th ICML, per the paper's first page). Code: github.com/ischlag/fast-weight-transformers.

## The problem at that moment
Linear attention (Katharopoulos 2020, Performer) made attention O(T) but quality lagged softmax, and nobody could say why. The paper's answer: the state is a fixed-size associative memory that only ever *adds* (p. 4). Once the sequence is longer than the key dimension, old associations interfere and can never be corrected.

## Mechanism
Plain words: linear attention is a 1991-style "fast weight programmer". A slow network writes a key/value pair into a matrix of fast weights with an outer product; reading is a matrix-vector product with the query. The paper keeps that frame but replaces the purely additive write with an error-correcting write: first read what the memory currently stores under the new key, then overwrite only the difference, scaled by a learned write strength beta in [0, 1]. This is the Widrow-Hoff delta rule (p. 4).

Additive linear attention, with `W: [B, H, d_value, d_dot]` (p. 3):
$$W^{(i)} = W^{(i-1)} + v^{(i)} \otimes \phi(k^{(i)}), \quad y^{(i)} = W^{(i)}\phi(q^{(i)})$$
Delta update (Eq. 20-25, p. 4):
$$\bar v^{(i)} = W^{(i-1)}\phi(k^{(i)}),\quad \beta^{(i)} = \sigma(W_\beta x^{(i)})$$
$$W^{(i)} = W^{(i-1)} + \beta^{(i)}\,(v^{(i)} - \bar v^{(i)}) \otimes \phi(k^{(i)})$$
Sum normalisation (Eq. 29, p. 5): divide `phi(k)` and `phi(q)` by the sum of their components.

## Complexity
Training: O(T d_value d_dot) per head, written as a sequential recurrence (the paper uses custom CUDA kernels, p. 9; chunk-parallel training only came in 2024). Decode state: one matrix per head per layer, `d_value * d_dot` values, constant in T; bytes per token of context = 0. In the medium WikiText config the state is 0.13 M numbers (p. 9). Softmax decode cache grows as `2 * H * d_head * T` per layer.

## What it buys / what it costs
Buys: constant-size state; the ability to overwrite stale key-value pairs; no need for positional encoding (Table 3, p. 8); an unbounded context at constant memory (Table 4: Delta Network test ppl 29.4 vs Linear Transformer >260 without context truncation, p. 9).
Costs: still below softmax at equal size (Table 2: medium test ppl 31.5 vs 29.6, p. 8); capacity capped at d_dot associations (p. 7); an inherently sequential update in this paper, so training speed relies on a custom kernel; DPFP raises capacity only by enlarging the state (`d_dot = 2*d_key*nu`).

## When I would pick it
When decode memory must be constant and the task needs recall with revision (in-context key-value overwrite). It is the base of DeltaNet and Gated DeltaNet.

## Implementation notes for our PyTorch reproduction
- phi options: ELU+1 (Eq. 30), FAVOR+ with m random features, or DPFP (Eq. 37, `d_dot = 2*d_key*nu`) (pp. 5-6).
- Use sum normalisation with phi; without it the models diverged (p. 8). Attention normalisation (Eq. 26-28) was worse; no positional encoding was best.
- beta is `sigmoid(W_beta x)`, a single scalar per head per token. W(0)=0.
- WikiText-103 setup: 16 layers, 8 heads, FF 2048; small D=128 L=256, medium D=256 L=384; dropout 10%, Adam lr 2.5e-4, 2000 warm-up steps (pp. 8, 15-16).
- Retrieve with the OLD memory before writing (Eq. 20 uses `W^(i-1)`); mixing the order is the easy bug.

## Reported results worth reproducing
- Retrieval capacity test, d_key=64: linear attention starts failing at ~60 keys; DPFP-1/2/3 at ~128/256/384 (p. 7).
- WikiText-103 test ppl, small: Transformer 34.1, Linear 38.3, Delta 35.5; medium: 29.6 / 33.0 / 31.5 (Table 2, p. 8).
- No-truncation eval, medium: Delta Network 29.4 vs Transformer-XL 65.5/30.1/27.4/25.5 at growing memory (Table 4, p. 9).
- WMT14 En-De BLEU test: Standard 27.7, Linear 26.8, DPFP(256) 26.9 (Table 1, p. 8).

## Connections
Predecessors: Schmidhuber 1991-93 fast weights; Widrow-Hoff 1960; Schlag et al. 2021 "Learning Associative Inference Using Fast Weight Memory" (arXiv 2011.07831, 16 Nov 2020), which the paper cites for the rule. The 2024 paper "Parallelizing Linear Transformers with the Delta Rule over Sequence Length" (2406.06484) made it hardware-efficient; Gated DeltaNet adds a forget gate. See also RetNet, GLA (decay-gated variants).
