# Multi-Query Attention (MQA)

## Citation
- **Title:** Fast Transformer Decoding: One Write-Head is All You Need
- **Author:** Noam Shazeer (Google)
- **arXiv:** [1911.02150](https://arxiv.org/abs/1911.02150), v1 submitted 2019-11-06 (PDF header says 6 Nov 2019, document dated Nov 7)
- **Venue:** none (arXiv only; no journal ref)

## The problem at that moment
Training Transformers is parallel over the sequence, but incremental decoding is not. Each step must reload the whole "keys" and "values" tensors from memory, so decoding speed is "limited by the memory bandwidth necessary to reload the large keys and values tensors" (abstract, p. 1), not by arithmetic.

## Mechanism
Plain words: keep `h` separate query heads, but let all heads share **one** key head and **one** value head. The code is "identical to multi-head attention except that we remove the letter h from the einsum equations" for `K`, `V`, `P_k`, `P_v` (p. 5). So K and V shrink by a factor `h`, and each decode step loads `h`-times fewer bytes.

$$Q=\mathrm{einsum}(\text{bnd,hdk}\to\text{bhnk}),\quad K=\mathrm{einsum}(\text{bmd,dk}\to\text{bmk}),\quad V=\mathrm{einsum}(\text{bmd,dv}\to\text{bmv})$$
$$O=\mathrm{softmax}(QK^\top+\text{mask})V\ \ [\text{b,h,n,v}],\quad Y=\mathrm{einsum}(\text{bhnv,hdv}\to\text{bnd})$$

Shapes: `X [b, n, d]`, `P_q [h, d, k]`, `P_k [d, k]` (shared), `P_v [d, v]` (shared), `P_o [h, d, v]` (p. 5). The paper omits the 1/√d_k scale because it can be folded into the projections (p. 2).

## Complexity
Training compute Θ(b n d²), unchanged. Decode memory access per step falls: the ratio of memory access to arithmetic goes from Θ(1/k + 1/(bn)) style terms with an `n/d` term to Θ(1/d + n/(dh) + 1/b), "reduced by a factor of h" for the `n/d` term (pp. 3, 6). KV-cache bytes per token: multi-head `2·L·h·d_k·bytes`; MQA `2·L·d_k·bytes` (÷ h). Example with the paper's baseline (h = 8, d_k = 128, per attention layer, fp16): 4,096 B per token per layer vs 512 B (my arithmetic).

## What it buys / what it costs
- Buys: decoder step time 47 ms -> 3.9 ms on their TPUv2 setup (p. 7); amortised decoder inference 46 -> 3.8 µs per token (Table 2, p. 8); training time unchanged (13.0 vs 13.2 µs).
- Costs: a small quality loss (ln PPL 1.424 -> 1.439, Table 1); one shared K/V head limits per-head specialisation; the paper has to widen the feed-forward layer (4096 -> 5440) to keep parameters equal, which is itself a confound; no study at large scale.

## When I would pick it
Latency- or memory-bound serving at modest quality budget; if the quality drop matters, interpolate with grouped-query attention (GQA, 2023).

## Implementation notes for our PyTorch reproduction
- Baseline: 6 layers, d_model = 1024, d_ff = 4096, h = 8, d_k = d_v = 128, learned positional embeddings, tied embeddings; 211M parameters; 100,000 steps, 128 examples of 256+256 tokens (p. 6).
- MQA model applies to **all** attention layers (encoder self, decoder self, encoder-decoder); d_ff = 5440 to match parameters (p. 7).
- LM baseline: Billion-Word, 6 layers, d_ff 8192, h = 8, 192M params, 136K steps at 64K tokens (p. 7).
- Query projection stays per head; only K/V projections lose the head axis. In PyTorch, expand K/V over the head dimension (`K[:, None]`) rather than copying.
- Hyperparameters such as learning rate and dropout are "to be added before publication" in this version (p. 7), so they cannot be taken from the paper.

## Reported results worth reproducing
WMT14 En-De dev (Table 1, p. 8): multi-head BLEU 26.7, ln PPL 1.424; multi-query 26.5, 1.439; test with beam 4: 28.4 (multi-head) vs 28.5 (multi-query). Reducing heads instead: h = 1 gives ln PPL 1.518, BLEU 25.8. Billion-Word dev PPL 29.9 (multi-head) vs 30.2 (multi-query) (Table 3).

## Connections
- Fixes the memory-bandwidth cost of multi-head KV in the Transformer (2017); the paper also shows MQA composes with local attention.
- Later: GQA interpolates between h KV heads and 1; MLA compresses the KV cache with a latent; PaLM and Falcon-style models adopted MQA.
