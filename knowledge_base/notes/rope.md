# RoPE: Rotary Position Embedding (RoFormer)

## Citation
Su, Lu, Pan, Murtadha, Wen, Liu. "RoFormer: Enhanced Transformer with Rotary Position Embedding." arXiv:2104.09864, v1 20 Apr 2021 (arXiv API `<published>`). Venue not stated on the arXiv record or PDF first page; not recorded here. Earlier public traces: the ZhuiyiTechnology/roformer repo was created 2021-03-22; its README first describes RoPE and links the original Chinese blog post kexue.fm/archives/8265 in the commit of 2021-03-23T13:27:58Z (GitHub API). The blog post itself is dated 2021-03-23: the Wayback Machine snapshot of 2021-04-17T23:37:03Z (kexue.fm returns 403 to automated clients, so the live page cannot be fetched) shows the byline 2021-03-23, the citation line "Mar. 23, 2021" and reader comments dated March 23rd, 2021. That is the same day as the README commit, so 2021-03-23 is the verified date of the first public RoPE write-up. The ALiBi paper also notes RoPE was popularised by GPT-J (p. 4).

## The problem at that moment
Transformers injected position by adding an absolute vector (learned or sinusoidal) to the input, or by adding relative-position terms into the logits (Shaw 2018, Transformer-XL, T5 bias). The additive forms were awkward with linear attention and gave no clean relative-distance structure in the dot product (pp. 3-4).

## Mechanism
Plain words: instead of adding a position vector, rotate the query and key. Cut the head dimension into d/2 two-dimensional pairs; rotate pair i by angle `m * theta_i`, where m is the token position. When q at position m meets k at position n, the dot product depends only on the rotation by (n - m), so relative position appears for free and the vector norm never changes.
Condition (Eq. 11, p. 4): `<f_q(x_m, m), f_k(x_n, n)> = g(x_m, x_n, m - n)`.
Solution (Eq. 14-16, pp. 4-5), with `q, k: [B, H, T, d]`:
$$f_{\{q,k\}}(x_m,m)=R^d_{\Theta,m}W_{\{q,k\}}x_m,\qquad q_m^\top k_n=x_m^\top W_q^\top R^d_{\Theta,n-m}W_k x_n$$
$$\theta_i = 10000^{-2(i-1)/d},\ i\in[1,\dots,d/2]$$
`R` is block-diagonal with 2x2 rotation blocks. It is orthogonal, so it is applied elementwise rather than as a matrix (Eq. 34, p. 7). It is applied to q and k only, never to v.

## Complexity
No parameters and no change to the O(T^2 d) training compute (a few elementwise ops). Decode cache: keys stored already rotated, so per token per layer `2 * H_kv * d_head * bytes` (same as no position encoding). Works with linear attention by rotating phi(q), phi(k) (Eq. 19, p. 6).

## What it buys / what it costs
Buys: relative-position behaviour inside a plain dot product, no length-limited table, a long-term decay of attention with distance (Section 3.4.3, p. 8, with theta_i = 10000^(-2i/d)), clean compatibility with KV caching and linear attention.
Costs: the paper claims better length generalisation but does not test extrapolation beyond training length; RoPE models in practice fail past the trained window (the motivation for PI, NTK, YaRN). Low-frequency pairs rotate barely at all inside the training window, which is exactly what breaks later. The paper's GLUE table is mixed (Table 2, p. 10).

## When I would pick it
Default position scheme for a decoder LLM today; pair it with a context-extension recipe if inference length exceeds training length.

## Implementation notes for our PyTorch reproduction
- base = 10000, `theta_i = base^(-2i/d)` (p. 5). Later work changes base (Code Llama 1e6, NTK, YaRN).
- Rotate consecutive pairs (2i, 2i+1) as in Eq. 34 of the paper; many libraries use a "rotate-half" layout (first half paired with second half). Both are valid but weights are not interchangeable; permute q/k projection rows when loading checkpoints.
- Compute cos/sin in float32 even if activations are bf16; positions must be the absolute positions in the cache during decoding.
- Apply to q and k after projection and after any per-head norm decision; not to v.
- Paper settings (p. 9): BERT-base replacement, batch 64, length 512, 100k steps, AdamW lr 1e-5; WMT14 Adam peak lr 5e-4.

## Reported results worth reproducing
- WMT14 En-De BLEU: Transformer-base 27.3 vs RoFormer 27.5 (Table 1, p. 9).
- GLUE (BERT vs RoFormer): MRPC 88.9/89.5, STS-B 85.8/87.0, QQP 71.2/86.4, SST-2 93.5/90.7, QNLI 90.5/88.0, MNLI 84.6/83.4 vs 80.2/79.8 (Table 2, p. 10).
- Performer + RoPE converges faster on Enwik8 (Fig. 3, p. 10).

## Connections
Used by GPT-NeoX, LLaMA, Mistral and nearly every open LLM after 2022. Extended by Position Interpolation, NTK-aware scaling, YaRN; contrasted with ALiBi (bias, not rotation) and xPos (adds a decay to the rotation). Lecture note: RoPE is 2021, not a 2023 invention.
