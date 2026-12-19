# YaRN: Yet another RoPE extensioN

## Citation
Peng, Quesnelle, Fan, Shippole. "YaRN: Efficient Context Window Extension of Large Language Models." arXiv:2309.00071, v1 31 Aug 2023 (arXiv API `<published>`; the author field is "Bowen Peng" = bloc97). The PDF read is v3 (6 Feb 2026). The code repo jquesnelle/scaled-rope has a commit "publish YaRN" on 2023-08-31 (GitHub API), the same day as arXiv v1. The paper formalises earlier unpublished work: NTK-aware (Reddit, 2023-06-29), Dynamic NTK (Reddit, 2023-06-30), NTK-by-parts (GitHub PR, 2023-07-07). No venue on the arXiv record or PDF.

## The problem at that moment
PI worked but needed fine-tuning and stalled around scale s of about 8 because stretching all dimensions equally "removes the high frequency components" (p. 4). NTK-aware scaling worked without fine-tuning but extrapolates some dimensions and has no principled choice of base (p. 4). Compute for long context was heavy (Table 4, p. 9).

## Mechanism
Plain words: treat each RoPE dimension according to its wavelength. High-frequency dimensions (many rotations inside the training window) carry relative order; leave them alone. Low-frequency dimensions (less than one rotation inside the window) carry absolute position; interpolate them by the full scale. In between, blend. Then, because longer context flattens attention, multiply the logits by a temperature-like factor.
Setup (p. 3-4): `L` = trained length, `L'` target, `s = L'/L`, wavelength `lambda_d = 2*pi*b^(2d/|D|)`, rotations inside the window `r(d) = L/lambda_d`.
NTK-by-parts (Eqs. 10-13, p. 5): ramp `gamma(r) = 0 if r < alpha; 1 if r > beta; (r-alpha)/(beta-alpha) otherwise`, and
$$h(\theta_d) = \big(1-\gamma(r(d))\big)\tfrac{\theta_d}{s} + \gamma(r(d))\,\theta_d,\qquad g(m)=m$$
Attention temperature (Eqs. 14-15, p. 6): `softmax(q^T k / (t * sqrt(|D|)))` with
$$\sqrt{1/t} = 0.1\ln(s)+1$$
implemented by scaling both q and k (cos and sin) by `sqrt(1/t)`, zero extra cost. YaRN = NTK-by-parts + this factor. Dynamic-YaRN adds `s = max(1, l'/L)` at inference (Sec. 3.4).

## Complexity
Training and inference compute identical to PI (cos/sin tables are precomputed, p. 9). Decode KV cache per token unchanged: `2 * H_kv * d_head * bytes` per layer. For Dynamic scaling, cache keys before rotation, since every token's RoPE changes when s changes (p. 6).

## What it buys / what it costs
Buys: state of the art among the compared extension methods after fine-tuning on under 0.1% of pre-training data (Fig. 1 caption, p. 2); 400 steps for s=16 (64k from Llama 2's 4k window), then a further 200 steps from that checkpoint for s=32, which reaches 128k (Sec. 4.1, Tables 1 and 4); fast convergence (Fig. 2); works with FlashAttention 2 unlike ReRoPE and LM-Infinite (p. 3); small short-context loss (Table 3, p. 9).
Costs: extra hyperparameters (alpha, beta, temperature) tuned on LLaMA; the `0.1 ln(s) + 1` fit comes from LLaMA 7B-65B and "applies fairly well" to Llama 2, not a law (p. 6); MMLU drops with large s (Llama 2 13B: 55.8 to 52.8 at s=16, 51.9 at s=32, Table 3, p. 9).

## When I would pick it
Default recipe for extending a RoPE model with a short fine-tune; Dynamic-YaRN when you cannot fine-tune and need roughly 2x.

## Implementation notes for our PyTorch reproduction
- Llama family: `alpha = 1`, `beta = 32` (p. 5). `r(d)` below alpha means interpolate fully (divide theta by s); above beta means leave unchanged.
- `sqrt(1/t) = 0.1 * ln(s) + 1`; for s=8 it is about 1.208 (App. A.3, p. 14). Multiply cos and sin tables by it (so q.k picks up its square, i.e. `1/t`).
- Fine-tune recipe (p. 7): lr 2e-5, no weight decay, 20 warm-up steps, AdamW (0.9, 0.95); Llama 2 7B/13B, s=16 for 400 steps, global batch 64, PG19 chunked in 64k with BOS/EOS; s=32 continues from s=16 for 200 steps; FSDP + FlashAttention 2.
- Do not confuse: main-text Eq. 9 writes PI as `g(m) = s*m` but App. A.1 Eq. 16 (p. 13) and the definition `s = L'/L` imply `m/s`; use `m/s`.

## Reported results worth reproducing
- Table 1 (p. 8), Proof-pile, 10 docs of 128k tokens, Llama 2 7B s=16: ppl 3.51/2.99/2.65/2.42 at 8k/16k/32k/64k and >10 at 128k; s=32 (400+200 steps): 3.56/3.04/2.70/2.45/2.37 at 8k...128k. 13B s=32: 3.29/2.83/2.53/2.31/2.24.
- Table 4 (p. 9): YaRN 7B 128 GPU-hours (LLaMA 32k, s=16), 256 (Llama 2 64k), 256+128 (128k) vs PI 640 GPU-hours for 16k; NTK-aware 64,000 (about 50k) and 6,400 (about 100k, Code Llama).
- Table 2 (p. 9), LLaMA 7B s=16, 400 steps: ARC-c/HellaSwag/MMLU/TruthfulQA: PI 44.8/70.2/25.9/34.1; NTK-aware 47.4/73.9/27.7/32.6; NTK-by-parts 48.5/76.6/32.7/33.4; YaRN 48.1/77.2/30.0/35.1; base 51.0/77.8/35.7/34.3.

## Connections
Builds on PI and the NTK posts; its precursors are the NTK posts (Reddit, 2023-06-29 and 2023-06-30). Alternative philosophy: ALiBi-style train-short-test-long.
