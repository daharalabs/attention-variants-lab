# Position Interpolation (PI)

## Citation
Chen, Wong, Chen, Tian. "Extending Context Window of Large Language Models via Positional Interpolation." arXiv:2306.15595, v1 27 Jun 2023 (arXiv API `<published>`); the PDF is v2, 28 Jun 2023. No venue on the arXiv record or PDF first page. Earlier public precursor: kaiokendev's "SuperHOT" blog entry "Extending Context to 8K" (kaiokendev.github.io/til), which scales RoPE positions by 1/4 (`t *= 1/4`) and fine-tunes briefly, i.e. linear position interpolation. It was shared on r/LocalLLaMA (post 14fgjqj, created 2023-06-21T19:14:58Z per the Arctic Shift archive mirror) and the Wayback Machine already holds the entry in a snapshot of 2023-06-21T07:12:10Z; the blog's own changelog says 6/20/23, which no capture confirms. The registry therefore dates the mechanism 2023-06-21 and credits kaiokendev; this paper (2023-06-27) is the first theory and systematic evaluation. PI itself says it learned of the blog "right before our release" and calls it concurrent work (p. 3). Hugging Face transformers PR #24653 also credits linear scaling to kaiokendev.

## The problem at that moment
LLaMA-class models were stuck at 2048 tokens. Fine-tuning at longer lengths adapted very slowly (effective window 2048 to 2560 after 10,000 batches, Table 4, p. 1). Run directly past the trained length, RoPE models give perplexity above 10^3 (p. 3).

## Mechanism
Plain words: do not ask the model to handle positions it never saw. Shrink the position indices so the new, longer window fits inside the old range, then fine-tune briefly. RoPE can be evaluated at fractional positions, so position 4096 simply becomes 2048 when the window is doubled.
With the trained length L and the new length L', the scale is `s = L'/L` and (p. 2, Fig. 1)
$$f'(x,m)=f\!\left(x,\ \tfrac{mL}{L'}\right),\qquad \theta_j = 10000^{-2j/d}\ \text{unchanged}$$
Why it is stable (Theorem 2.1, p. 5): the attention score `a(s) = Re sum_j h_j e^{i s theta_j}` is well behaved on the integer grid; between two grid points the interpolation error is bounded by `(s-s1)(s2-s)/(8 ln c) * d * max|h_j|` (c = 10000), about 600x smaller than the extrapolation bound (pp. 5, 1). Extrapolation can push fitted score curves above 8000 outside [0, L] (Fig. 2, p. 4).

## Complexity
No change to attention compute or architecture. Training cost is the fine-tune only (1000 steps). Decode KV cache per token unchanged: `2 * H_kv * d_head * bytes` per layer, but it grows linearly with the (now longer) usable T.

## What it buys / what it costs
Buys: 2048 to 32768 context on LLaMA 7B-65B with about 1000 steps on the Pile (p. 2); perplexity improves with longer windows (7B PG19: 7.20 at 2048 for the base, 6.77 at 32768 with PI-32768, Table 1, p. 7); works with full-parameter fine-tuning, no architecture change.
Costs: needs fine-tuning (zero-shot at 8k it is under 20 ppl but degraded, Table 3, p. 8); crowds all tokens into a narrower angle range, so short-context quality drops slightly (0.01-0.05 ppl on Proof-pile, p. 6) and nearby tokens become harder to tell apart (the argument bloc97 used for NTK-aware scaling); every frequency is squeezed by the same factor, including high frequencies that did not need it.

## When I would pick it
When you can afford a short fine-tune and want the simplest extension recipe. For no-fine-tune use, NTK-aware or Dynamic NTK; for best quality per token, YaRN.

## Implementation notes for our PyTorch reproduction
- Divide position ids by `s = L'/L` before computing `cos(m theta_j), sin(m theta_j)`; keep theta unchanged. Position `m` becomes a float.
- Fine-tuning recipe (p. 6): AdamW beta1 0.9, beta2 0.95, weight decay 0; linear warm-up 20 steps from 10% of peak; peak LR 2e-5 for 7B/13B and 1e-5 for 33B/65B; global batch 64 for 8192 on 7B-33B, 128 otherwise; 1000 steps for PI, 10,000 for direct fine-tuning; data: the Pile; FSDP plus FlashAttention.
- Perplexity eval: sliding window, stride 256 (p. 6); PG19 test (100 docs), Proof-pile 128 docs truncated to 32768 tokens.
- Use the same scaled positions at train and inference.

## Reported results worth reproducing
- PG19, LLaMA 7B: base 2048 window gives >10^3 at 4096+; PI-8192 gives 7.13/6.96/6.95 at 2048/4096/8192; PI-32768 6.77 at 32768 (Table 1, p. 7). Direct fine-tuning to 8192: 7.21/7.34/7.69.
- 7B at 8192 with PI, perplexity vs steps: below 20 at step 0, past the original model by 200 steps (Table 3, p. 8).
- Theoretical bound about 600x tighter than extrapolation (p. 5).

## Connections
Linear scaling is called "linear" or "PI" in HF `rope_scaling`. Superseded without fine-tuning by NTK-aware and Dynamic NTK scaling and with fine-tuning by YaRN. Used by LongChat and many LLaMA-2 long variants. Sits beside ALiBi (train-short test-long) as an alternative philosophy.
