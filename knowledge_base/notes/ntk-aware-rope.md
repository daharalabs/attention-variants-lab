# NTK-aware scaled RoPE (a Reddit post, not a paper)

## Citation
bloc97. "NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size without any fine-tuning and minimal perplexity degradation." r/LocalLLaMA, post id 14lz7j5, created 2023-06-29T08:21:29Z (Reddit `created_utc` 1688026889, read from an archive mirror of Reddit's API object because reddit.com blocks automated fetches; the text above was read from the same object). URL: https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/. Not peer reviewed. Formal write-up: YaRN, arXiv:2309.00071, Appendix A.2 (pp. 13), cited as "bloc97, 2023a". Cross-checks: the post itself cites PI (arXiv 2023-06-27), and Hugging Face transformers PR #24653 (opened 2023-07-04) links the thread as item 2 in its list of RoPE-scaling developments.

## The problem at that moment
LLaMA-1 was limited to 2048 tokens. Position Interpolation (27 Jun 2023) and kaiokendev's SuperHOT needed fine-tuning, and squeezing all positions linearly makes close-by tokens hard to tell apart. The post argues from Neural Tangent Kernel theory that "simply interpolating the RoPE's fourier space linearly is very sub-optimal" (post body).

## Mechanism
Plain words: instead of dividing every position by s (PI), change the RoPE base. A larger base makes every frequency slower, but the lowest-frequency pairs are slowed by the full factor while the highest-frequency pairs barely change, so high-frequency detail (nearby order) is kept and the low-frequency (long-range) pairs are stretched to cover the new length. All positions stay distinguishable.
YaRN's derivation (App. A.2, Eqs. 17-22, p. 13), `|D|` = head dimension, `b = 10000`: require the last (lowest-frequency) dimension to match linear interpolation by `s` and the first to stay constant:
$$b' = b\cdot s^{\frac{|D|}{|D|-2}},\qquad \theta'_d = b'^{-2d/|D|},\qquad g(m)=m$$
No fine-tuning needed in the post's tests; frequencies are computed once.

## Complexity
Zero extra compute; only the `inv_freq` table changes. Decode KV cache per token unchanged: `2 * H_kv * d_head * bytes` per layer.

## What it buys / what it costs
Buys: 4096 tokens on LLaMA-7B "without fine-tuning" and "minimal" perplexity loss (post); 8k+ context claimed; three lines of code.
Costs: some dimensions are slightly extrapolated, so fine-tuning with it gives worse results than PI (YaRN p. 13); the theoretical `s` does not match the real extension and `s` has to be set higher than the target ratio in practice (p. 13); finding the best base empirically is costly (p. 4); evidence in the post is from one 7B model on a gov_report subset (post).

## When I would pick it
When you cannot fine-tune and need 2-4x context quickly; otherwise YaRN.

## Implementation notes for our PyTorch reproduction
- The post's knob is `alpha`; with `base' = base * alpha^(d/(d-2))`. In the post alpha=8 is paired with SuperHOT's scale 4 for a comparable context increase, matching YaRN's note that `s` must exceed the nominal ratio.
- Head dim 128 gives exponent `128/126`; recompute `inv_freq = 1 / base'^(arange(0, d, 2)/d)` and nothing else.
- Because the base is modified globally, recompute cos/sin tables after changing it; do not combine with PI division of positions.
- Evaluate with the post's setup for comparison: LLaMA-7B, tau/scrolls gov_report subset, 40 prompts of 12k+ tokens.

## Reported results worth reproducing
- The post shows (as images, not reproduced here) average perplexity curves on 40 prompts of 12k+ tokens: linear scale 4 degrades, alpha=8 degrades far less, with no fine-tuning. No numeric table in the text I could read.

## Connections
Code Llama's "adjusted base frequency" (b = 1,000,000) is the same idea at fine-tuning time (YaRN p. 4 footnote). Dynamic NTK (emozilla) applies it per sequence length; NTK-by-parts (bloc97, jquesnelle/scaled-rope PR #1, opened 2023-07-07, merged 2023-07-09) and then YaRN refine it.
