# Dynamic NTK / Dynamically Scaled RoPE (a Reddit post, not a paper)

## Citation
emozilla. "Dynamically Scaled RoPE further increases performance of long context LLaMA with zero fine-tuning." r/LocalLLaMA, post id 14mrgpr, URL https://www.reddit.com/r/LocalLLaMA/comments/14mrgpr/dynamically_scaled_rope_further_increases/ (the URL and title come from YaRN's reference list, p. 11). Created 2023-06-30T05:34:06Z (Reddit `created_utc` 1688103246, read from the Arctic Shift archive mirror of Reddit's API object, not from reddit.com; the same caveat as the NTK-aware entry). It sorts after bloc97's 14lz7j5 (2023-06-29T08:21:29Z), and Hugging Face transformers PR #24653, opened 2023-07-04T17:36:12Z, already cites it. Formal write-up: YaRN arXiv:2309.00071, Sec. 3.4 (p. 6).

## The problem at that moment
A fixed scale `s` has two failure modes (YaRN p. 6): quality drops below the trained length L (all positions are already squeezed) and breaks abruptly past L'. NTK-aware scaling needed you to pick a target in advance.

## Mechanism
Plain words: do not fix the scale. At every forward pass, look at the current sequence length and pick the scale from it. Short prompts see the untouched model; longer ones get a smoothly increasing base change, so the model degrades gracefully instead of falling off a cliff.
YaRN Sec. 3.4 (p. 6): `s = max(1, l'/L)`, where l' is the current sequence length and L the pre-trained maximum; combined with NTK-aware base change this is "Dynamic NTK". The Hugging Face PR diff (as opened) computes, for `seq_len > max_position_embeddings`,
$$b' = b\cdot\Big(\tfrac{\alpha\, \ell}{L} - (\alpha-1)\Big)^{\frac{d}{d-2}}$$
with `alpha` = scaling factor, `ell` = current length, `L` = max_position_embeddings, `d` = head dim; and the inverse frequencies are rebuilt from b'. (This is the PR's code; the post's own code was not read.)

## Complexity
No extra attention compute; the cos/sin cache is rebuilt whenever the length crosses a threshold. Decode cache per token unchanged (`2 * H_kv * d_head * bytes`), with one catch: because RoPE of every earlier token changes when `s` changes, a correct implementation must cache K before rotation and re-rotate each step (YaRN p. 6). Caching rotated keys, as normal, makes older keys inconsistent when the scale changes; that is the known mismatch raised in the PR thread (the commenter noting history keys were stored under another base).

## What it buys / what it costs
Buys: works on pre-trained models with zero fine-tuning (YaRN: "works exceptionally well on models pre-trained on L without any finetuning", p. 6); no loss at short lengths; graceful decay past L'.
Costs: positions are inconsistent across steps if rotated keys are cached; extra cost if K is cached un-rotated and rotated each step; no better than fine-tuned methods; behaviour past about 2x extension degrades (YaRN says Dynamic-YaRN gives "more than 2x" without fine-tuning, Fig. 1 caption, p. 2).

## When I would pick it
Inference-time context stretch of an unmodified RoPE model, especially when prompt lengths vary a lot.

## Implementation notes for our PyTorch reproduction
- Make `seq_len` explicit: build the base from the current total length (prompt plus generated), not from the batch's padded length.
- Decide caching policy deliberately: (a) cache pre-rotation keys and re-rotate (exact, slower), or (b) cache rotated keys (fast, slightly inconsistent) and compare both on a perplexity probe.
- Threshold behaviour: below L nothing changes.
- Validate against the Hugging Face `rope_scaling={"type": "dynamic", "factor": s}` path of the same date.

## Reported results worth reproducing
- YaRN App. B.7 (p. 20, Fig. 8): on an un-fine-tuned Llama 2 (4096 trained length) and one long GovReport sample, sliding-window ppl (256 tokens) with plain RoPE blows up past 4096, while Dynamic Scaling prevents the blow-up and Dynamic-YaRN beats Dynamic-PI. Qualitative chart; no table of numbers. The Reddit post's own plot is an image.

## Connections
Combines with NTK-aware scaling (bloc97), later with YaRN to give "Dynamic-YaRN" (p. 6). Adopted by Qwen-7B per YaRN (p. 2) and added to Hugging Face transformers as `rope_scaling` type `dynamic` (PR #24653).
