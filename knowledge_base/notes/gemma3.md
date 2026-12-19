# Gemma 3: 5 local : 1 global attention with a 1024-token window

Added by the KB. Page numbers are PDF pages of arXiv v1 (2503.19786).

## Citation
Gemma Team (Google DeepMind; 216 authors in the arXiv API). "Gemma 3 Technical Report." arXiv:2503.19786, v1 2025-03-25. Launch: Google blog post "Introducing Gemma 3" dated Mar 12, 2025 (the page contains 2025-03-12 and Mar 12, 2025); the HF `google/gemma-3-27b-it` repo was created 2025-03-01 (visibility then not shown), so the launch date uses the blog. Venue: none.

## The problem at that moment
Long-context serving: "the memory explosion of the KV cache". Gemma 2 alternated local and global layers 1:1 with a 4096 window; Gemma 3 wants 128K context at much lower cache cost (p. 1-2).

## Mechanism
Plain words: interleave sliding-window ("local") self-attention layers with full ("global") layers at 5 local per 1 global, starting with a local layer, and shrink the local span to 1024 tokens, so only 1 in 6 layers attends to the whole context (p. 1-2).

- Pattern: 5 local : 1 global, local window 1024 tokens, first layer local (p. 2).
- Positions: RoPE base frequency raised from 10k to 1M on global layers, kept at 10k on local layers; global layers are then extended further with positional interpolation (rescaling RoPE) for 128K (p. 2, 7).
- Stabilisation: QK-norm replaces Gemma 2's attention soft-capping (p. 2).

## Complexity
- Local layers: `O(T w)` compute, KV cache capped at `w = 1024` tokens per layer.
- Global layers (1 in 6): `O(T^2)` compute, full cache. Cache per token at long context is roughly one sixth of an all-global model, plus a constant `5/6 x 1024` tokens per sequence (my arithmetic).
- Paper: an all-global cache has 60% memory overhead in the 32K setting versus under 15% with sliding windows of 1024 and the 5:1-style interleave (p. 7, Figs. 5-6; the sentence in the text says "1:3 and sliding windows of 1024").

## What it buys / what it costs
Buys: large cache savings with little perplexity cost; the ablations show perplexity is "minimal, even with 7-to-1 local to global" (p. 6). Costs: global layers still scale quadratically; models "generalize to 128K, but rapidly degrade as we continue to scale" beyond (p. 7); the window is short so local layers cannot retrieve far tokens on their own.

## When I would pick it
As the simple, kernel-friendly default hybrid: no recurrent state, no learned selector.

## Implementation notes for our PyTorch reproduction
Alternate attention masks: sliding-window causal mask with width 1024 for local layers, full causal for global; separate RoPE bases per layer type; QK-norm on queries and keys.

## Reported results worth reproducing
Ablations on local:global ratio and window size (p. 6-7); KV cache vs context (Fig. 6, p. 7); perplexity vs context length (Fig. 7, p. 7).

## Connections
Extends Gemma 2 (local/global 1:1) and GPT-3 style banded patterns (`gpt-oss`). `mimo-v2-flash` pushes the same idea to a 128-token window at 5:1 and shows a learned sink is needed. Related: Longformer, sliding-window attention (2021-2023 notes).
