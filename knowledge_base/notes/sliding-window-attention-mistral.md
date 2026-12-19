# Sliding window attention in Mistral 7B (with GQA and a rolling buffer cache)

## Citation
Jiang, Sablayrolles, Mensch, Bamford, Chaplot, de las Casas, Bressand, Lengyel, Lample, Saulnier, Lavaud, Lachaux, Stock, Le Scao, Lavril, Wang, Lacroix, El Sayed. "Mistral 7B." arXiv:2310.06825, v1 10 Oct 2023 (arXiv API `<published>`). The model and announcement came earlier: mistral.ai/news/announcing-mistral-7b is dated September 27, 2023, and the mistralai/mistral-src repo was created 2023-09-27 (GitHub API). No venue. SWA itself is older: the paper cites Longformer and Sparse Transformers for it ([6, 3] in its reference list); Mistral is the large-LLM adoption.

## The problem at that moment
Vanilla attention costs O(T^2) and its KV cache grows with T, which hurts latency and batch size at inference (Fig. 1 caption, p. 2). Open 7B-13B models needed to serve long inputs cheaply.

## Mechanism
Plain words: each token attends to at most W tokens at every layer: itself and the W-1 before it, matching the mask below (the paper says "at most W tokens", Fig. 1 caption, p. 2). Because layers stack, information still travels about W tokens per layer, so after k layers a token can be influenced by input at distance up to roughly k * W (the paper states W x k, p. 2). With W = 4096 and 32 layers the theoretical span is about 131K tokens (p. 2). The cache is a ring buffer of size W: keys/values for position i go to slot `i mod W`.
Mask for query i, key j: allowed iff `i - W < j <= i` (causal and within window). Shapes: `Q: [B, H=32, T, 128]`, `K, V: [B, H_kv=8, T, 128]` (GQA with 4 query heads per KV head, Table 1, p. 2).
Pre-fill chunking (Fig. 3, p. 3): process the prompt in chunks of size W; each chunk attends to itself causally and to the cache with the window mask.

## Complexity
Training/prefill compute: O(T * W * d) per head instead of O(T^2 d). Decode: the cache stops growing at W entries; per token per layer `2 * H_kv * d_head * bytes` = 2*8*128*2 B = 4096 B in fp16 (my arithmetic from Table 1), so a full window costs `W * 4096 * 32 layers` = 512 MiB per sequence for W = 4096. The paper reports an 8x reduction of cache memory on a 32k sequence with no loss of quality (p. 2) which is the ratio T/W = 32768/4096.

## What it buys / what it costs
Buys: bounded decode memory; 2x speed at a 16k sequence with W = 4k thanks to FlashAttention/xFormers changes (p. 2); long inputs in a model with 8192 context_len; combined with GQA for higher batch sizes (p. 1).
Costs: a token cannot directly read anything beyond W; long-range retrieval must route through layers and degrades with distance (the paper reports no retrieval test, so the depth-limited reach is theoretical, "approximately 131K"); the paper gives no ablation of SWA versus full attention; the sliding mask needs kernel support.

## When I would pick it
When decode memory or throughput is the constraint and tasks are mostly local. Pair with GQA; for needle-in-haystack tasks keep some global or full-attention layers (not studied in this paper).

## Implementation notes for our PyTorch reproduction
- Architecture (Table 1, p. 2): dim 4096, 32 layers, head_dim 128, hidden_dim 14336, 32 heads, 8 KV heads, window_size 4096, context_len 8192, vocab 32000.
- RoPE with absolute positions; the ring buffer stores K already rotated by its absolute position, so slot order is not position order: mask by stored positions, not by slot index.
- Cache write index `i mod W`; chunked prefill with chunk = W.

## Reported results worth reproducing
- Cache saving 8x at 32k tokens with W = 4096 (p. 2).
- Theoretical attention span 131K at the last layer (p. 2).
- Benchmarks outperform Llama 2 13B across all evaluated tasks and Llama 1 34B on reasoning/math/code (p. 1); see the paper's Table 2 for numbers (not reproduced here).

## Connections
Predecessors: Longformer (2020), Sparse Transformer (2019). Used with GQA (2305.13245). StreamingLLM (attention sinks) addresses what happens when a window cache evicts the first tokens: a pure rolling window like this one has no sinks, though Mistral's information propagation via layers differs from window attention applied to a model not trained with it.
