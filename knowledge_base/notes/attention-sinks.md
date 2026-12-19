# Attention sinks / StreamingLLM

## Citation
Xiao, Tian, Chen, Han, Lewis. "Efficient Streaming Language Models with Attention Sinks." arXiv:2309.17453, v1 29 Sep 2023 (arXiv API `<published>`). ICLR 2024 (arXiv comment and PDF header "Published as a conference paper at ICLR 2024"). Code: mit-han-lab/streaming-llm, repo created 2023-09-29 (GitHub API), same day as arXiv.

## The problem at that moment
Deployed chat models must run indefinitely, but dense attention caches every KV pair (memory and latency grow) and models break past their training length (p. 1). The obvious fix, window attention (cache only the most recent L tokens), collapses once the first tokens are evicted: perplexity 5158 vs 5.40 with sinks (Llama-2-13B, first PG-19 book, 65K tokens, Fig. 1, p. 2).

## Mechanism
Plain words: autoregressive LLMs dump surplus attention onto the first few tokens, whatever they are, because softmax must sum to one and early tokens are visible to every later token. Evict them and the softmax denominator changes, wrecking every head. So keep the KV of the first 4 tokens ("attention sinks") forever, plus a rolling window of the most recent tokens, and give positions by slot within the cache.
Cache layout (Fig. 4, p. 5): `[sink tokens (4)] + [recent L-4 tokens]`, `K, V: [B, H_kv, 4 + W, d]`. Positions are assigned inside the cache, not from the original text: cache tokens [0,1,2,3,6,7,8] decoding token 9 get positions [0..7] (p. 5). For RoPE, cache keys before rotation and rotate at every step; for ALiBi use a contiguous bias, not a jumping one (p. 5).
Optional pre-training change (Sec. 3.3, p. 6): prepend one learnable "sink token" to every training sample; or replace softmax by SoftMax-off-by-one (Miller 2023):
$$\mathrm{SoftMax}_1(x)_i = \frac{e^{x_i}}{1+\sum_j e^{x_j}}$$
which equals prepending a token with zero key and value ("Zero Sink").

## Complexity
Per new token O(L) compute with a fixed L = 4 + window; total O(T L), against O(T L^2) for sliding window with recomputation (Fig. 1, p. 2). Decode KV cache is constant: `(4 + W) * 2 * H_kv * d_head * bytes` per layer, independent of T.

## What it buys / what it costs
Buys: stable perplexity on texts of 4 million tokens and more for Llama-2-[7,13,70]B, MPT, Falcon, Pythia, without fine-tuning (p. 2, Fig. 5); up to 22.2x speedup over sliding window with recomputation (abstract); a single sink token during pre-training lets the cache hold 1 initial token instead of 4 (Table 3, p. 6), with no quality cost (Table 4, p. 7).
Costs: it does not extend the context window or improve long-range memory; only tokens in the cache are visible, so facts outside the window are forgotten (p. 3, "we do not expand the attention window size"); needs 4 sinks for models not trained with a sink token (1 or 2 do not fully recover, p. 5); cached-key re-rotation adds a little per-step work; ALiBi/RoPE models only (relative positions).

## When I would pick it
Open-ended streaming chat with a memory budget where only recent context matters. Not for long-document QA.

## Implementation notes for our PyTorch reproduction
- Default: 4 sink tokens plus rolling window; cache size 2048 for Llama-2, 1024 for Falcon/Pythia/MPT in the language-model evals (p. 6).
- Re-index positions at each step: sinks 0..3, window 4..4+W-1. With RoPE, store un-rotated K.
- The ablation (cache `x+y` with x initial tokens): Llama-2-7B 4096-window `0+4096` ppl 3359.95; `1+4095` 11.88; `2+4094` 10.51; `4+4092` 9.59; `8+4088` 9.54 (Table 2, p. 5).
- Pre-training check: Pythia-160M recipe, deduplicated Pile, batch 256, 143,000 steps, on 8xA6000 (p. 7).

## Reported results worth reproducing
- Table 3 (p. 6), 160M models, ppl on PG19 sample: Vanilla 0+1024: 27.87 and 4+1020: 18.05; Zero Sink 0+1024: 29214; Learnable Sink 0+1024: 1235 but 1+1023: 18.01.
- Figure 1 (p. 2): window attention ppl 5158; sliding window recompute 5.43; StreamingLLM 5.40 (Llama-2-13B, 65K tokens).

## Connections
Relates to sliding-window attention (Mistral), to Longformer-style global tokens, to RoPE re-rotation of cached keys (as in Dynamic NTK), and to the softmax-off-by-one proposal (Miller 2023, cited at p. 6). Evidence here is for language models only.
