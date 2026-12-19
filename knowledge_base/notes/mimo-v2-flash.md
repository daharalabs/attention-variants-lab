# MiMo-V2-Flash: 128-token sliding window, 5:1 hybrid, learnable sink bias

Page numbers are PDF pages of arXiv v2 (2601.02780).

## Citation
Xiaomi LLM-Core Team (127 authors in the arXiv API). "MiMo-V2-Flash Technical Report." arXiv:2601.02780, v1 2026-01-06. The public GitHub repo `XiaomiMiMo/MiMo-V2-Flash` was created 2025-12-15T16:28Z and its commit "Release MiMo-V2-Flash" (2025-12-16T16:07Z) added `paper.pdf`; the HF repo `XiaomiMiMo/MiMo-V2-Flash` was created 2025-12-16T08:47Z. So the public release (weights and report PDF) predates the arXiv posting by three weeks; launch_date uses 2025-12-16. Venue: none (technical report, 31 pages).

## The problem at that moment
Full attention at 256K context is memory-bound at decode. Small windows and high local:global ratios had been reported to hurt quality (Gemma 3 report, cited on p. 6), so the question was how aggressive the window can be.

## Mechanism
Plain words: 5 sliding-window-attention (SWA) layers for every global-attention (GA) layer, with a very short window of 128 tokens, and a learnable per-head "sink bias" added to the softmax denominator so a head can attend to nothing (p. 6-7).

- Stack (Fig. 2, p. 5): `M = 8` hybrid blocks, each `N = 5` SWA blocks then 1 GA block; the first transformer block is GA with a dense FFN; so 48 layers = 39 SWA + 9 GA. MoE with 256 experts, 8 active per token, no shared expert; MTP blocks use SWA and a dense FFN, 0.33B parameters each.
- Heads (Table 1, p. 6): SWA 64 query / 8 KV heads; GA 64 query / 4 KV heads; head dims 192 (QK) / 128 (V); RoPE on the first 64 dimensions.
- Sink bias (eq. 3, p. 7): `s_ij = exp(z_ij - m_i) / ( exp(sink - m_i) + sum_{j'} exp(z_ij' - m_i) )`, with `m_i = max( max_j z_ij, sink )` for numerical stability.

## Complexity
- SWA layers: `O(T w)` compute, KV cache bounded by `w = 128` tokens per layer.
- GA layers: `O(T^2)`, cache grows. Per token the growing cache is, with K 192 wide and V 128 wide, `9 layers x 4 KV heads x (192 + 128) = 11,520` elements (my arithmetic).
- The paper claims "nearly a 6x reduction in KV-cache storage and attention computation for long contexts" (p. 4).

## What it buys / what it costs
Buys (32B dense ablation, pretrain 250B tokens at 8K, extension to 32K over 40B, then SFT; Tables 2-4, p. 7): hybrid SWA (W = 128, with sink) beats All-GA on MMLU 58.3 vs 57.3, BBH 56.1 vs 54.7, GSM-Infinite 17.3 vs 12.3, NoLiMa 51.2 vs 49.7, MRCR 34.4 vs 32.5, ties RULER-32k at 89.4, and reaches an average of 46.3 vs 42.4 on AIME/LiveCodeBench/GPQA.
Costs: SWA without sink loses 2-3 points on general benchmarks (MMLU 54.9, BBH 52.4); a window of 512 collapses after long-context extension (NoLiMa 38.5, RULER-32k 84.7, MRCR 19.6), so the result is delicate; the 5:1 ratio is not ablated on its own.

## When I would pick it
When serving cost and cache size dominate, and you can verify long-context retrieval after extension; a simpler alternative to compression or sparse-selection mechanisms.

## Implementation notes for our PyTorch reproduction
- Layer schedule SWA x5 : GA x1, first layer GA + dense FFN.
- Sink bias parameter per head, added to the denominator only; it carries no value vector.
- Pretraining: 27T tokens with MTP, native 32K context extended to 256K (p. 1, 4); the ablation used 250B tokens at 8K then 32K.
- FP8 mixed precision; BF16 for attention output projections, embeddings, head; FP32 for router (p. 6).
- Speculative decoding with 3 MTP layers: up to 3.6 acceptance length and 2.6x decode speedup (p. 1).

## Reported results worth reproducing
- Tables 2-4 (p. 7): All-GA vs hybrid SWA (W = 128 no sink, 128 with sink, 512 with sink).
- Near-100% retrieval from 32K to 256K (p. 4); GSM-Infinite 16K-128K.
- 73.4% on SWE-Bench (p. 4).

## Connections
Combines sliding window (`gpt-oss`, `gemma3`) with learnable sinks (`gpt-oss`, `deepseek-v4-csa`); the window-versus-sink result mirrors `gated-attention`'s sink analysis. MTP follows `qwen3-next`.
