# PaLM: multi-query attention and RoPE at 540B (added entry)

## Citation
Chowdhery et al. (67 authors). "PaLM: Scaling Language Modeling with Pathways." arXiv:2204.02311, v1 5 Apr 2022 (arXiv API `<published>`; first author Aakanksha Chowdhery). Venue not given on the arXiv record or first page; not recorded. This entry covers only the attention-relevant architecture choices (Section 2, p. 5); MQA itself is Shazeer, arXiv:1911.02150, 6 Nov 2019 (arXiv API; belongs to the earlier era file).

## The problem at that moment
Autoregressive decoding is memory-bandwidth bound: standard multi-head attention has "low efficiency on accelerator hardware during auto-regressive decoding, because the key/value tensors are not shared between examples, and only a single token is decoded at a time" (p. 5). At 540B parameters and 256k-token vocabulary this matters.

## Mechanism
Plain words: PaLM is a decoder-only Transformer with several efficiency choices. For attention: (1) multi-query attention: each timestep is projected to `k` query heads of size `h` but a single key and a single value head, `K, V: [B, 1, T, h]`, `Q: [B, k, T, h]` (p. 5); (2) RoPE rather than absolute or relative embeddings, "since RoPE embeddings have been shown to have better performance on long sequence lengths" (p. 5); (3) parallel layers `y = x + MLP(LN(x)) + Attention(LN(x))` for about 15% faster training, with a small quality loss at 8B and none at 62B (p. 5); (4) shared input-output embeddings, no biases, SwiGLU; attention head size 256 for all sizes (Table 1, p. 6); 2048-token context.

## Complexity
Training attention FLOPs the same as MHA (all `k` query heads attend). Decode KV cache per token per layer `2 * 1 * h * bytes` instead of `2 * k * h * bytes`, a factor `k` smaller. MQA was found "neutral" for quality and training speed (p. 5, citing Shazeer 2019).

## What it buys / what it costs
Buys: significant decoding-time savings at no measured training cost (p. 5); simpler KV sharding.
Costs: MQA's quality loss was later reported by GQA at smaller scale (GQA p. 1: "can lead to quality degradation and training instability"); the PaLM paper does not publish an MHA/MQA ablation in the text I read; sharding a single KV head across tensor-parallel shards replicates it (GQA p. 2).

## When I would pick it
Maximum KV-cache reduction when decode throughput dominates and the model is large enough that the quality loss is small; otherwise GQA.

## Implementation notes for our PyTorch reproduction
- MQA: `W_Q: d -> k*h`, `W_K, W_V: d -> h`; broadcast K, V across query heads.
- RoPE applied to q and k per head (single key head: rotate once).
- Parallel block: compute attention and MLP from the same LayerNorm output and sum with the residual.
- Head size 256 at all scales; context 2048; no biases (p. 5-6).

## Reported results worth reproducing
- PaLM does not report attention-specific numbers here; the parallel-layer ablation (small degradation at 8B, none at 62B) and "neutral" MQA claim are the relevant statements (p. 5).

## Connections
Source of the MQA-at-scale evidence cited by GQA and Llama 2; RoPE adoption alongside GPT-J/GPT-NeoX and LLaMA. GQA (2305.13245) is the compromise between MQA and MHA.
