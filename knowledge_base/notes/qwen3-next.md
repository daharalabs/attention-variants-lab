# Qwen3-Next: Gated DeltaNet + gated attention hybrid

No arXiv paper. Sources: Qwen blog "Qwen3-Next: Towards Ultimate Training & Inference Efficiency" (https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd, page date shown: 2025/09/11, QwenTeam) and the Hugging Face model card and `config.json` of `Qwen/Qwen3-Next-80B-A3B-Instruct`. The blog is the only architecture write-up; the details below are what it and the model card state, nothing more.

## Citation
Qwen Team. "Qwen3-Next: Towards Ultimate Training & Inference Efficiency." Qwen blog, 2025-09-11. Model repos `Qwen/Qwen3-Next-80B-A3B-Instruct` and `-Thinking` were created on HF on 2025-09-09 (initial commit; whether they were public that day is not shown, so the launch date uses the dated blog page). Venue: none.

## The problem at that moment
Qwen wanted lower training and inference cost for large-parameter, long-context models. The blog says linear attention is fast but weak at recall, standard attention is expensive, and "using only linear attention or only standard attention has limitations".

## Mechanism
Plain words: build every block as "token mixer then MoE". Three of every four token mixers are Gated DeltaNet (a linear-state layer), the fourth is ordinary softmax attention with an output gate.

- Layout (HF model card): 48 layers = `12 x ( 3 x (Gated DeltaNet -> MoE) -> 1 x (Gated Attention -> MoE) )`; `full_attention_interval = 4` in `config.json`.
- Gated DeltaNet layers: 32 linear-attention heads for V and 16 for QK, head dim 128 (model card), `linear_conv_kernel_dim = 4` (config). The recurrence is the gated delta rule of `gated-deltanet`.
- Gated Attention layers: 16 query heads, 2 KV heads (GQA), head dim 256 (up from 128), rotary applied to only the first 25% of dimensions (`partial_rotary_factor = 0.25`, RoPE dim 64), output gating from `gated-attention` "to reduce low-rank issues" (blog).
- Training-stability extras: Zero-Centered RMSNorm with weight decay on norm weights, normalised router initialisation, native multi-token prediction (blog).
- MoE: 512 experts, 10 routed + 1 shared, expert FFN width 512; 80B total, about 3B active; context 262,144 native, extensible to 1,010,000 with YaRN (model card).

## Complexity
- Gated DeltaNet layers (36 of 48): constant state per sequence, `32 x 128 x 128 = 524,288` elements per layer by my arithmetic from the head counts (value heads x key dim x value dim), no per-token growth.
- Softmax layers (12 of 48): KV cache per token = `12 layers x 2 (K,V) x 2 KV heads x 256 = 12,288` elements (my arithmetic).
- Training compute for GDN layers is linear in T with chunkwise kernels; softmax layers are quadratic but only a quarter of depth.

## What it buys / what it costs
Buys (blog): trained on 15T tokens, under 80% of the GPU hours of Qwen3-30A-3B and 9.3% of the compute of Qwen3-32B; prefill throughput about 7x Qwen3-32B at 4K and over 10x beyond 32K; decode about 4x at 4K and over 10x beyond 32K; on RULER, the 80B Instruct beats Qwen3-30B-A3B-Instruct-2507 at all lengths and Qwen3-235B-A22B-Instruct-2507 within 256K.
Costs: two different kernel stacks to maintain; 25% of layers still carry a KV cache; the 3:1 ratio is described as the result of "systematic experiments" but ablation tables are not published in the blog.

## When I would pick it
A production-style default for long-context MoE serving: 3 linear layers to 1 gated softmax layer.

## Implementation notes for our PyTorch reproduction
- Reproduce the stack with `3 x GDN + 1 x gated-attention` repeating blocks; GDN heads asymmetric (QK 16, V 32, dim 128).
- Gated attention: head dim 256, partial RoPE 25%, sigmoid output gate on SDPA output, GQA 16:2.
- Norm: zero-centred RMSNorm; decoupled weight decay on norm scale.
- Transformers support landed in HF `transformers` main at release (blog); `config.json` lists `transformers_version 4.57.0.dev0`.

## Reported results worth reproducing
- Blog pre-training efficiency numbers and throughput curves (prefill and decode versus Qwen3-32B).
- RULER up to 256K against Qwen3-30B-A3B-Instruct-2507 and Qwen3-235B-A22B-Instruct-2507.

## Connections
Uses `gated-deltanet` and `gated-attention` directly. Same 3:1 philosophy as `kimi-linear` (KDA + MLA) and `lightninglm-v4` (3 DeltaNet : 1 sparse); older 7:1 version in `minimax-01-lightning`.
