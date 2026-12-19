# gpt-oss: alternating banded-window and dense attention with a learned softmax bias

Page numbers are PDF pages of arXiv v1 (2508.10925); the architecture paragraph is on PDF page 5 (printed page 4).

## Citation
OpenAI. "gpt-oss-120b & gpt-oss-20b Model Card." arXiv:2508.10925, v1 2025-08-08. Launch: OpenAI "Introducing gpt-oss" page, dated August 5, 2025; Hugging Face repos `openai/gpt-oss-120b` and `-20b` were created 2025-08-04T22:33Z (UTC, the evening before). So the model card appeared on arXiv three days after the release. Venue: none.

## The problem at that moment
Open-weight reasoning models must run on a single GPU (120b) or a consumer device (20b). Long contexts make full attention on every layer expensive; pure sliding windows lose long-range information; softmax forces every head to attend to something (the "sink" problem).

## Mechanism
Plain words: layers alternate between banded sliding-window attention (bandwidth 128 tokens) and fully dense attention. Every head has a learned scalar added to the softmax denominator, so the head can put almost all its mass on that dummy slot and "pay no attention to any tokens" (p. 5).

- Attention (p. 5): "attention blocks alternate between banded window and fully dense patterns, where the bandwidth is 128 tokens. Each layer has 64 query heads of dimension 64, and uses Grouped Query Attention with 8 key-value heads." RoPE; dense layers extended to 131,072 tokens with YaRN.
- Sink: "Each attention head has a learned bias in the denominator of the softmax, similar to off-by-one attention and attention sinks". Written out (my formulation, consistent with the card and with MiMo-V2-Flash eq. 3 and DeepSeek-V4 eq. 27): `a_ij = exp(z_ij) / ( exp(b_h) + sum_k exp(z_ik) )` with a learnable per-head scalar `b_h`; the extra mass is not assigned to any value.
- Models (p. 5): gpt-oss-120b has 36 layers, 116.8B total / 5.1B active parameters; gpt-oss-20b has 24 layers, 20.9B total / 3.6B active; residual width 2880; MoE with top-4 experts per token. Tokenizer o200k_harmony, 201,088 tokens (p. 6).

## Complexity
- Windowed layers: `O(T w)` compute and a KV cache of at most `w = 128` tokens per layer, independent of context.
- Dense layers: `O(T^2)` compute and `2 x 8 x 64 = 1,024` KV elements per token per layer (my arithmetic: K and V, 8 KV heads, head dim 64).
- Per token across 36 layers at long context, only the dense half contributes growing cache: about `18 x 1,024 = 18,432` elements (assuming the layers alternate 1:1).

## What it buys / what it costs
Buys: roughly half the layers have a bounded cache; long-context reach via YaRN on the dense layers; the sink bias lets heads switch off.
Costs: the dense layers still grow linearly in cache and quadratically in compute; the card does not publish ablations for window size, alternation ratio or the bias, so those choices cannot be defended from this source alone.

## When I would pick it
When you want a simple, kernel-friendly long-context compromise without recurrent state, and an explicit, learnable alternative to the first-token sink.

## Implementation notes for our PyTorch reproduction
- Alternate `sliding_window(128)` and `dense` layers (the model card says "alternate"; the exact starting layer is in the released code, not in the card).
- Add a per-head learnable scalar logit to the softmax denominator; keep it out of the value sum. MiMo-V2-Flash writes the same trick as `exp(sink - m_i)` added to the denominator (`mimo-v2-flash`, eq. 3, p. 7).
- GQA 64 query heads / 8 KV heads / head dim 64.
- YaRN to 131,072 on dense layers only.

## Reported results worth reproducing
The card's architecture section reports no attention-specific ablations; use its headline benchmarks only as end-to-end sanity checks.

## Connections
Attention sinks originated with StreamingLLM (2023, covered in the 2021-2023 notes); `gated-attention` removes sinks by gating instead; `mimo-v2-flash` and `deepseek-v4-csa` reuse the learned sink bias. Sliding-window alternation follows GPT-3 and Gemma (`gemma3`).
