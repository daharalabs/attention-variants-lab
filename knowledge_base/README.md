# Knowledge base

Every mechanism in this lab, in the order it first appeared. The table is generated from
[`registry/`](registry/) by `scripts/build_kb_index.py`; do not edit it by hand.

**How dates are checked.** `launch_date` is the earliest public primary source: the arXiv v1
`<published>` date for papers (re-checked against the arXiv API by
`scripts/verify_kb_dates.py`, weekly in CI), otherwise the original post, report or release page
named in `date_source`. Where a mechanism was public before its well-known paper (a blog, a
GitHub release, an announcement), the earlier date wins and the entry says why. A precursor
counts only if it describes the same mechanism (for example, linear scaling of RoPE positions);
related ideas that merely motivate a paper do not override its date. Entries marked **unverified**
have a date that is an upper bound or comes from a single secondary mirror.

**Errata.** Misdatings and misattributions found while building this, including several claims in
the ERA V5 Session 8 course lecture (not public): [2014–2020](registry/era1_ERRATA.md) ·
[2021–2023](registry/era2_ERRATA.md) · [2024–2026](registry/era3_ERRATA.md).

PDFs and extracted text are kept out of git (licences); every entry links to its primary source.

**75 entries.** ✓ = in the course's required list.

| Launched | Mechanism | Family | First author | Primary source | Course |
|---|---|---|---|---|---|
| 2014-09-01 | [Additive (Bahdanau) attention](notes/additive-attention.md) | foundation | Bahdanau | [arXiv 1409.0473](https://arxiv.org/abs/1409.0473) |  |
| 2015-02-10 | [Soft and hard visual attention (Show, Attend and Tell)](notes/show-attend-tell.md) | foundation | Xu | [arXiv 1502.03044](https://arxiv.org/abs/1502.03044) |  |
| 2015-08-17 | [Luong (multiplicative) attention: global, local, input feeding](notes/luong-attention.md) | foundation | Luong | [arXiv 1508.04025](https://arxiv.org/abs/1508.04025) |  |
| 2016-10-20 | [Fast weights: outer-product memory as attention to the recent past](notes/fast-weights.md) | recurrent-state | Ba | [arXiv 1610.06258](https://arxiv.org/abs/1610.06258) |  |
| 2017-05-08 | [Learned absolute position embeddings (ConvS2S)](notes/learned-abs-pos.md) | positional | Gehring | [arXiv 1705.03122](https://arxiv.org/abs/1705.03122) | ✓ |
| 2017-06-12 | [Scaled dot-product attention and multi-head attention (Transformer)](notes/scaled-dot-product-mha.md) | exact-softmax | Vaswani | [arXiv 1706.03762](https://arxiv.org/abs/1706.03762) | ✓ |
| 2017-06-12 | [Sinusoidal positional encoding](notes/sinusoidal-pe.md) | positional | Vaswani | [arXiv 1706.03762](https://arxiv.org/abs/1706.03762) | ✓ |
| 2018-01-30 | [Memory-compressed attention and decoder-only Transformer](notes/memory-compressed-attention.md) | kv-cache | Liu | [arXiv 1801.10198](https://arxiv.org/abs/1801.10198) |  |
| 2018-02-15 | [Image Transformer: block-local self-attention](notes/image-transformer.md) | sparse | Parmar | [arXiv 1802.05751](https://arxiv.org/abs/1802.05751) |  |
| 2018-03-06 | [Relative position representations (Shaw et al.)](notes/shaw-relative-pos.md) | positional | Shaw | [arXiv 1803.02155](https://arxiv.org/abs/1803.02155) |  |
| 2018-06-11 | [GPT-1: decoder-only Transformer with learned absolute positions](notes/gpt1.md) | foundation | Radford | [source](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) | ✓ |
| 2018-10-11 | [BERT: bidirectional encoder with learned absolute positions](notes/bert.md) | foundation | Devlin | [arXiv 1810.04805](https://arxiv.org/abs/1810.04805) | ✓ |
| 2019-01-09 | [Transformer-XL: segment recurrence with relative positional attention](notes/transformer-xl.md) | recurrent-state | Dai | [arXiv 1901.02860](https://arxiv.org/abs/1901.02860) |  |
| 2019-04-23 | [Sparse Transformer: strided and fixed factorised attention](notes/sparse-transformer.md) | sparse | Child | [arXiv 1904.10509](https://arxiv.org/abs/1904.10509) | ✓ |
| 2019-05-19 | [Adaptive Attention Span (learned per-head window)](notes/adaptive-span.md) | sparse | Sukhbaatar | [arXiv 1905.07799](https://arxiv.org/abs/1905.07799) |  |
| 2019-10-23 | [T5 relative position bias (scalar logit bias, log-spaced buckets)](notes/t5-relative-bias.md) | positional | Raffel | [arXiv 1910.10683](https://arxiv.org/abs/1910.10683) |  |
| 2019-11-06 | [Multi-Query Attention](notes/mqa.md) | kv-cache | Shazeer | [arXiv 1911.02150](https://arxiv.org/abs/1911.02150) | ✓ |
| 2020-01-13 | [Reformer: LSH attention, reversible layers, chunked FFN](notes/reformer.md) | sparse | Kitaev | [arXiv 2001.04451](https://arxiv.org/abs/2001.04451) |  |
| 2020-03-12 | [Routing Transformer: content-based sparse attention via online k-means](notes/routing-transformer.md) | sparse | Roy | [arXiv 2003.05997](https://arxiv.org/abs/2003.05997) |  |
| 2020-04-10 | [Longformer: sliding window plus global tokens](notes/longformer.md) | sparse | Beltagy | [arXiv 2004.05150](https://arxiv.org/abs/2004.05150) | ✓ |
| 2020-06-08 | [Linformer: low-rank projection of keys and values](notes/linformer.md) | linear | Wang | [arXiv 2006.04768](https://arxiv.org/abs/2006.04768) |  |
| 2020-06-29 | [Linear attention ("Transformers are RNNs")](notes/linear-attention.md) | linear | Katharopoulos | [arXiv 2006.16236](https://arxiv.org/abs/2006.16236) | ✓ |
| 2020-07-28 | [BigBird: random + window + global attention](notes/bigbird.md) | sparse | Zaheer | [arXiv 2007.14062](https://arxiv.org/abs/2007.14062) |  |
| 2020-09-30 | [Performer: FAVOR+ positive orthogonal random features](notes/performer.md) | kernel | Choromanski | [arXiv 2009.14794](https://arxiv.org/abs/2009.14794) |  |
| 2021-02-22 | [Delta rule for linear attention (Delta Network / DeltaNet precursor)](notes/delta-rule-fwp.md) | linear | Schlag | [arXiv 2102.11174](https://arxiv.org/abs/2102.11174) | ✓ |
| 2021-03-23 | [Rotary Position Embedding (RoPE, RoFormer)](notes/rope.md) | positional | Su | [arXiv 2104.09864](https://arxiv.org/abs/2104.09864) | ✓ |
| 2021-08-27 | [Attention with Linear Biases (ALiBi)](notes/alibi.md) | positional | Press | [arXiv 2108.12409](https://arxiv.org/abs/2108.12409) | ✓ |
| 2021-10-31 | [S4 (Structured State Spaces)](notes/s4.md) | recurrent-state | Gu | [arXiv 2111.00396](https://arxiv.org/abs/2111.00396) |  |
| 2022-04-05 | [PaLM (multi-query attention and RoPE at 540B)](notes/palm-mqa-rope.md) | foundation | Chowdhery | [arXiv 2204.02311](https://arxiv.org/abs/2204.02311) |  |
| 2022-05-27 | [FlashAttention (IO-aware exact attention)](notes/flashattention.md) | kernel | Dao | [arXiv 2205.14135](https://arxiv.org/abs/2205.14135) |  |
| 2022-12-20 | [xPos / LeX Transformer](notes/xpos.md) | positional | Sun | [arXiv 2212.10554](https://arxiv.org/abs/2212.10554) |  |
| 2022-12-28 | [H3 (Hungry Hungry Hippos)](notes/h3.md) | recurrent-state | Fu | [arXiv 2212.14052](https://arxiv.org/abs/2212.14052) |  |
| 2023-02-21 | [Hyena Hierarchy](notes/hyena.md) | recurrent-state | Poli | [arXiv 2302.10866](https://arxiv.org/abs/2302.10866) |  |
| 2023-02-27 | [LLaMA (RoPE + RMSNorm + SwiGLU open decoder)](notes/llama1-rope.md) | foundation | Touvron | [arXiv 2302.13971](https://arxiv.org/abs/2302.13971) |  |
| 2023-05-22 | [Grouped-Query Attention (GQA)](notes/gqa.md) | kv-cache | Ainslie | [arXiv 2305.13245](https://arxiv.org/abs/2305.13245) | ✓ |
| 2023-05-22 | [RWKV (Receptance Weighted Key Value)](notes/rwkv.md) | recurrent-state | Peng | [arXiv 2305.13048](https://arxiv.org/abs/2305.13048) |  |
| 2023-05-25 | [Landmark Attention](notes/landmark-attention.md) | sparse | Mohtashami | [arXiv 2305.16300](https://arxiv.org/abs/2305.16300) |  |
| 2023-05-31 | [NoPE: no positional encoding for length generalisation](notes/nope-length-generalization.md) | positional | Kazemnejad | [arXiv 2305.19466](https://arxiv.org/abs/2305.19466) |  |
| 2023-06-21 | [Position Interpolation (linear RoPE scaling)](notes/position-interpolation.md) | positional | Chen | [arXiv 2306.15595](https://arxiv.org/abs/2306.15595) |  |
| 2023-06-24 | [H2O (Heavy-Hitter Oracle KV eviction)](notes/h2o.md) | kv-cache | Zhang | [arXiv 2306.14048](https://arxiv.org/abs/2306.14048) |  |
| 2023-06-29 | [NTK-aware scaled RoPE (base change)](notes/ntk-aware-rope.md) | positional | bloc97 | [source](https://www.reddit.com/r/LocalLLaMA/comments/14lz7j5/ntkaware_scaled_rope_allows_llama_models_to_have/) | ✓ |
| 2023-06-30 | [Dynamic NTK scaling (dynamically scaled RoPE)](notes/dynamic-ntk-rope.md) | positional | emozilla | [source](https://www.reddit.com/r/LocalLLaMA/comments/14mrgpr/dynamically_scaled_rope_further_increases/) |  |
| 2023-07-17 | [FlashAttention-2](notes/flashattention-2.md) | kernel | Dao | [arXiv 2307.08691](https://arxiv.org/abs/2307.08691) |  |
| 2023-07-17 | [Retentive Network (retention)](notes/retnet.md) | recurrent-state | Sun | [arXiv 2307.08621](https://arxiv.org/abs/2307.08621) |  |
| 2023-07-18 | [Llama 2 (GQA at 34B/70B, 4k context)](notes/llama2-gqa.md) | foundation | Touvron | [arXiv 2307.09288](https://arxiv.org/abs/2307.09288) |  |
| 2023-08-24 | [Code Llama long-context fine-tuning with RoPE base 1,000,000](notes/code-llama-rope-base.md) | foundation | Rozière | [arXiv 2308.12950](https://arxiv.org/abs/2308.12950) |  |
| 2023-08-31 | [YaRN (Yet another RoPE extensioN)](notes/yarn.md) | positional | Peng | [arXiv 2309.00071](https://arxiv.org/abs/2309.00071) | ✓ |
| 2023-09-27 | [Sliding window attention (Mistral 7B) with rolling-buffer cache and GQA](notes/sliding-window-attention-mistral.md) | sparse | Jiang | [arXiv 2310.06825](https://arxiv.org/abs/2310.06825) | ✓ |
| 2023-09-29 | [Attention sinks / StreamingLLM](notes/attention-sinks.md) | kv-cache | Xiao | [arXiv 2309.17453](https://arxiv.org/abs/2309.17453) | ✓ |
| 2023-12-01 | [Mamba (selective state space model)](notes/mamba.md) | recurrent-state | Gu | [arXiv 2312.00752](https://arxiv.org/abs/2312.00752) |  |
| 2023-12-11 | [Gated Linear Attention (GLA) and FlashLinearAttention](notes/gla.md) | linear | Yang | [arXiv 2312.06635](https://arxiv.org/abs/2312.06635) |  |
| 2024-02-29 | [Griffin (RG-LRU gated linear recurrence + local attention hybrid)](notes/griffin.md) | hybrid | De | [arXiv 2402.19427](https://arxiv.org/abs/2402.19427) |  |
| 2024-05-06 | [Multi-head Latent Attention](notes/mla.md) | kv-cache | DeepSeek-AI | [arXiv 2405.04434](https://arxiv.org/abs/2405.04434) | ✓ |
| 2024-05-31 | [Mamba-2 / Structured State Space Duality (SSD)](notes/mamba2.md) | recurrent-state | Dao | [arXiv 2405.21060](https://arxiv.org/abs/2405.21060) |  |
| 2024-06-10 | [DeltaNet (delta rule, parallelised over sequence length)](notes/deltanet.md) | recurrent-state | Yang | [arXiv 2406.06484](https://arxiv.org/abs/2406.06484) | ✓ |
| 2024-07-05 | [Test-Time Training layers (TTT-Linear, TTT-MLP)](notes/ttt.md) | recurrent-state | Sun | [arXiv 2407.04620](https://arxiv.org/abs/2407.04620) |  |
| 2024-07-11 | [FlashAttention-3 (Hopper asynchrony and FP8 kernel)](notes/flashattention-3.md) | kernel | Shah | [arXiv 2407.08608](https://arxiv.org/abs/2407.08608) |  |
| 2024-10-07 | [Differential attention](notes/differential-transformer.md) | exact-softmax | Ye | [arXiv 2410.05258](https://arxiv.org/abs/2410.05258) |  |
| 2024-12-09 | [Gated DeltaNet](notes/gated-deltanet.md) | recurrent-state | Yang | [arXiv 2412.06464](https://arxiv.org/abs/2412.06464) | ✓ |
| 2024-12-31 | [Titans (neural long-term memory with surprise and forgetting)](notes/titans.md) | recurrent-state | Behrouz | [arXiv 2501.00663](https://arxiv.org/abs/2501.00663) |  |
| 2025-01-14 | [Lightning attention hybrid (7 linear : 1 softmax) at 456B MoE scale](notes/minimax-01-lightning.md) | hybrid | MiniMax | [arXiv 2501.08313](https://arxiv.org/abs/2501.08313) |  |
| 2025-02-16 | [Native Sparse Attention (compression + selection + sliding window, trained natively)](notes/nsa.md) | sparse | Yuan | [arXiv 2502.11089](https://arxiv.org/abs/2502.11089) |  |
| 2025-02-18 | [Mixture of Block Attention](notes/moba.md) | sparse | Lu | [arXiv 2502.13189](https://arxiv.org/abs/2502.13189) |  |
| 2025-03-12 | [Gemma 3 local/global attention (5:1, 1024 window)](notes/gemma3.md) | hybrid | Gemma Team | [arXiv 2503.19786](https://arxiv.org/abs/2503.19786) |  |
| 2025-03-18 | [RWKV-7 "Goose" generalised delta rule](notes/rwkv7.md) | recurrent-state | Peng | [arXiv 2503.14456](https://arxiv.org/abs/2503.14456) |  |
| 2025-05-10 | [Gated attention (head-specific sigmoid gate after SDPA)](notes/gated-attention.md) | exact-softmax | Qiu | [arXiv 2505.06708](https://arxiv.org/abs/2505.06708) |  |
| 2025-08-05 | [Alternating banded-window / dense attention with learned softmax-denominator bias (attention sink)](notes/gpt-oss.md) | sparse | OpenAI | [arXiv 2508.10925](https://arxiv.org/abs/2508.10925) | ✓ |
| 2025-09-11 | [Qwen3-Next hybrid (3 Gated DeltaNet : 1 gated attention) with ultra-sparse MoE](notes/qwen3-next.md) | hybrid | Qwen Team | [source](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd) |  |
| 2025-09-29 | [DeepSeek Sparse Attention with lightning indexer](notes/dsa.md) | sparse | DeepSeek-AI | [source](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) | ✓ |
| 2025-10-30 | [Kimi Delta Attention (channel-wise gated delta rule) in a 3:1 hybrid with NoPE MLA](notes/kimi-linear.md) | hybrid | Kimi Team | [arXiv 2510.26692](https://arxiv.org/abs/2510.26692) |  |
| 2025-12-13 | [DroPE (drop positional embeddings after pretraining, then recalibrate)](notes/drope.md) | positional | Gelberg | [arXiv 2512.12167](https://arxiv.org/abs/2512.12167) | ✓ |
| 2025-12-16 | [MiMo-V2-Flash hybrid SWA (128 window, 5:1) with learnable attention-sink bias](notes/mimo-v2-flash.md) | hybrid | Xiaomi LLM-Core Team | [arXiv 2601.02780](https://arxiv.org/abs/2601.02780) |  |
| 2026-01-28 | [Architecture-conditioned scaling law with critical depth (depth vs width)](notes/depth-delusion.md) | foundation | Fahim | [arXiv 2601.20994](https://arxiv.org/abs/2601.20994) |  |
| 2026-04-24 | [Compressed Sparse Attention (CSA) interleaved with Heavily Compressed Attention (HCA)](notes/deepseek-v4-csa.md) | sparse | DeepSeek-AI | [arXiv 2606.19348](https://arxiv.org/abs/2606.19348) | ✓ |
| 2026-06-05 | [LightningLM DDDGDDDG schedule (DeltaNet D-layers, variance-adaptive top-k sparse G-layers) with Memory Stream](notes/lightninglm-v4.md) | hybrid | Shravan | [arXiv 2606.07404](https://arxiv.org/abs/2606.07404) |  |
