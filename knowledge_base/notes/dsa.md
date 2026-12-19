# DeepSeek Sparse Attention (DSA) and the lightning indexer

Page numbers are PDF pages of the primary report `DeepSeek_V3_2.pdf` (6 pages) unless marked "V3.2 paper" (arXiv 2512.02556).

## Citation
DeepSeek-AI. "DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention." Technical report, PDF `DeepSeek_V3_2.pdf` in https://github.com/deepseek-ai/DeepSeek-V3.2-Exp (first committed 2025-09-29T08:38Z; the HF repo `deepseek-ai/DeepSeek-V3.2-Exp` was created 2025-09-29T06:07Z; DeepSeek API news item "DeepSeek-V3.2-Exp Release" is dated 2025/09/29). Not on arXiv. The same mechanism is re-published in the arXiv paper "DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models", arXiv:2512.02556, v1 2025-12-02 (V3.2 paper, pp. 3-6). Venue: none.

## The problem at that moment
Even with MLA's small cache, core attention cost still grows as `O(L^2)` in context length L, and decode reads every cached entry. NSA and MoBA had shown trainable sparse attention; DeepSeek wanted a fine-grained, per-token top-k pattern retrofitted onto an existing 128K model by continued training.

## Mechanism
Plain words: a tiny second attention-like network (the lightning indexer) scores every earlier token for the current query; only the top-k KV entries by that score go into the real attention. The indexer is trained to imitate the main attention distribution.

Equations (p. 1-3), `h_t in R^d` the query token, `h_s` an earlier token:

- Index score: `I_{t,s} = sum_{j=1}^{H^I} w^I_{t,j} . ReLU( q^I_{t,j} . k^I_s )` (eq. 1), with `q^I_{t,j} in R^{d^I}` and `w^I_{t,j} in R` from `h_t`, `k^I_s in R^{d^I}` from `h_s`, `H^I` indexer heads. ReLU is chosen for throughput; the indexer has few heads and runs in FP8 (p. 1).
- Selection: `u_t = Attn( h_t, { c_s | I_{t,s} in Top-k(I_{t,:}) } )` (eq. 2).
- Indexer warm-up loss, with `p_{t,:}` the L1-normalised sum of main attention scores over heads: `L_I = sum_t KL( p_{t,:} || softmax(I_{t,:}) )` (eq. 3, p. 3).
- Sparse stage loss on the selected set `S_t`: `L_I = sum_t KL( p_{t,S_t} || softmax(I_{t,S_t}) )` (eq. 4). The indexer input is detached from the graph: the indexer learns only from `L_I`, the model only from the LM loss (p. 3).
- Instantiation: DSA sits on the MQA mode of MLA, so each latent KV vector is shared by all query heads (p. 2, Fig. 1); this is required for efficient kernels (citing NSA).

## Complexity
- Core attention: `O(L^2)` becomes `O(L k)` with `k << L` selected tokens (V3.2 paper p. 5). The indexer is still `O(L^2)` per layer but cheaper (few heads, FP8, ReLU).
- Decode KV cache: unchanged, since every entry must stay available for selection (plus the small indexer keys `k^I_s`). The saving is compute and memory traffic.

## What it buys / what it costs
Buys: V3.2-Exp matches V3.1-Terminus (e.g. MMLU-Pro 85.0 vs 85.0, GPQA-Diamond 79.9 vs 80.7, BrowseComp 40.1 vs 38.5, p. 4) while reducing long-context cost; API price cut by over 50% at launch (API news page). V3.2 paper reports end-to-end cost curves on H800 (Fig. 3, p. 6).
Costs: continued-training pipeline and custom kernels; an auxiliary indexer; approximation can miss useful tokens; no cache reduction.

## When I would pick it
When you already have a strong dense (ideally MLA/MQA-style) long-context model and want a retrofit with minimal quality loss; when you need exact softmax over a small selected set rather than recurrent state.

## Implementation notes for our PyTorch reproduction
- Start from a 128K checkpoint. Stage 1 dense warm-up: freeze everything except the indexer, LR 1e-3, 1,000 steps of 16 sequences x 128K tokens = 2.1B tokens (p. 3).
- Stage 2 sparse training: all parameters, LR 7.3e-6, top-k = 2,048 key-value tokens per query, 15,000 steps of 480 sequences x 128K = 943.7B tokens (p. 3).
- Post-training uses the same sparse attention, with the same specialist-distillation and GRPO pipeline as V3.1-Terminus (p. 3).
- Indexer width `H^I`, `d^I` are in the released inference code (https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference), not in the report text.
- For short-sequence prefill the V3.2 paper simulates DSA with a masked MHA mode (p. 5).

## Reported results worth reproducing
- Table of V3.1-Terminus vs V3.2-Exp on MMLU-Pro, GPQA, HLE, BrowseComp, SimpleQA, LiveCodeBench, Codeforces and more (p. 4).
- Token cost vs position, H800 at 2 USD per GPU-hour (V3.2 paper Fig. 3, p. 6).

## Connections
Builds on `mla` (instantiated in MQA mode) and borrows kernel constraints from `nsa`. Re-used inside `deepseek-v4-csa`, where "CSA applies the DSA strategy" to compressed KV entries (V4 paper p. 10). Contrast: `moba` uses a parameter-free mean-pooled block score.
