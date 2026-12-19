# H2O: Heavy-Hitter Oracle KV-cache eviction (added entry)

## Citation
Zhang, Sheng, Zhou, Chen, Zheng, Cai, Song, Tian, Re, Barrett, Wang, Chen. "H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models." arXiv:2306.14048, v1 24 Jun 2023 (arXiv API `<published>`; the API title renders as "H$_2$O: ..."). First author Zhenyu Zhang, 12 authors. No venue on the arXiv record or first page; none recorded. Code: github.com/FMInference/H2O.

## The problem at that moment
The KV cache grows linearly with sequence length and batch size and competes with model weights for GPU memory, which makes long-generation serving (dialogue, story writing) costly (abstract, p. 1). A cache eviction policy was needed that does not destroy generation quality, but the optimal one is combinatorial.

## Mechanism
Plain words: attention scores are very sparse, and the total attention a token has received over time follows a power law. A small set of "heavy hitters" (H2) dominates. Keep a fixed budget of k KV entries made of the heavy hitters (highest accumulated attention) plus the most recent tokens, and evict one entry at each step.
Observation (p. 4): thresholding at 1% of each row's maximum, attention sparsity exceeds 95% in nearly every layer of a pre-trained OPT model. Eviction policy (Def. 4.3, p. 6): `|S_i| = k` and at most one eviction per step: `S_i = (S_{i-1} ∪ {i}) \ {u}`, `u = argmax_v F_score(S_{i-1} ∪ {i} \ {v})`, with `F_score(T) = sum_{s in T} o_s`, the accumulated normalised attention `o_i = D_i^{-1} exp(Q_i K_{S_i}^T)` (Algorithm 1, p. 6). The "local" statistic uses only attention seen so far, which the paper finds as effective as the infeasible global one (Fig. 2d, p. 4). Evicted entries are overwritten in place to avoid memory swaps (p. 6).
Theory (Theorem 4.4, p. 6): under a dynamic-submodular assumption, `f(S~_i) >= (1-alpha)(1-1/e) max_{|S|=k} f(S) - beta`.

## Complexity
Cache fixed at k entries per head: bytes per token per layer `2 * H_kv * d_head * bytes` but for k tokens total instead of T. Per step the policy adds an O(k) update of accumulated scores. With 20% heavy hitters the paper reports up to 29x, 29x and 3x throughput over DeepSpeed Zero-Inference, Hugging Face Accelerate and FlexGen on OPT-6.7B and OPT-30B, and up to 1.9x lower latency at equal batch size (abstract).

## What it buys / what it costs
Buys: a drop-in, training-free cache policy; accuracy retained with 20% KV budget across OPT, LLaMA, GPT-NeoX on a range of tasks (Fig. 2, p. 4; Fig. 4); a theoretical story.
Costs: evicted tokens are gone for good (the model cannot recover them later), so needle-style retrieval of an evicted fact fails; accumulated scores bias toward early tokens, as attention-sink work later showed (StreamingLLM); needs attention scores at every step, which a fused FlashAttention kernel does not expose; the guarantees rely on a submodularity assumption the paper states as "mild".

## When I would pick it
Memory-bound serving of long generations where a lossy cache is acceptable; contrast with exact-cache methods (GQA, MLA) and with fixed-window plus sinks.

## Implementation notes for our PyTorch reproduction
- Keep a per-head accumulator of attention received by each cached token; update it every step with the new row of normalised attention.
- Budget: heavy hitters and recent window share the budget; the paper's headline setting is 20% of the full cache (abstract; Fig. 2 uses 20% KV cache budget).
- Evict one token per step per head; do not renumber positions inside the paper's pipeline; if you use RoPE, decide whether positions are original or cache-relative (the sinks paper argues for cache-relative).
- The "local" statistic is sufficient: no future information is needed (p. 4).

## Reported results worth reproducing
- Attention sparsity above 95% in almost all layers of OPT on WikiText-103 (p. 4).
- Fig. 2 (p. 4): removing heavy hitters degrades accuracy; H2O with local statistic matches the baseline at 20% budget; "Local" (most recent only) is worse.
- Throughput and latency gains quoted above (abstract).

## Connections
Alternative to StreamingLLM (sink tokens plus window) and to Landmark Attention (retrieve instead of discard). Related eviction ideas: Scissorhands, SnapKV (2024, other era). Same exact-attention-score family as sparse/top-k attention.
