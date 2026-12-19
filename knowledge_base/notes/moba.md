# MoBA: Mixture of Block Attention

Page numbers are PDF pages of arXiv v1 (2502.13189).

## Citation
Enzhe Lu, Zhejun Jiang, Jingyuan Liu, Yulun Du, Tao Jiang, Chao Hong, Shaowei Liu, Weiran He, et al. (25 authors; Moonshot AI). "MoBA: Mixture of Block Attention for Long-Context LLMs." arXiv:2502.13189, v1 2025-02-18. The GitHub repo `MoonshotAI/MoBA` has `MoBA_Tech_Report.pdf` in its initial commit, 2025-02-18T10:36Z. Venue: none confirmed (arXiv comment: "15 pages", technical report).

## The problem at that moment
Full attention is quadratic; sparse methods in the literature either bake in a strong structural bias (sliding window, sinks) or add learned selectors that are hard to train. MoBA wants a sparse pattern that is learned by the model, adds no parameters, and can be switched with full attention without retraining (p. 3-4).

## Mechanism
Plain words: split the keys into blocks, give each query a score per block (inner product with the block's mean-pooled key), keep the top-k blocks, always include the query's own block (with a causal mask), and run ordinary softmax attention over the selected keys. It borrows MoE top-k gating, with blocks as "experts".

Equations (p. 3):

- `MoBA(q, K, V) = softmax(q K[I]^T) V[I]`, `I` = union of selected blocks (eq. 2, 4)
- N tokens, n blocks, block size `B = N / n`, `I_i = [(i-1)B + 1, iB]` (eq. 3)
- `g_i = 1 if s_i in Topk({s_j}, k) else 0` (eq. 5)
- `s_i = <q, mean_pool(K[I_i])>` (eq. 6)
- Causality (p. 4): `s_i = -inf, g_i = 0` for any future block; the current block is always selected (`g_i = 1`) and attended with a causal mask.
- Special cases: sliding window and attention sink are MoBA with a fixed gate (recent blocks; initial + recent blocks) (p. 4).

## Complexity
- Training: each query attends at most `k B` keys, so `O(N k B)` for the attention scores plus `O(N n)` for gating; with fixed k and B this is linear in N but the gate term grows with n.
- Decode cache: MoBA keeps the full KV cache (all keys needed for selection and the mean-pooled block keys); savings are compute and memory traffic, not cache size.
- Reported sparsity: block 512 / top-3 gives `1 - 512*3/8192 = 81.25%` at 8K and 95.31% at 32K (p. 6-7); the 1M-model setting block 4096 / top-12 is 62.5% sparse at 128K (p. 9).

## What it buys / what it costs
Buys: drop-in replacement for full attention with the same parameters; up to 6.5x faster prefill at 1M tokens and a 16x reduction in attention time at 10M (p. 10); layer-wise hybrid with full attention (p. 8).
Costs: no cache saving; mean-pooled-key gating is a coarse proxy; quality in SFT needs the last few layers kept as full attention because sparse gradients hurt the loss on masked prompts (p. 8); Needle-in-a-haystack evidence is up to 1M.

## When I would pick it
When you want to convert an existing full-attention model to sparse long-context with minimal code and parameter changes, and to keep an easy fallback to full attention.

## Implementation notes for our PyTorch reproduction
- Algorithm 1 (p. 5): mean-pool K per block, `S = Q K_bar^T`, causal mask, `G = topk(S + M, k)`, run FlashAttention varlen on the self block (causal) and on the gathered MoBA blocks (non-causal), merge with online softmax.
- Scaling-law models (Table 1, p. 6): 822M parameters, 16 heads, 16 layers, hidden 2048, 15.3B tokens, block 512, top-3, sequence 8K.
- Fine-grained segmentation (p. 7): 32K context cut into 8/16/32/64/128 blocks with top-k 2/4/8/16/32 keeps sparsity constant; finer blocks help.
- Hybrid recipe (p. 8): train MoBA for 90% of tokens then switch to full attention for the last 10%; or keep the last several layers full during SFT. 1.5B / 30B-token run with 32K context, block 2048.
- Llama-8B-1M-MoBA (p. 9): continual pretraining from 128K to 256K, 512K, 1M with position interpolation; MoBA block 4096, top-12, 100B tokens in the final stage; last three layers stay full attention while the other 29 become MoBA.

## Reported results worth reproducing
- Scaling law fit (Figure 3c, p. 6): LM loss `2.625 C^-0.063` (MoBA) vs `2.622 C^-0.063` (full) at 8K; trailing loss at 32K `1.546 C^-0.108` vs `1.464 C^-0.097`.
- Table 2 (p. 9): Llama-8B-1M MoBA vs Full: RULER@128K 0.7818 vs 0.7849; LongBench@32K 0.4828 vs 0.4821; MMLU 0.4903 vs 0.4904; GSM8K 0.7278 vs 0.7142.
- Figure 2 and text (p. 5, 10): speedups.

## Connections
Same period and goal as `nsa` (which adds compression and gating and trains a hardware-aligned kernel) and `dsa` (learned indexer instead of mean-pooled keys). Kimi Linear (`kimi-linear`) is from the same company and takes the linear-state route instead. Related: sliding window and attention sinks (`gpt-oss`).
