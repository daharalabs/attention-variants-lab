# FlashAttention

## Citation
Dao, Fu, Ermon, Rudra, Re. "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness." arXiv:2205.14135, v1 27 May 2022 (arXiv API `<published>`). Venue not stated in the arXiv record or on the PDF first page; not recorded here. The GitHub repo Dao-AILab/flash-attention was created 2022-05-19 (GitHub API), eight days before arXiv v1.

## The problem at that moment
Approximate attention (sparse, low-rank, Linformer, Performer, Reformer) cut FLOPs to near-linear but "many of them do not display wall-clock speedup" because they ignore memory traffic (p. 1). Standard attention writes the `[N, N]` matrices S and P to GPU HBM and reads them back; it is memory-bound, not compute-bound (p. 4).

## Mechanism
Plain words: compute the exact same softmax attention, but never materialise the N x N matrix. Load a block of K and V into on-chip SRAM, loop over blocks of Q, keep running row-max and row-sum statistics so the softmax can be assembled block by block, and write only the output O. In the backward pass, recompute S and P from Q, K, V blocks instead of storing them.
Online softmax (p. 5): for blocks x^(1), x^(2):
$$m(x)=\max(m(x^{(1)}),m(x^{(2)})),\quad \ell(x)=e^{m(x^{(1)})-m(x)}\ell(x^{(1)})+e^{m(x^{(2)})-m(x)}\ell(x^{(2)})$$
Algorithm 1 (p. 5), `Q, K, V: [N, d]`: block sizes `B_c = ceil(M/(4d))`, `B_r = min(ceil(M/(4d)), d)` for SRAM size M; outer loop over K/V blocks, inner loop over Q blocks; per tile `S_ij = Q_i K_j^T: [B_r, B_c]`, update `(m, l)` and rescale O_i.
Theorem 1: exact output, `O(N^2 d)` FLOPs, `O(N)` extra memory.

## Complexity
Training FLOPs unchanged O(N^2 d) (actually somewhat higher because of recomputation: 75.2 vs 66.6 GFLOPs in Fig. 2, p. 6). HBM accesses: standard `Theta(N d + N^2)`, FlashAttention `Theta(N^2 d^2 / M)` (Theorem 2, p. 6). Memory linear in N. Decode-time KV cache is unaffected: `2 * H_kv * d_head * bytes` per token per layer. This is a kernel, not a new attention function.

## What it buys / what it costs
Buys: 7.3 ms vs 41.7 ms fwd+bwd for GPT-2 medium attention at N=1024 (Fig. 2, p. 6); 15% faster BERT-large than the MLPerf 1.1 record (Table 1, p. 7); up to 3x end-to-end vs Hugging Face GPT-2 (Table 2, p. 8); longer context at the same wall clock (Table 4, p. 8). Same outputs, no quality trade.
Costs: a hand-written CUDA kernel per head-dim and architecture (compile-time hassle); extra FLOPs from recomputation; the training path still has O(N^2) compute; the paper's kernel is not reusable for arbitrary attention variants without rewriting; sequence-parallel work partitioning was weak (fixed in FA2).

## When I would pick it
Always, for exact softmax attention on GPU, unless the variant (custom bias, exotic mask) is not supported, in which case use PyTorch SDPA with a fallback.

## Implementation notes for our PyTorch reproduction
- For a reproduction, implement the tiled online-softmax loop in PyTorch to verify numerics (compare against `softmax(QK^T/sqrt(d))V` in fp32), then use `torch.nn.functional.scaled_dot_product_attention` for speed.
- Keep m (row max) and l (row sum) in fp32; rescale with `exp(m_old - m_new)`.
- Scale 1/sqrt(d) is applied to S before the softmax, as in standard attention.
- Causal masking: skip fully masked tiles, mask only diagonal tiles.
- Block-sparse variant uses a block mask M of shape `[N/B_r, N/B_c]` and skips zero blocks; IO is `Theta(N d + N^2 d^2 s / M)` (Prop. 4, p. 7).

## Reported results worth reproducing
- GPT-2 small on OpenWebText, 8xA100: HF 9.5 days, Megatron 4.7, FlashAttention 2.7 days, all ppl 18.2 (Table 2, p. 8).
- GPT-2 small at 4K context with FlashAttention: ppl 17.5 in 3.6 days vs Megatron 1K ppl 18.2 in 4.7 days (Table 4, p. 8).
- LRA average 59.8 vs 59.3 standard; 2.4x speedup (block-sparse 2.8x) (Table 3, p. 8).
- BERT-large to 72.0% MLM accuracy: 17.4 vs 20.0 minutes (Table 1, p. 7).

## Connections
Successors: FlashAttention-2 (better work partitioning), FlashAttention-3, Flash-Decoding. It makes long-context training of RoPE-extended models practical and underlies fused sliding-window and GQA kernels. Contrast with algorithmic approximations (Performer, sparse), which the paper says lose to it in wall-clock.
