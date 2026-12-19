# FlashAttention-2

## Citation
Dao. "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." arXiv:2307.08691, v1 17 Jul 2023 (arXiv API `<published>`). Single author. Venue not stated on the arXiv record or PDF first page; not recorded here.

## The problem at that moment
FlashAttention (2022) made exact attention memory-linear, but its forward pass reached only 30-50% and its backward pass 25-35% of A100 peak FLOPs/s, against 80-90% for an optimised GEMM (p. 2). Context lengths were jumping (GPT-4 32k, MPT 65k, Claude 100k, p. 1) and attention was the bottleneck.

## Mechanism
Same exact attention as FlashAttention, with three changes to the kernel (p. 2):
1. Fewer non-matmul FLOPs. A100 does 312 TFLOPs/s of fp16 matmul but only 19.5 TFLOPs/s non-matmul fp32, so each non-matmul FLOP costs about 16x a matmul FLOP (p. 5). Keep the output accumulator un-scaled and divide by the row sum `l` once at the end; save only the logsumexp `L = m + log(l)` for the backward pass rather than both `m` and `l` (p. 5).
2. Parallelise over sequence length too. Swap the loops: outer over query row blocks, inner over K/V column blocks, and give each query block its own thread block, so long sequences with small batch*heads still fill the 108 SMs (p. 8). The backward pass parallelises over column blocks and combines dQ with atomic adds (p. 8).
3. Within a thread block, split Q across warps and keep K, V shared ("split-Q") instead of splitting K/V ("split-K"), removing shared-memory round trips (p. 9).
Online update (Algorithm 1, p. 6), `Q_i: [B_r, d]`, `K_j, V_j: [B_c, d]`:
$$O^{(j)}_i = \mathrm{diag}(e^{m^{(j-1)}-m^{(j)}})\,O^{(j-1)}_i + e^{S^{(j)}_i-m^{(j)}}V_j,\quad O_i=\mathrm{diag}(\ell^{(T_c)})^{-1}O^{(T_c)}_i,\quad L_i=m+\log\ell$$

## Complexity
Same asymptotics as FA1: O(N^2 d) FLOPs, O(N) extra memory (the logsumexp), p. 7. With a causal mask, skip all-masked blocks (about half), giving 1.7-1.8x over unmasked, and apply the mask only to the diagonal block (p. 6). MQA/GQA are handled by indexing K,V heads implicitly, with dK, dV summed over the shared query heads in the backward pass (p. 7). Decode-time KV-cache bytes per token are unchanged: `2 * H_kv * d_head * bytes` per layer.

## What it buys / what it costs
Buys: roughly 2x over FA1; 50-73% of A100 peak forward, up to 230 TFLOPs/s (p. 10); end-to-end GPT training at up to 225 TFLOPs/s per A100 (72% MFU), 1.3x over FA1 and 2.8x over no flash (Table 1, p. 11); native MQA/GQA support.
Costs: still a hand-tuned CUDA kernel; block sizes {64,128}x{64,128} tuned manually per head dimension (p. 9); no gain at decode with one query token (the sequence-parallel axis disappears; later Flash-Decoding addresses this, not in this paper); GPU-generation specific (the paper targets A100; Hopper features came later).

## When I would pick it
Any exact-softmax attention training or prefill on A100-class GPUs. For a CPU/MPS reproduction it is irrelevant except as the reference algorithm.

## Implementation notes for our PyTorch reproduction
- Port Algorithm 1 literally in PyTorch to unit-test your own tiled kernel: keep `m, l` in fp32, accumulate `O` un-scaled, divide at the end, store `L = m + log(l)`.
- Backward: `P = exp(S - L_i)`, `D = rowsum(dO * O)`, `dS = P * (dP - D)` (Algorithm 2, p. 7).
- Causal: skip tiles where all columns exceed rows; mask only diagonal tiles (p. 6).
- GQA backward must sum dK and dV over the query heads in a group.
- FLOP counting formula for MFU: `6 * seqlen * params + 12 * layers * hidden * seqlen^2` (p. 11), not halved for causal.

## Reported results worth reproducing
- 1.7-3.0x faster than FlashAttention, 3-10x over standard PyTorch attention (p. 9).
- Up to 230 TFLOPs/s (73% of peak) forward on A100 (p. 10).
- Table 1 (p. 11): end-to-end 1.3B/2.7B GPT at 2k and 8k context; up to 225 TFLOPs/s, 2.8x over a no-flash baseline.

## Connections
Builds on FlashAttention (online softmax from Milakov and Gimelshein, Rabe and Staats). Loop ordering and sequence parallelism credited to Phil Tillet's Triton kernel (p. 8). Supports the long-context RoPE-extension papers of mid-2023 (PI, NTK, YaRN) by making 32k-128k training affordable.
