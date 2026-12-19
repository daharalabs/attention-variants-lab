# FlashAttention-3

Added by the KB. Page numbers are PDF pages of arXiv v2 (2407.08608). This is a kernel, not a new attention function: the output is exact softmax attention.

## Citation
Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao. "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision." arXiv:2407.08608, v1 2024-07-11. Venue: none confirmed in the PDF or API.

## The problem at that moment
FlashAttention-2 reached only 35% of peak throughput on the H100 because it did not use Hopper features: asynchronous Tensor Cores / TMA and FP8 (abstract, p. 1).

## Mechanism
Plain words: same tiled, IO-aware exact attention, rescheduled for Hopper through three techniques (p. 1):

1. **Producer-consumer asynchrony** with warp specialisation: some warps move data through TMA while others run Tensor Core matmuls.
2. **Overlapping block-wise matmul and softmax**: while one block's softmax runs on the special function unit, the next block's GEMM runs on Tensor Cores (a 2-stage WGMMA-softmax pipeline).
3. **FP8 with block quantisation and incoherent processing** (random orthogonal rotation of Q and K to spread outliers) to cut quantisation error.

## Complexity
Same FLOPs as FlashAttention-2 (exact attention, `O(T^2 d)`), memory `O(T)` activations; no change to KV-cache size. The gain is hardware utilisation.

## What it buys / what it costs
Buys: 1.5-2.0x faster than FlashAttention-2 on H100 in FP16, up to 740 TFLOPs/s (75% utilisation), and close to 1.2 PFLOPs/s in FP8, with 2.6x lower numerical error than a baseline FP8 attention (p. 1). Ablation: the 2-stage pipelining lifts non-causal FP16 from 570 to 661 TFLOPs/s (p. 8).
Costs: Hopper-specific (H100/H800); heavy CUTLASS/TMA engineering; FP8 path needs the incoherent-processing step.

## When I would pick it
Any exact-attention training or prefill on H100; irrelevant on Apple Silicon or older GPUs, where FlashAttention-2 or PyTorch SDPA is the right tool.

## Implementation notes for our PyTorch reproduction
In PyTorch use `scaled_dot_product_attention` (which dispatches to FlashAttention kernels where available); reproducing FA3's schedule is a CUDA task, not a PyTorch-level one. For a reproduction of the algorithm only, tile Q, K, V and keep online-softmax running max and sum, as in FlashAttention.

## Reported results worth reproducing
Throughput curves versus FA2/cuDNN/Triton for head dims 64-256, causal and non-causal, FP16 and FP8 (Section 4, p. 8-10); ablation (Section 4.2, p. 8).

## Connections
Successor of FlashAttention and FlashAttention-2 (2021-2023 notes). Sparse methods (`nsa`, `moba`, `dsa`) need their own kernels in the same spirit; `deepseek-v4-csa` runs its indexer in FP4.
