# Native Sparse Attention (NSA)

Page numbers are PDF pages of arXiv v2 (2502.11089).

## Citation
Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, et al. (15 authors). "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention." arXiv:2502.11089, v1 2025-02-16. Venue: ACL 2025, Best Paper (ACL Anthology 2025.acl-long.1126; ACL 2025 awards page).

## The problem at that moment
Sparse-attention schemes mostly accelerated inference only, were applied after training, and used token-granular or non-contiguous reads that do not fit FlashAttention-style kernels, so training saw no speedup and the model never learned the sparse pattern (p. 4-5). NSA asks for sparsity that is trained from the start and aligned with GPU blocks.

## Mechanism
Plain words: for each query, build three small key/value sets and attend to each: (1) compressed block summaries (coarse global view), (2) the top-n raw blocks picked using the compression scores (fine detail), (3) a sliding window (local). Mix the three outputs with learned sigmoid gates (p. 6).

Equations (p. 6-8), for query `q_t`, branch `c in {cmp, slc, win}`:

- `o*_t = sum_{c} g_t^c Attn(q_t, K~_t^c, V~_t^c)`, `g_t^c in [0,1]` from an MLP plus sigmoid on the input features (eq. 5)
- Compression: blocks of length `l` with stride `d < l`; `K~_t^cmp = { phi(k_{id+1 : id+l}) }`, `phi` a learnable MLP with intra-block position encoding
- Importance: `p_t^cmp = softmax(q_t^T K~_t^cmp)`; for different block sizes, selection scores are aggregated from compression scores (p. 7); with GQA the scores are summed over heads in the group so a group shares the selected blocks
- Selection: `I_t = { i | rank(p_t^slc[i]) <= n }`, `K~_t^slc = Cat{ k_{il'+1 : (i+1)l'} | i in I_t }` (eq. 11-12, p. 8)
- Window branch: last `w` tokens, separate keys and values so the branches do not shortcut each other

## Complexity
- Per-query tokens attended: roughly `(t - l)/d` compressed + `n l'` selected + `w` window. At 64K context with the paper's settings this is 5,632 equivalent tokens (Table 4, p. 14) versus 65,536 for full attention.
- Decode memory access: 11.6x lower at 64K (Table 4, p. 14). Training: up to 9.0x forward and 6.0x backward speedup at 64K (p. 13).
- KV cache storage: still stores all K and V (plus compressed keys); the gain is memory traffic, not cache size.

## What it buys / what it costs
Buys: trainable sparsity with a Triton kernel that loads queries per GQA group and contiguous key blocks (Fig. 3, p. 9); at 27B-total/3B-active it matches or beats full attention on general, long-context and reasoning benchmarks (Tables 1-3, p. 10-13), and pretraining loss is lower (Fig. 4).
Costs: three branches and gates, a compression MLP, a custom kernel; the selection is query-group-shared; results are from one 27B MoE with 260B training tokens.

## When I would pick it
When you train from scratch for long context (32K-128K+) and want both training and decode speedups without a separate indexer network.

## Implementation notes for our PyTorch reproduction
- Backbone (p. 9): 27B total / 3B active, 30 layers, hidden 2560, GQA with 4 groups and 64 heads, `d_q = d_k = 192`, `d_v = 128`, DeepSeekMoE with 72 routed + 2 shared experts, top-6, first layer an MLP.
- NSA hyper-parameters (p. 10): compression block length `l = 32`, stride `d = 16`, selection block size `l' = 64`, selected blocks `n = 16` (including 1 initial block and 2 local blocks), sliding window `w = 512`. Efficiency analysis uses the same values (p. 13).
- Pretraining on 260B tokens (p. 3).
- Kernel: group-wise loading, inner loop over selected contiguous blocks, query/output loops on Triton grid (p. 9).

## Reported results worth reproducing
- Table 1 (p. 10): general benchmark averages Full Attn vs NSA, on 27B.
- Table 2 (p. 11): LongBench; NSA best average among sparse baselines.
- Table 3 (p. 13): AIME after SFT, NSA-R above Full-Attention-R.
- Table 4 (p. 14): decode memory access, 8K to 64K.

## Connections
Precursor of DeepSeek Sparse Attention (`dsa`) and of the compression-plus-selection design in `deepseek-v4-csa`; DSA adopts NSA's requirement that KV entries be shared across query heads (cited on its p. 2). Contrasts with `moba` (parameter-free block routing).
