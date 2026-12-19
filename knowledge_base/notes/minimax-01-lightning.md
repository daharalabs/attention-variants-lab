# MiniMax-01 and hybrid lightning attention

Page numbers are PDF pages of arXiv v1 (2501.08313).

## Citation
MiniMax (authors listed alphabetically; 90 authors in the arXiv API). "MiniMax-01: Scaling Foundation Models with Lightning Attention." arXiv:2501.08313, v1 2025-01-14. The GitHub repo `MiniMax-AI/MiniMax-01` has its first commit, containing `MiniMax-01.pdf`, on 2025-01-14T15:45Z. Venue: none (technical report). Lightning attention itself comes from Qin et al. 2024 (cited on p. 7); this report scales it inside a hybrid MoE.

## The problem at that moment
Softmax attention is quadratic in context; pure linear attention is fast but, the authors find, poor at retrieval: "lightning attention ... comparable ... with the exception of NIAH", so it is "unsuitable for LLMs" on its own (p. 10-11). Existing open LLMs had not adopted linear attention (p. 6).

## Mechanism
Plain words: most layers use linear attention computed with a tiling trick that avoids the slow causal `cumsum`: inside a block use the quadratic "left product", across blocks use the linear "right product" with a running `KV` state. One layer in eight is ordinary softmax attention (with GQA and partial RoPE) to restore retrieval (p. 4).

Key equations (p. 6-7), `Q, K, V in R^{n x d}`:

- Linear attention (right product): `O = Norm(Q (K^T V))`, recurrence `kv_t = kv_{t-1} + k_t v_t^T`, `o_t^T = q_t^T kv_t` (eq. 3, 5)
- Causal left product: `O = [(Q K^T) (.) M] V`, `M_ts = 1 if t >= s` (eq. 4)
- Blocked form: `O_1 = Q_1 KV_0 + [(Q_1 K_1^T) (.) M] V_1` (inter-block + intra-block, eq. 7); `KV_t = KV_{t-1} + K_t^T V_t` (eq. 9)
- Layer pattern: one softmax-attention transformer block after every 7 TransNormer (lightning) blocks, 80 layers total, so 70 lightning + 10 softmax.

## Complexity
- Lightning attention training: `O(n d^2 + n B d)` with block size `B` (p. 7); the kernel pads sequences to a multiple of 256 (p. 19).
- Decode state: constant `d x d` per lightning head; KV cache only for the 10 softmax layers. With GQA group size 8, 64 heads of dim 128 gives 8 KV heads: per softmax layer per token `2 * 8 * 128 = 2,048` elements (my arithmetic), so about `10 * 2,048 = 20,480` elements per token across the model, independent of the 70 linear layers.

## What it buys / what it costs
Buys: 456B-parameter MoE (45.9B active) with 1M-token training context, extrapolating to 4M at inference (p. 1); Table 3 (p. 11) at 1B scale: hybrid-lightning NIAH 95.7 versus hybrid-cosformer2 43.6 and hybrid-hgrn2 91.8, throughput 33.4K tokens per GPU-second.
Costs: pure lightning fails retrieval, so the softmax layers are mandatory; complex IO-aware kernels; the 7:1 ratio is chosen empirically; and a hybrid still carries a (small) growing KV cache.

## When I would pick it
When you need million-token serving on limited memory and can invest in custom kernels, and you accept a retrieval-critical softmax layer every 8th block.

## Implementation notes for our PyTorch reproduction
- Block layout (Fig. 3, p. 4): lightning attention with Q, K, V passed through SiLU and an extra sigmoid gate G; RMSNorm; MoE FFN with a global router, top-2 of 32 experts, expert FFN width 9216, hidden size 6144, DeepNorm.
- Softmax layers: 64 heads, head dim 128, GQA group size 8, RoPE on half the head dimension, base 10,000 (p. 4); the RoPE base frequency is 10M in post-training (p. 28) and is changed per stage during long-context extension (Table 6, p. 25).
- Training: AdamW (0.9, 0.95), weight decay 0.1; batch size ramped to 128M tokens (p. 24).
- Hybrid-window ablation: replacing sliding-window attention with full softmax every 8 layers; windows 256/512/1024 all worse than hybrid-lightning on NIAH (p. 11).

## Reported results worth reproducing
- Table 3 (p. 11): 1B hybrid models; 3B rows: hybrid-lightning CSR 55.16, NIAH 98.0, SCROLLS 14.7.
- Scaling-law Table 2 (p. 9) and Figure 7 (p. 10): hybrid-lightning matches or beats softmax on retrieval and extrapolation.
- Speed comparison versus softmax, HGRN2 and Mamba2 (Figure 8, p. 10-11).

## Connections
Direct ancestors of the 7:1 and 3:1 hybrid recipes: `qwen3-next` (3:1), `kimi-linear` (3:1), `lightninglm-v4` (3:1 DeltaNet:sparse). Contrasts with `griffin`, which hybridises recurrence with local attention.
