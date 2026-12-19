# Multi-head Latent Attention (MLA)

Page numbers below are PDF page numbers of arXiv v5 of 2405.04434.

## Citation
DeepSeek-AI. "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model." arXiv:2405.04434, v1 submitted 2024-05-07 (arXiv API). The public GitHub repo carries `deepseek-v2-tech-report.pdf` and the Wayback Machine captured the repo (2024-05-06T17:03:59Z) and the Hugging Face model page (17:06:05Z) with the report and the MLA description on 2024-05-06, so launch_date is 2024-05-06. The commit that added the PDF is titled "chore: rebase commits" (committer date 2024-05-06T13:24:35Z), so only the day, not the hour, is claimed. Venue: none confirmed.

## The problem at that moment
MHA stores `2 n_h d_h l` cache elements per token; at long context and large batch, decode is bound by cache size. MQA and GQA shrink the cache but the paper says their quality does not match MHA (ablation in App. D.1) (p. 6).

## Mechanism
Plain words: instead of caching per-head K and V, cache one small latent vector per token and rebuild K and V from it with up-projections. Because the up-projection matrices can be folded into the query and output projections at inference, the full K and V are never materialised (p. 7). RoPE breaks that fold (a position-dependent matrix would sit between `W^Q` and `W^UK`), so a small *decoupled* RoPE query/key pair carries position separately (p. 8).

Key equations (p. 7-8), `h_t in R^d`:

- `c_t^KV = W^DKV h_t`, with `W^DKV in R^{d_c x d}` (eq. 9)
- `k_t^C = W^UK c_t^KV`, `v_t^C = W^UV c_t^KV`, with `W^UK, W^UV in R^{d_h n_h x d_c}` (eq. 10-11)
- query side, training-memory only: `c_t^Q = W^DQ h_t`, `q_t^C = W^UQ c_t^Q` (eq. 12-13)
- decoupled RoPE: `q_t^R = RoPE(W^QR c_t^Q)`, `k_t^R = RoPE(W^KR h_t)`, with `k_t^R in R^{d_h^R}` shared across heads (eq. 14-15)
- `q_{t,i} = [q^C_{t,i}; q^R_{t,i}]`, `k_{t,i} = [k^C_{t,i}; k^R_t]`, `o_{t,i} = sum_j softmax_j(q_{t,i}^T k_{j,i} / sqrt(d_h + d_h^R)) v^C_{j,i}` (eq. 16-18)

## Complexity
- Training compute: same quadratic attention as MHA, `O(T^2)` in sequence length T. K and V are decompressed per head, so MLA does not reduce training FLOPs by itself.
- Decode KV cache per token: `(d_c + d_h^R) * l` elements (Table 1, p. 9). The paper equates this to GQA with 2.25 groups.
- For DeepSeek-V2 (d_c = 512, d_h^R = 64, l = 60): (512 + 64) x 60 = 34,560 elements per token, 69,120 bytes in BF16 (my arithmetic). MHA at n_h = 128, d_h = 128 would be 2 x 128 x 128 x 60 = 1,966,080 elements, about 57x more.

## What it buys / what it costs
Buys: an MQA-sized cache with quality at least on par with MHA in the authors' own ablations: in Table 9 (App. D.2, p. 32) MLA scores higher on 7 of 8 benchmark-scale pairs with fewer activated parameters (2.4B vs 2.5B small, 21.5B vs 25.0B large), and lower on one (C-Eval, small MoE: 50.9 vs 51.6); 93.3% KV-cache reduction and 5.76x max generation throughput versus DeepSeek 67B (abstract, p. 1; this is a whole-model comparison, not MLA alone).
Costs: extra projections and an extra RMSNorm on latents; decoupled RoPE complexity; the absorbed-weights inference path needs custom kernels; the quality claim comes from the authors' own ablations.

## When I would pick it
When decode is memory-bound, batch and context are large, and you want to keep MHA-level quality instead of accepting GQA's loss.

## Implementation notes for our PyTorch reproduction
- DeepSeek-V2 hyper-parameters (p. 12): 60 layers, hidden 5120, `n_h = 128`, `d_h = 128`, `d_c = 512` (= 4 d_h), `d_c' = 1536`, `d_h^R = 64` (= d_h/2).
- Extra RMSNorm after the compressed latents, plus scaling factors at the width bottlenecks (p. 12).
- Context extension used YaRN applied only to the decoupled key `k^R`: scale s = 40, alpha = 1, beta = 32, target 160K, and a length factor `sqrt(t) = 0.0707 ln s + 1` (p. 13). Trained 1000 extra steps at 32K, batch 576.
- Inference: absorb `W^UK` into the query path and `W^UV` into `W^O`; cache only `c^KV` and `k^R`.

## Reported results worth reproducing
- KV cache -93.3%, throughput 5.76x, training cost -42.5% versus DeepSeek 67B (p. 1).
- MLA vs MHA vs GQA vs MQA ablations at 7B dense and MoE scale: Tables 8 and 9 (App. D, p. 32).

## Connections
Successor use: DSA is instantiated on MLA's MQA mode (see `dsa`); Kimi Linear uses MLA for its global layers (see `kimi-linear`). Related baselines: MQA, GQA (2019-2023 notes).
