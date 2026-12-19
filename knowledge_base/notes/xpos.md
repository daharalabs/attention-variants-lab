# xPos / LeX Transformer: a length-extrapolatable position encoding

## Citation
Sun, Dong, Patra, Ma, Huang, Benhaim, Chaudhary, Song, Wei. "A Length-Extrapolatable Transformer." arXiv:2212.10554, v1 20 Dec 2022 (arXiv API `<published>`; arXiv comment "9 pages"). The abstract/code name is LeX Transformer; the position scheme is XPOS ("extrapolatable position embedding"). Code in microsoft/torchscale (repo created 2022-11-17). No venue on the arXiv record or PDF first page; a later conference version may exist but is not stated in the files read here, so it is not recorded.

## The problem at that moment
RoPE gave good in-length quality but "can't deal with sequences with exceed length"; ALiBi extrapolated but "sacrifices the general performance" (its ppl was 0.2-0.3 worse than RoPE, p. 3). The authors wanted a principled, quantitative reason for extrapolation failure.

## Mechanism
Plain words: keep RoPE's rotation but add an exponential decay on the rotation magnitude: the query is scaled up by `zeta^n` and the key down by `zeta^-n`, so the dot product carries `zeta^(m-n)`, a decay with distance whose rate depends on the frequency. Fast-rotating (high-frequency) dimensions decay quickly (they oscillate and confuse the attention at long range); slow ones barely decay. Plus: at inference, use blockwise causal attention for longer inputs.
Attention resolution (Eq. 3, p. 3): `R(s) = sum_i e^{s[i]}(e^{s[i]} - e^{s[i+1]}) / (sum_i e^{s[i]})^2`, where `s[n]` is the expected score at distance n.
Encoding (Eq. 6, 9, 10, pp. 3-4), `q, k: [B, H, T, d]`, pairs i = 1..d/2:
$$f_q(q,n)=q\,e^{\xi n+i\theta n},\quad f_k(k,n)=k\,e^{-\xi n-i\theta n},\quad \hat\zeta_i=\frac{i/(d/2)+\gamma}{1+\gamma}\in[0,1],\ \theta_i=10000^{-2i/d}$$
Algorithm 1 (p. 4): `Q = (Q*cos + rot(Q)*sin) * T`, `K = (K*cos + rot(K)*sin) * T^{-1}`, `T_mn = zeta_n^m`.
Blockwise causal attention (BCA, Sec. 3.3, p. 5): if training length is l, split queries into blocks of l/2; each query attends to its own block and the previous block; key and value vectors are reused.

## Complexity
Same O(T^2 d) training and no extra parameters (one elementwise scale). Decode cache per token per layer `2 * H_kv * d_head * bytes`, but with BCA only about the last 1.5 blocks of K,V are kept, bounding the cache. The `zeta^-n` on keys needs care in fp16 (the authors choose gamma so `zeta^n` is representable in fp16 up to n = 8192, p. 4).

## What it buys / what it costs
Buys: perplexity that keeps falling with eval length: trained at 1024 on arXiv, 34.3/27.55/23.31 at 256/512/1024, 21.6 at 2048 and 20.73 at 4096, versus Alibi 24.26 and Roformer 294.45 at 4096 (Table 2, p. 6); higher resolution at 2048 (1.08 vs RoPE 0.08, Table 3, p. 6); better in-length ppl than RoPE (validation 17.54 vs 17.74, Table 4, p. 6).
Costs: one medium model on a Pile subset (p. 5); the extrapolation gain depends on BCA (removing it drops resolution at 2048 from 1.08 to 0.54, Table 3); without rotation ppl is 33.68 (Table 4); gamma is set by hand (p. 4); no LLaMA-scale evidence; the authors say an explicit decay on the attention matrix is "not essential" and a good mask is better (p. 6).

## When I would pick it
Research on extrapolation with a decaying rotary scheme; a good baseline to compare with ALiBi and YaRN in a small-scale from-scratch study.

## Implementation notes for our PyTorch reproduction
- Reference code (microsoft/torchscale `xpos_relative_position.py`, read from GitHub): `scale = (arange(0, d, 2) + 0.4 * d) / (1.4 * d)`, so gamma = 0.4; `scale_base = 512`, the exponent is `position / scale_base`, positions are centered (`min_pos = -(length+offset)//2`), and keys use `downscale=True` (`1/scale`). The paper text states the formula but not the value of gamma.
- Rotation pairs follow `rotate_every_two` (interleaved), as in RoPE.
- Training (p. 5): 1024 hidden, 16 heads, 24 layers, length 1024, lr 3e-4 polynomial decay, batch 512, Adam (0.9, 0.98), eps 1e-6.
- Apply BCA only at inference; training uses vanilla causal attention (p. 5).

## Reported results worth reproducing
- Table 2 (p. 6) ppl at 256/512/1024/2048/4096: Transformer 46.34/36.39/29.94/132.63/1283.79; Alibi 37.66/29.92/24.99/23.14/24.26; Roformer 38.09/30.38/25.52/73.6/294.45; LeX 34.3/27.55/23.31/21.6/20.73.
- Table 3 (p. 6) resolution at 1024/2048: LeX 0.98/1.08; -BCA 0.98/0.54; Alibi 0.81/0.88; Roformer 0.91/0.08.

## Connections
RetNet's retention derives from the xPos form (RetNet p. 3). Compared against ALiBi and RoPE here; mentioned by YaRN as related work on extrapolation. See also PI/NTK/YaRN, which fix pretrained RoPE models instead of changing training.
