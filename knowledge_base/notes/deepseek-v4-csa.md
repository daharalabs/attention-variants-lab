# DeepSeek-V4: Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA)

Page numbers are PDF pages of arXiv 2606.19348 v1.

## Citation
DeepSeek-AI (319 authors). "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence." arXiv:2606.19348. Dates, all from primary sources: HF `deepseek-ai/DeepSeek-V4-Flash` initial commit 2026-04-22T06:04Z and "Release DeepSeek-V4" commit 2026-04-24T02:24Z; DeepSeek API news item "DeepSeek-V4 Preview Release" dated 2026/04/24; arXiv page "Submitted Sun, 26 Apr 2026 14:49:33 UTC" (API `published` 2026-04-26T14:49:33Z). Launch date used: 2026-04-24. **Anomaly:** the identifier `2606.19348` has a June 2026 prefix while the arXiv-stated submission date is April 2026; the HF model card links to the same ID. I could not explain this from the arXiv pages; treat the arXiv ID as unusual and cite by title and date. Venue: none.

## The problem at that moment
DeepSeek-V3.2 (DSA) cut core-attention compute but still stored one KV entry per token and scored every earlier token in the indexer. For million-token contexts the KV cache and the quadratic indexer dominate (p. 9).

## Mechanism
Plain words: CSA first compresses every `m` tokens' KV into one entry (two overlapping streams, softmax-weighted with learned positional biases), then runs DSA-style top-k selection over the compressed entries with a lightning indexer, adds a small sliding window of uncompressed recent tokens, and attends in shared-KV MQA fashion. HCA compresses much harder (`m' >> m`) and skips sparse selection. The layers interleave CSA and HCA (p. 9).

CSA, with hidden states `H in R^{n x d}` and head dim `c`:

- Two KV streams and weights: `C^a = H W^{aKV}`, `C^b = H W^{bKV}`, `Z^a = H W^{aZ}`, `Z^b = H W^{bZ}`, all `n x c` (eq. 9-10, p. 10)
- Compressed entry (eq. 11-12): `[S^a_{mi:m(i+1)-1}; S^b_{m(i-1):mi-1}] = Softmax_row([Z^a + B^a; Z^b + B^b])`, `C^Comp_i = sum_j S^a_j (.) C^a_j + sum_j S^b_j (.) C^b_j`, with learnable positional biases `B^a, B^b in R^{m x c}`. Each compressed entry mixes `2m` raw entries but the two windows overlap, so the sequence shrinks by `1/m`. Result `C^Comp in R^{(n/m) x c}`.
- Lightning indexer on compressed keys (eq. 13-16): compressed indexer keys `K^IComp in R^{(n/m) x c_I}`; low-rank indexer queries `c^Q_t = h_t W^DQ`, `q^I_t = c^Q_t W^IUQ` (`n_h^I` heads); weights `w^I_t = h_t W_w`; `I_{t,s} = sum_{h=1}^{n_h^I} w^I_{t,h} ReLU(q^I_{t,h} . K^IComp_s)` for blocks `s < floor(t/m)`.
- Select `C^SprsComp_t = { C^Comp_s | I_{t,s} in Top-k(I_{t,:}) }` (eq. 17).
- Shared-KV MQA: `q_t = c^Q_t W^UQ` (the latent query is shared with the indexer), `o_{t,i} = CoreAttn(query q_{t,i}, key = value = C^SprsComp_t)` (eq. 18-19, p. 11); grouped output projection (`g` groups, intermediate `d_g`) to cut the cost of the large `c n_h` output.
- HCA (eq. 20-26, p. 11-12): same without overlap and without a top-k selector; one entry per `m'` tokens; MQA over all compressed entries.
- Extras (p. 12-13): RMSNorm on each query head and the single KV head before core attention; partial RoPE on the last 64 dims of queries and KV entries, plus an inverse-position RoPE on the attention output so outputs carry relative position; an additional sliding-window branch of `n_win` uncompressed recent entries; learned attention-sink logits `s_{h,i,j} = exp(z_{h,i,j}) / (sum_k exp(z_{h,i,k}) + exp(z'_h))` (eq. 27).

## Complexity
- Per query, core attention reads `top-k` compressed entries (CSA) or `n/m'` entries (HCA) plus `n_win` window entries; the indexer scores `n/m` entries instead of `n`.
- KV cache per token per layer, elements (my arithmetic, `c = 512`): CSA `c/m = 128` plus indexer keys `c_I/m = 32`; HCA `c/m' = 4`; plus a fixed `n_win` window. Entries are stored in mixed precision: BF16 for the RoPE dimensions and FP8 for the rest, "nearly half" the bytes of pure BF16 (p. 13).
- Paper's own numbers (p. 1, 5, 13): at 1M context, DeepSeek-V4-Pro needs 27% of the single-token FLOPs and 10% of the KV cache of DeepSeek-V3.2; Flash needs 10% of FLOPs and 7% of cache; KV cache is about 2% of a BF16 GQA8 (head dim 128) baseline.

## What it buys / what it costs
Buys: makes one-million-token contexts routine; per-layer cache and FLOPs fall by large factors versus V3.2; indexer in FP4 gives further speed (p. 13).
Costs: much more machinery than DSA (compressor, indexer, window, sinks, grouped projection, custom cache layout per request with `lcm(m, m')` block granularity, Fig. 6, p. 22); compression loses token-level detail; selection can miss relevant blocks; quality evidence is from DeepSeek's own large runs.

## When I would pick it
Only when you serve contexts of 128K to 1M tokens at scale and have kernel engineering capacity; at 8K-32K, plain GQA or MLA is simpler.

## Implementation notes for our PyTorch reproduction
- DeepSeek-V4-Flash (p. 24): 43 layers, `d = 4096`; first two layers pure sliding-window; then interleaved CSA and HCA. CSA `m = 4`, `n_h^I = 64`, `c_I = 128`, attention top-k = 512. HCA `m' = 128`. For both: `n_h = 64`, head dim `c = 512`, query compression `d_c = 1024`, `g = 8` output groups, `d_g = 1024`, `n_win = 128`. MoE 1 shared + 256 routed experts, 6 active; MTP depth 1; 284B total parameters.
- DeepSeek-V4-Pro (p. 25): 61 layers, `d = 7168`; first two layers HCA; top-k = 1024; `n_h = 128`, `d_c = 1536`, `g = 16`; the rest as Flash; 384 routed experts.
- "A smaller attention top-k is chosen in V4 than in V3.2" (V3.2 used 2,048) (p. 13).
- Reference implementation: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference (p. 9 footnote).

## Reported results worth reproducing
- Fig. 1 (p. 1, 5): single-token FLOPs and KV cache vs V3.2 at up to 1M tokens (27% / 10% for Pro; 10% / 7% for Flash).
- p. 13: about 2% of BF16 GQA8 cache at 1M.

## Connections
Combines DSA's indexer (`dsa`) with NSA-style compression (`nsa`); MLA lineage (`mla`); reuses the learned-sink logits seen in `gpt-oss` and `mimo-v2-flash`. The course's `lightninglm-v4` also mixes a linear-state layer with learnable top-k sparse attention but is a different, much smaller model.
