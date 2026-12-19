# ALiBi: Attention with Linear Biases

## Citation
Press, Smith, Lewis. "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation." arXiv:2108.12409, v1 27 Aug 2021 (arXiv API `<published>`). ICLR 2022 (first page of the PDF). Code repo github.com/ofirpress/attention_with_linear_biases was created 2021-08-24 (GitHub API), three days before the arXiv v1.

## The problem at that moment
Training on long sequences is expensive, so models are trained at length L but used at L_valid > L. Sinusoidal embeddings "technically should" extrapolate but in practice stop improving about 20-50 tokens past L and then degrade (p. 3). RoPE helped a bit; the T5 relative bias extrapolated best but trained at least 2x slower (p. 4).

## Mechanism
Plain words: remove position embeddings entirely. After the q.k dot product, subtract a penalty proportional to the distance between query and key, with a different fixed slope per head. Nearby tokens are penalised less than far ones, a built-in recency bias; steep heads look locally, shallow heads see far.
For query i in a causal head with `q_i: [d]`, `K: [i, d]` (p. 5):
$$\mathrm{softmax}\big(q_i K^\top + m \cdot [-(i-1), \dots, -2, -1, 0]\big)$$
`m` is a head-specific scalar, fixed, not learned. The bias is not multiplied by 1/sqrt(d_k) (footnote 10, p. 5). Added to q.k scores at every layer; nothing added to values or embeddings.
Slopes for n heads: geometric sequence starting at `2^(-8/n)` with ratio `2^(-8/n)`; for 8 heads: 1/2, 1/4, ..., 1/256 (p. 5).

## Complexity
Training compute O(T^2 d) as usual; no extra FLOPs. The bias tensor is `[H, T, T]` (up to 100 MB extra in their runs, p. 6), but it can be materialised per tile inside a fused kernel. Decode cache unchanged: `2 * H_kv * d_head * bytes` per token per layer; no position state to store.

## What it buys / what it costs
Buys: extrapolation to roughly 2x the training length with almost no loss, usable up to ~10k tokens in their tests (p. 2); training on L=1024 then testing at 2048 matches a sinusoidal L=2048 model at 11% less memory and 11% faster (abstract, p. 1); zero parameters; speed within 1% of sinusoidal (Fig. 2, p. 3).
Costs: a hard recency prior hurts tasks that need long-range exact retrieval from far back (a limit of the design, not a tested result in the paper); "performance peaks at around two times" the training length, so it is not unbounded extrapolation (p. 2); the additive `[H, T, T]` bias needs kernel support to stay memory-efficient at long T.

## When I would pick it
A small or medium model trained at short length where you want cheap extrapolation to ~2-4x with no fine-tuning, and you do not need RoPE-compatible checkpoints.

## Implementation notes for our PyTorch reproduction
- Slopes: `2 ** (-8 * (h + 1) / n)` for h = 0..n-1 when n is a power of two (matches the paper's description). The paper (p. 5) states the rule for any n (start and ratio `2 ** (-8 / n)`), but the released `get_slopes` builds a different schedule when n is not a power of two (the closest power of two, then every second slope of the sequence for twice that many heads), so for such n the released slopes are not the paper's formula. The reference implementation in this repo follows the released code and pins the difference in a test.
- Bias for a causal head is `-slope * (i - j)` for j <= i; build by adding to the causal mask.
- Do not scale the bias by 1/sqrt(d).
- Slopes were fixed; trainable slopes gave worse extrapolation and cost 3% speed (footnote 11, p. 5).
- WikiText-103 base model (Baevski & Auli): 16 layers, d=1024, 8 heads, FFN 4096, 205 epochs (p. 3).

## Reported results worth reproducing
- WikiText-103 val ppl: L=3072 sinusoidal 18.67 (+/- 0.24) vs ALiBi 17.60 at L_valid=3072 (p. 6).
- ALiBi trained at L=512 gets 19.73 at 512 and 18.40 at 3072, beating the sinusoidal L=3072 model (p. 7).
- 1.3B model, L=1024 trained, L_valid=2048 matches sinusoidal L=2048 with 11% less memory, 11% faster (p. 1).
- Speed: within 1% of sinusoidal in training and 3% in inference (Fig. 2, p. 3).

## Connections
Compared head-to-head with sinusoidal, RoPE and the T5 bias (pp. 3-4). Adopted later by BLOOM and MPT (outside this paper). Later context-extension work (PI, NTK, YaRN) went the RoPE route; "DroPE" revisits dropping positional signals. Related: xPos (decaying RoPE), Kerple/FIRE-style learned biases.
