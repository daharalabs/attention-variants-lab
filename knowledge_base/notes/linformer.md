# Linformer: low-rank projection of keys and values along the sequence axis

## Citation
- **Title:** Linformer: Self-Attention with Linear Complexity
- **Authors:** Sinong Wang, Belinda Z. Li, Madian Khabsa, Han Fang, Hao Ma (Facebook AI)
- **arXiv:** [2006.04768](https://arxiv.org/abs/2006.04768), v1 submitted 2020-06-08
- **Venue:** none stated (arXiv only)

## The problem at that moment
Pretrained Transformers grew from 340M (BERT-large) to 175B (GPT-3) parameters, and self-attention costs O(n²) time and memory. Existing remedies each had a cost: distillation does not speed training and loses about 2.5% (p. 3); sparse attention gave "2% drop with 20% speed up" (p. 3); LSH has a large constant (128²) and only wins for very long inputs (p. 3).

## Mechanism
Plain words: the n×n attention matrix `P` is approximately low-rank (measured on RoBERTa; the spectrum is long-tailed, more so in higher layers, Fig. 1, p. 4). So compress the **sequence** dimension of keys and values from `n` to a fixed `k` with learned linear maps `E_i, F_i ∈ R^{n×k}`, then run ordinary softmax attention against those `k` compressed positions. The paper proves (JL lemma) that `k = O(d/ε²)` approximates full attention within ε independent of n (Theorem 2, p. 5).

$$\mathrm{head}_i=\mathrm{softmax}\!\left(\frac{QW_i^Q\,(E_iKW_i^K)^\top}{\sqrt{d_k}}\right)\,(F_iVW_i^V)$$

Shapes: `K W^K [B, n, d_k]`, `E_i [k, n]` applied on the length axis giving `[B, k, d_k]`; scores `P̄ [B, H, n, k]`; output `[B, H, n, d_k]`. Variants (p. 6): headwise sharing of `E, F`; key-value sharing (`E = F`); layerwise sharing (one matrix for the whole model); non-uniform `k` per layer; pooling or strided convolution in place of the linear projection.

## Complexity
Time and memory `O(n·k)` per layer, linear in n for fixed k (Table 1, p. 2). Parameters: up to `2·n·k` per head or `n·k` in total with layerwise sharing. Decode KV cache: for a fixed-length encoder the compressed K, V are `k × d_k` per head (independent of n). The paper does not address causal decoding (it never mentions masks); because `E_i` mixes all positions, I would not expect it to support autoregressive use without extra work (my inference, not a claim in the paper).

## What it buys / what it costs
- Buys: O(n) with accuracy "on par" with a standard Transformer at `k = 128` for n = 512 and `k = 256` for n = 1024 (p. 6); speed roughly flat with n (Fig. 2).
- Costs: `E, F` have a **fixed length n**, so the model cannot take sequences longer than it was built for or handle variable-length padding gracefully; the low-rank premise was measured only on pretrained encoders (p. 3); it is an approximation with no exact-attention fallback; causal use unaddressed.

## When I would pick it
Fixed-length bidirectional encoders where n is large and constant; not for variable-length or autoregressive models.

## Implementation notes for our PyTorch reproduction
- `E_i`, `F_i` are learned `[n, k]` matrices; initialise them (the theory uses Gaussian `N(0, 1/k)` entries, p. 5).
- Use layerwise sharing first: a single matrix almost matches the unshared model (Fig. 3c, p. 6).
- Pretraining: RoBERTa-style MLM on BookCorpus + Wikipedia (3,300M words), 64 V100s, 250K updates (p. 6).
- Padding: either pad to n or mask before projection; the paper does not specify.
- Keep `1/√d_k` scaling and the standard softmax on the `k` compressed columns.

## Reported results worth reproducing
Dev-set results (Table 2, p. 7), SST-2 / IMDB / QNLI / QQP / avg: RoBERTa-base 93.1 / 94.1 / 90.9 / 90.9 / 92.25; Linformer k = 128: 92.4 / 94.0 / 90.4 / 90.2 / 91.75; Linformer k = 256, shared kv, layerwise (n = 512): average 92.30; at n = 1024, k = 256 layerwise average 92.18. Distilled BERT average 90.45.

## Connections
- Fixed from Sparse Transformer/Reformer: no hand-designed or hashed patterns, keeps dense attention over a compressed memory.
- Related: Performer (random features, no fixed n), Linear Attention (kernel trick, causal-friendly). Later work found that fixed-length projection limits flexibility, which pushed the field towards kernel or recurrent linear forms.
