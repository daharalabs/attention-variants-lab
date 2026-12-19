# BigBird: random + sliding-window + global attention

## Citation
- **Title:** Big Bird: Transformers for Longer Sequences
- **Authors:** Manzil Zaheer, Guru Guruganesh, Avinava Dubey, Joshua Ainslie, Chris Alberti, Santiago Ontanon, Philip Pham, Anirudh Ravula, Qifan Wang, Li Yang, Amr Ahmed (arXiv lists 11 authors; first author Zaheer)
- **arXiv:** [2007.14062](https://arxiv.org/abs/2007.14062), v1 submitted 2020-07-28 (cached PDF is v2, 8 Jan 2021)
- **Venue:** NeurIPS 2020 (34th Conference, Vancouver; first page and arXiv journal ref)

## The problem at that moment
Full attention's quadratic memory limits BERT-like models to roughly 512 tokens (p. 2). Sparse alternatives such as Longformer and ETC worked empirically but lacked theory showing they keep the expressive power of full attention (p. 2).

## Mechanism
Plain words: a fixed sparse graph over tokens with three ingredients. (1) Each query attends to `r` **random** keys, giving short paths between any pair (random graphs behave like expanders, p. 3). (2) Each query attends to `w/2` neighbours on each side, giving locality and clustering (small-world argument, p. 4). (3) `g` **global** tokens attend to and are attended by everything. Two variants: BigBird-ITC makes existing tokens global; BigBird-ETC adds extra global tokens such as CLS (p. 4).

Attention is the usual `softmax(QKᵀ/√d)V` restricted to the neighbourhood `N(i)` in the directed graph: `ATTN_D(X)_i = x_i + Σ_h σ(Q_h(x_i) K_h(X_{N(i)})ᵀ) · V_h(X_{N(i)})` (Sec. 2, p. 3). Shapes: queries `[B, H, n/b, b, d]`, keys gathered per block: `(w + r + g)` key blocks of size `b` for each query block. In practice everything is **blockified**: queries and keys are packed into blocks of size `b` and random/window/global patterns are defined on blocks (App. D, Fig. 3).

## Complexity
O(n) inner products (p. 2): `n·(w + r + g)·b`-style cost per layer with `w, r, g` constants. The blocked implementation does a block-diagonal matmul, a rolled key tensor for the window, and gathers for random blocks (App. D). Decode KV cache: not designed for generation (the encoder-decoder uses sparse attention on the encoder only, p. 9); an autoregressive version would still cache all keys for the global/random links, `2·L·H·d_k·bytes` per token.

## What it buys / what it costs
- Buys: linear cost; proved to be a **universal approximator** of sequence functions and, in encoder-decoder form, **Turing complete** under standard assumptions (pp. 2, 4); 8x longer sequences on similar hardware (p. 1); state of the art on several QA and summarisation sets at submission (Table 3 caption).
- Costs: "no free lunch": a natural task (finding the furthest vector for each of n unit vectors) is solved by one full-attention layer but needs `Ω̃(n^{1−o(1)})` layers for any sparse graph with `Õ(n)` edges, under the Orthogonal Vectors Conjecture (Sec. 3.4, p. 6); random gather is awkward on accelerators; global tokens and random pattern add hyperparameters.

## When I would pick it
For long-document encoders (QA, summarisation, genomics) where proven coverage and a blockified kernel are available; if the task is mostly local, Longformer is simpler.

## Implementation notes for our PyTorch reproduction
- Use **block sparsity**: block size `b` (query/key blocks), window `w` in blocks (query block j attends key blocks `j − (w−1)/2 … j + (w−1)/2`), `r` random key blocks per query block, `g` global blocks (App. D, Fig. 3).
- Window via a "rolled key-block tensor": make `w` copies of the key blocks and roll each by `j` blocks (Fig. 5). Random blocks via gather.
- Pretraining warm-started from the public RoBERTa checkpoint, sequence length 4096, MLM; memory-efficient on 16 GB chips with batch 32-64 (p. 6).
- Building-block ablation at length 512 (Table 1, p. 4): BERT-base MLM 64.2 / SQuAD 88.5 / MNLI 83.4; random only 60.1 / 83.0 / 80.2; window only 58.3 / 76.4 / 73.1; R + W 62.7 / 85.1 / 80.5. Adding global tokens recovers the rest.
- Global mask must be symmetric (rows and columns), unlike plain sliding window.

## Reported results worth reproducing
Table 1 above; QA test leaderboard (Table 3, p. 7), BigBird-ETC vs Longformer: HotpotQA answer F1 81.2 vs 81.2, supporting-fact F1 89.1 vs 88.3, joint F1 73.6 vs 73.2; TriviaQA full 84.5 vs 77.3 and verified 92.4 vs 85.3; WikiHop accuracy 82.3 vs 81.9; BigBird-ETC Natural Questions long answer 77.8, short answer 57.9. The caption states new state of the art on Natural Questions long answer, TriviaQA and WikiHop. Summarisation tables (arXiv, PubMed, BigPatent) are in Sec. 4.

## Connections
- Built on: ETC (global tokens, Ainslie et al. 2020) and Longformer; cites Reformer and Sparse Transformer for the sparsity lineage (pp. 3, 5).
- Fixed from them: adds random links plus a theory (universality, Turing completeness).
- Later: simpler window-only decoders (Mistral) with sink tokens echo the "global token" role; FlashAttention-compatible block patterns.
