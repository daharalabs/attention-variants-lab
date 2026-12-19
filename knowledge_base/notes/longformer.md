# Longformer: sliding-window attention plus global tokens

## Citation
- **Title:** Longformer: The Long-Document Transformer
- **Authors:** Iz Beltagy, Matthew E. Peters, Arman Cohan (Allen Institute for AI)
- **arXiv:** [2004.05150](https://arxiv.org/abs/2004.05150), v1 submitted 2020-04-10 (cached PDF is v2, 2 Dec 2020, which added the Longformer-Encoder-Decoder)
- **Venue:** none stated in the arXiv entry or PDF

## The problem at that moment
BERT-style models cap input at 512 tokens because self-attention is O(n²). Workarounds (truncation, chunking, retrieve-then-read) lose information or cascade errors (p. 3). Earlier efficient attentions were evaluated on language modelling or translation but not pretrain-then-finetune on long-document tasks (p. 2-3).

## Mechanism
Plain words: let each token attend only to a fixed window of `w` neighbours (`w/2` each side). Stacked layers widen the receptive field to `ℓ × w`. Optionally "dilate" the window with gaps of size `d` in some heads to reach `ℓ × d × w`. Add **global attention** on a few task-chosen tokens ([CLS], question tokens): those tokens attend to every token and every token attends to them, symmetrically, so the pattern stays O(n) (p. 3-4). Two sets of projections are used: `Q_s, K_s, V_s` for the sliding window and `Q_g, K_g, V_g` for global tokens, the latter initialised to equal the former (p. 4).

$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V\ \text{restricted to}\ \{(i,j):|i-j|\le w/2\}\cup\{i\in G\ \text{or}\ j\in G\}$$

Shapes: banded scores `[B, H, n, w+1]` instead of `[B, H, n, n]`; global rows/columns `[B, H, |G|, n]`. Implementation needs a banded matrix multiplication not available in PyTorch/TensorFlow; three versions exist (loop, chunks, custom TVM CUDA kernel) (p. 4).

## Complexity
Training compute and memory O(n·w) plus O(n·|G|), linear in n for fixed window and a small global set (p. 3-4). Decode KV cache for an autoregressive variant: each layer only needs the last `w` keys and values, i.e. `2·L·H·d_k·w·bytes` per sequence rather than per token times n (my derivation; the paper's causal use is only for character LM).

## What it buys / what it costs
- Buys: linear cost; drop-in for any pretrained transformer (no architecture change, p. 10); 4,096-token pretrained model; state-of-the-art WikiHop and TriviaQA at submission.
- Costs: the window cannot see far tokens without depth; global tokens must be hand-chosen per task; needs a custom banded-matmul kernel (the paper says plain PyTorch lacks one); training needs a staged window schedule because "the model needs a large number of gradient updates to learn the local context first" (p. 5).

## When I would pick it
Long-document encoders or LMs where most dependencies are local and a few anchor tokens (question, CLS) need global reach.

## Implementation notes for our PyTorch reproduction
- Autoregressive LM: window grows with depth (small in lower layers, larger above), no dilation in lower layers, small dilation on 2 heads in upper layers (p. 5).
- Staged training: 5 phases, sequence length starting at 2,048 and ending at 23,040, doubling window and length each phase while halving the learning rate (p. 5).
- Pretraining continues from RoBERTa: positions extended from 512 to 4,096 by **copying** the 512 learned position embeddings repeatedly; this preserves local structure (p. 6). Base/large trained 65K updates, length 4,096, batch 64 (2^18 tokens), max LR 3e-5, warmup 500 steps (p. 6).
- Evaluation of long LMs: sequences of 32,256 with step 512, score last 512 tokens (p. 5).
- Global attention locations: [CLS] for classification, all question tokens for QA (p. 4).

## Reported results worth reproducing
Small models, character LM (Table 2 and text, p. 5): text8 BPC 1.10, enwik8 1.00. Large enwik8 Longformer 102M: 0.99 (Table 3). MLM BPC on the dev set (Table 5): RoBERTa 1.846/1.496 (base/large); Longformer after copy-init 1.957/1.597, after 65K updates 1.705/1.358. Dev results (Table 7, p. 8): WikiHop 75.0 vs 72.4, TriviaQA 75.2 vs 74.3, IMDB 95.7, Hyperpartisan 94.8 vs 87.4 (Longformer-base vs RoBERTa-base). Leaderboard (Table 8): WikiHop 81.9, TriviaQA F1 77.3.

## Connections
- Fixed from Sparse Transformer: simpler, task-driven pattern and a pretrained recipe; adopts Adaptive Span's per-layer window sizes (cited, p. 5).
- Contemporaneous: ETC and BigBird (adds random attention and a universality proof, p. 3).
- Later: Mistral-style sliding-window decoders and attention sinks (global-token idea), FlashAttention-compatible block patterns.
