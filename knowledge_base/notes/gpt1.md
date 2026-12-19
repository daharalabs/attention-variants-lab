# GPT-1: decoder-only Transformer with learned absolute positions

## Citation
- **Title:** Improving Language Understanding by Generative Pre-Training
- **Authors:** Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever (OpenAI)
- **Not on arXiv.** Primary PDF: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf (undated PDF). Primary page: https://openai.com/index/language-unsupervised/ ("Improving language understanding with unsupervised learning"), dated **June 11, 2018**.
- **Venue:** none (technical report / blog release).

## The problem at that moment
Labelled data for each NLP task is scarce, while unlabelled text is abundant. Earlier transfer used word embeddings or task-specific architectures; the paper wants one task-agnostic model: generative pre-training on unlabelled text, then discriminative fine-tuning (abstract, p. 1).

## Mechanism
Plain words: a 12-layer Transformer *decoder* (masked self-attention only, no encoder or cross-attention) is trained as a left-to-right language model. Token embeddings plus a **learned** position-embedding table feed the stack, and the output softmax reuses the token-embedding matrix. For fine-tuning, task inputs are linearised into one token sequence and a linear layer is added on the final state (p. 3-4).

$$L_1(\mathcal U)=\sum_i\log P(u_i\mid u_{i-k},\dots,u_{i-1};\Theta)$$
$$h_0=UW_e+W_p,\quad h_l=\mathrm{transformer\_block}(h_{l-1})\ \forall l\in[1,n],\quad P(u)=\mathrm{softmax}(h_nW_e^\top)$$

Shapes: `U [B, T]` token ids, `W_e [V, 768]`, `W_p [512, 768]`, `h_l [B, T, 768]`. Attention is causal multi-head (12 heads) (p. 3).

## Complexity
Training: O(T²·d) per layer per sequence of T = 512. Decode KV cache per token: `2 · L · d_model · bytes` = 2 · 12 · 768 · 2 B = 36,864 B in fp16 (my arithmetic). The position table adds 512 × 768 parameters and a hard limit of 512 positions.

## What it buys / what it costs
- Buys: a single pre-trained network transferred to many tasks, with minimal task-specific parameters; the authors credit the Transformer's handling of long-range context (p. 6).
- Costs: strictly left-to-right context (no bidirectional conditioning, the point BERT addresses); learned absolute positions fix the maximum length at 512; no extrapolation.

## When I would pick it
As the reference "learned absolute positions, decoder-only" baseline; for a modern decoder use RoPE.

## Implementation notes for our PyTorch reproduction
- 12 layers, 768-d states, 12 heads, 3072 feed-forward inner dim, GELU, dropout 0.1 on residual, embedding and attention (p. 5).
- Adam, max LR 2.5e-4, linear warmup over 2000 updates then cosine anneal to 0; 100 epochs, batch 64 contiguous sequences of 512 tokens (p. 5).
- Init N(0, 0.02) on weights; BPE vocab with 40,000 merges; modified L2 weight decay w = 0.01 on non-bias/non-gain weights (p. 5).
- "We used learned position embeddings instead of the sinusoidal version proposed in the original work" (p. 5).
- Pre-training corpus: BooksCorpus, over 7,000 unpublished books, chosen for long contiguous text (p. 4).
- Fine-tuning: LR 6.25e-5, batch 32, 3 epochs, linear decay with 0.2% warmup, classifier dropout 0.1 (p. 5). Fine-tuning objective adds the LM loss as an auxiliary term, `L3(C) = L2(C) + λ·L1(C)` with λ = 0.5 (pp. 4-5).

## Reported results worth reproducing
Absolute improvements over previous best: 8.9% on Story Cloze, 5.7% on RACE, 1.5% on MultiNLI, and an overall GLUE score of 72.8 vs previous best 68.9 (pp. 1-2, 6).

## Connections
- Builds on: the Transformer (2017) and the decoder-only stack of Liu et al., "Generating Wikipedia by Summarizing Long Sequences" (2018), which the paper cites as [34].
- Positions: learned-absolute, like ConvS2S (2017) and, a few months later, BERT.
- Later fixed: scale (GPT-2/3), context length and position handling (RoPE, ALiBi), KV-cache cost.
