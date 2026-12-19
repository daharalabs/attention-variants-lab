# BERT: bidirectional encoder with learned absolute positions

## Citation
- **Title:** BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
- **Authors:** Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova
- **arXiv:** [1810.04805](https://arxiv.org/abs/1810.04805), v1 submitted 2018-10-11 (cached PDF is a later revision)
- **Venue:** NAACL-HLT 2019 (confirmed on the ACL Anthology, N19-1423; the arXiv entry carries no venue field)

## The problem at that moment
Left-to-right pre-training (GPT-1) and shallow concatenation of left and right LSTMs (ELMo) restrict what a token can see. A standard language model cannot be bidirectional because "each word could indirectly see itself" (p. 4). BERT wants a deep bidirectional representation.

## Mechanism
Plain words: use a Transformer **encoder** (no causal mask; every token attends to every other token) and train it with a masked language model: hide 15% of tokens and predict them from both sides. Input vectors are the sum of three embeddings: token, segment (A or B), and position, so order information comes from an absolute position-embedding table, as in GPT-1 (p. 4, Fig. 2). Attention itself is the plain Transformer self-attention.

$$E_i = E^{tok}_{x_i}+E^{seg}_{s_i}+E^{pos}_{i},\qquad \mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\tfrac{QK^\top}{\sqrt{d_k}}\right)V$$

Shapes: `E^{tok} [30000, H]` (WordPiece, p. 4), `E^{seg} [2, H]`, `E^{pos} [512, H]` (the maximum combined length is 512, p. 13), input `[B, T, H]`, attention scores `[B, A, T, T]`.

## Complexity
O(T²·H) per layer, T ≤ 512. Not a generator, so there is no decode-time KV cache; for completeness a 12-layer base model would need `2 · 12 · 768 · bytes` per token if it were run autoregressively. The position table adds 512·H parameters.

## What it buys / what it costs
- Buys: bidirectional context at every layer; large gains across GLUE, SQuAD, MultiNLI with minimal task heads.
- Costs: the [MASK] token never appears at fine-tuning time (the 80/10/10 replacement rule only mitigates this, p. 4); only 15% of tokens give a training signal per pass, so it converges more slowly than left-to-right (p. 13, Sec. C.1); fixed 512-token window; cannot generate text natively.

## When I would pick it
Classification, retrieval and tagging with short inputs where bidirectional context matters; not for generation or long documents.

## Implementation notes for our PyTorch reproduction
- BERT-base: L = 12, H = 768, A = 12, 110M parameters; BERT-large: L = 24, H = 1024, A = 16, 340M (p. 3). BERT-base was sized to match GPT-1 for comparison.
- Pre-training (Appendix A.2, p. 13): batch 256 sequences of up to 512 tokens, 1,000,000 steps (about 40 epochs over 3.3B words), Adam lr 1e-4, β₁ 0.9, β₂ 0.999, L2 weight decay 0.01, warmup 10,000 steps then linear decay, dropout 0.1, gelu.
- Masking: 15% of WordPiece positions; of those 80% [MASK], 10% random token, 10% unchanged (p. 4). Next-sentence prediction: 50% true next, 50% random (p. 13).
- Position table: the paper text says the input is "the sum of token, segment, and position embeddings" (p. 4) but does not say "learned" for positions in the passages I read; I believe from the public code they are learned parameters of shape `[512, H]` (not verified here).
- Fine-tuning: batch 32, 3 epochs, lr chosen from {5e-5, 4e-5, 3e-5, 2e-5} on dev (p. 6).

## Reported results worth reproducing
GLUE score 80.5 (BERT-large), 7.7 points above prior; MultiNLI 86.7%; SQuAD v1.1 test F1 93.2; SQuAD v2.0 test F1 83.1 (abstract, p. 1). On GLUE the paper compares to GPT-1's 72.8 (p. 6).

## Connections
- Positions: learned absolute table, same lineage as ConvS2S (2017) and GPT-1 (2018).
- Fixed from GPT-1: unidirectionality. Fixed later: 512-length ceiling and absolute positions (relative bias in T5/DeBERTa, RoPE), NSP (dropped by RoBERTa).
