# Sinusoidal positional encoding (and the learned-vs-sinusoidal ablation)

## Citation
- **Title:** Attention Is All You Need
- **Authors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin
- **arXiv:** [1706.03762](https://arxiv.org/abs/1706.03762), v1 submitted 2017-06-12
- **Venue:** NeurIPS (NIPS) 2017 (p. 1)

## The problem at that moment
Self-attention is permutation-invariant: without extra information it cannot tell "dog bites man" from "man bites dog". With no recurrence or convolution, the Transformer must inject order explicitly (Sec. 3.5, p. 6).

## Mechanism
Plain words: add to each token embedding a fixed vector made of sines and cosines at geometrically spaced frequencies, one sinusoid per dimension pair. Low dimensions oscillate fast and distinguish neighbours; high dimensions oscillate slowly and distinguish distant positions. Nothing is learned. The authors hypothesised that "for any fixed offset k, PE_{pos+k} can be represented as a linear function of PE_pos", so the model could learn to attend by relative position (p. 6).

$$PE_{(pos,2i)}=\sin\!\big(pos/10000^{2i/d_{model}}\big),\qquad PE_{(pos,2i+1)}=\cos\!\big(pos/10000^{2i/d_{model}}\big)$$

Shapes: `PE [T_max, d_model]`, added to token embeddings `[B, T, d_model]` once at the input of both encoder and decoder. Wavelengths form a geometric progression from 2π to 10000·2π (p. 6).

## Complexity
Zero parameters, O(T·d) to build once; adds nothing per layer, nothing to the KV cache. Decode cost: none beyond the input addition.

## What it buys / what it costs
- Buys: no parameters; defined for any position index (the authors chose it "because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training", p. 6).
- Costs: the claimed extrapolation is a hypothesis in this paper, and was not tested there; later work found absolute encodings extrapolate poorly in practice (which motivated relative and rotary schemes). The positional signal is added once at the bottom, so deep layers must carry it forward. Learned embeddings performed essentially the same (below), so the fixed form has no demonstrated accuracy advantage.

## When I would pick it
For a quick parameter-free baseline or an encoder where lengths stay within training range; for decoder LLMs use RoPE or ALiBi.

## Implementation notes for our PyTorch reproduction
- Build the table in fp32; `div_term = exp(arange(0, d, 2) * -(log(10000)/d))`, `pe[:, 0::2] = sin(pos * div_term)`, `pe[:, 1::2] = cos(...)`.
- Scale token embeddings by √d_model **before** adding PE (p. 5), so the PE does not dominate or vanish relative to the embedding.
- Apply dropout (P_drop = 0.1) to the sum embedding + PE in both stacks (p. 8).
- Register as a non-trainable buffer; slice to the current length at call time.
- Requires even `d_model`.

## Reported results worth reproducing
Table 3 row (E), newstest2013 En-De dev (p. 9): replacing sinusoids with learned positional embeddings gives PPL 4.92, BLEU 25.7, against 4.92 and 25.8 for the base model, which the authors describe as "nearly identical results". That ablation is a clean two-line reproduction.

## Connections
- Learned absolute embeddings (the alternative cited as [9]) come from Gehring et al.'s ConvS2S (2017-05) and were used in GPT-1 and BERT.
- Fixed later: Shaw et al. (2018) add relative information inside attention; T5 learns a relative bias; RoPE and ALiBi (2021-22) address extrapolation directly.
