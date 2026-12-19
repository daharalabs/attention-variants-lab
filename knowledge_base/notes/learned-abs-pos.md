# Learned absolute position embeddings (ConvS2S)

## Citation
- **Title:** Convolutional Sequence to Sequence Learning
- **Authors:** Jonas Gehring, Michael Auli, David Grangier, Denis Yarats, Yann N. Dauphin
- **arXiv:** [1705.03122](https://arxiv.org/abs/1705.03122), v1 submitted 2017-05-08
- **Venue:** ICML 2017 (PMLR v70, pp. 1243-1252, confirmed on proceedings.mlr.press; the PDF itself carries no venue line)

## The problem at that moment
A fully convolutional encoder-decoder has no recurrent state, so it has no built-in notion of where in the sequence it is. The paper gives each input and output element a position signal so the model knows "which portion of the sequence in the input or output it is currently dealing with" (Sec. 3.1, p. 2).

## Mechanism
Plain words: keep a second embedding table indexed by position `j = 1..m`. Look up the word embedding and the position embedding and add them. The table is learned like any other parameter. The same is done for already-generated output tokens (p. 2).

$$e_j = w_j + p_j,\qquad w_j\in\mathbb{R}^f \text{ (word row of } D\in\mathbb{R}^{V\times f}),\ p_j\in\mathbb{R}^f \text{ (position row)}$$

Shapes: word table `[V, f]`, position table `[T_max, f]`, input `[B, T, f]`. Positions are absolute; the model has no relative or extrapolating structure and cannot represent positions beyond `T_max`.

## Complexity
`T_max · f` extra parameters (one vector per supported position), one addition per token at the input. No per-layer or KV-cache cost. Training and decode cost of the host model is otherwise unchanged. The ConvS2S attention itself is per decoder layer with O(m) scores per target position (the paper calls it multi-step attention, p. 3-4).

## What it buys / what it costs
- Buys: trivially simple; the model can learn whatever positional features the task needs, not a fixed formula.
- Costs: a hard length limit at `T_max`; positions near the limit seen rarely in training get poorly trained rows; no extrapolation; nothing relative. The ablation shows the gain is modest.

## When I would pick it
Short fixed-length contexts where training data covers every position (BERT-style encoders); not when inference lengths exceed training.

## Implementation notes for our PyTorch reproduction
- All embeddings initialised N(0, 0.1) (std 0.1) (p. 4).
- Add position embeddings to word embeddings at input for **both** encoder and decoder (outputs are shifted right before lookup) (p. 2).
- ConvS2S specifics if reproducing the host model: GLU non-linearity, residual connections, weight init scaled for GLU variance (p. 4), Nesterov momentum 0.99, gradient renormalised at norm 0.1, learning rate 0.25 reduced by 10x each epoch once validation plateaus (p. 5).
- Easy to get wrong: position indices must restart at 0 per sequence and be offset correctly during incremental decoding.

## Reported results worth reproducing
Table 4 (p. 8), WMT'14 En-De validation: full ConvS2S PPL 6.64, BLEU 21.7; no source position 6.69/21.3; no target position 6.63/21.5; neither 6.68/21.2. So removing both costs only 0.5 BLEU. The authors expected length calibration to fail without positions, but output lengths matched, which they read as "models can learn relative position information within the contexts visible to the encoder and decoder networks" (p. 8). Table 1 (p. 6): WMT'14 En-De 25.16 BLEU, En-Fr 40.51 BLEU (averaged runs).

## Connections
- Earlier appearance: End-to-End Memory Networks (Sukhbaatar et al., arXiv 1503.08895, 2015-03-31) already added a learned matrix `T_A(i)` to each memory vector as "temporal encoding" (p. 5 of that paper), indexed by sentence in reverse order. ConvS2S is the first prominent use for sequence-to-sequence token positions (2017).
- Reused by: Transformer ablation (June 2017, row E), GPT-1 (2018), BERT (2018).
- Fixed later: sinusoidal (extrapolation hypothesis), Shaw relative positions, T5 bias, RoPE, ALiBi.
