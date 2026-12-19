# Additive (Bahdanau) attention

## Citation
- **Title:** Neural Machine Translation by Jointly Learning to Align and Translate
- **Authors:** Dzmitry Bahdanau, KyungHyun Cho, Yoshua Bengio
- **arXiv:** [1409.0473](https://arxiv.org/abs/1409.0473), v1 submitted 2014-09-01 (the cached PDF is v7, 19 May 2016)
- **Venue:** ICLR 2015 (oral; "Published as a conference paper at ICLR 2015", p. 1)

## The problem at that moment
RNN encoder-decoders squeezed a whole source sentence into one fixed-length vector `c`, and quality "deteriorates rapidly as the length of an input sentence increases" (p. 1). The paper conjectures this vector is the bottleneck (abstract).

## Mechanism
Plain words: the encoder keeps one vector per source word (a bidirectional RNN, so each vector sees left and right context). At every decoding step the decoder scores every source vector against its own previous hidden state with a small feed-forward network, softmaxes the scores, and takes the weighted sum as a fresh context vector. The alignment is a differentiable soft weighting, not a latent variable, so it trains end to end by backprop (p. 3-4). This is the first widely cited use of the word "attention" for this operation (p. 4).

Equations (pp. 3, 12), annotations `h_j ∈ R^{2n}` (forward and backward states concatenated), decoder state `s_{i-1} ∈ R^n`:

$$e_{ij}=v_a^\top \tanh(W_a s_{i-1}+U_a h_j),\quad \alpha_{ij}=\frac{\exp e_{ij}}{\sum_{k=1}^{T_x}\exp e_{ik}},\quad c_i=\sum_{j=1}^{T_x}\alpha_{ij}h_j$$

Shapes: `W_a ∈ R^{n×n}`, `U_a ∈ R^{n×2n}`, `v_a ∈ R^n` (p. 12). The state update is `s_i = f(s_{i-1}, y_{i-1}, c_i)`, so the context enters the recurrence, and the output is `g(y_{i-1}, s_i, c_i)` (Eq. 4, p. 3). Batched shapes for a reproduction: `S [B, n]`, `H [B, T_x, 2n]`, scores `[B, T_x]`, context `[B, 2n]`.

## Complexity
- Training/decoding compute: the alignment network runs `T_x × T_y` times per sentence pair (p. 12); with the projection `U_a h_j` precomputed once, each step costs O(T_x · n) per target token, O(T_x T_y n) total.
- Decode memory: the decoder is an RNN, so its own state is O(1) in generated length; what must be kept is the encoder annotations, `2n` floats per source position (4 bytes × 2000 per source token at fp32 with n = 1000 -> about 8 KB per source token; this arithmetic is mine, not the paper's).

## What it buys / what it costs
- Buys: removes the fixed-vector bottleneck; BLEU gap over RNNencdec grows with length (Fig. 2, p. 5); inspectable soft alignments.
- Costs: the context must be recomputed for every target word over all source words (the paper calls this a drawback, p. 8); the RNN is still sequential in both encoder and decoder, so no parallelism over time; quality still below Moses on "All" sentences until trained longer (Table 1).

## When I would pick it
Only for a historical or small seq2seq baseline where an RNN decoder is mandatory; for anything else use scaled dot-product attention.

## Implementation notes for our PyTorch reproduction
- Hidden size n = 1000, embedding m = 620, maxout layer l = 500, alignment hidden n' = 1000 (p. 14). Gated hidden units (GRU-like) in encoder and decoder.
- Init (p. 14): recurrent matrices random orthogonal; `W_a`, `U_a` Gaussian mean 0, std 0.001 (the text says variance 0.001²); `v_a` and all biases zero; other matrices Gaussian std 0.01.
- Adadelta (eps 1e-6, rho 0.95), gradient L2 norm clipped at 1, minibatch of 80 sentences; sort 1600 pairs by length then split into 20 minibatches (pp. 14-15).
- Vocabulary: 30,000 most frequent words per language, rest `[UNK]` (p. 5). Beam search at test time.
- Easy to get wrong: the score uses `s_{i-1}` (state before emitting `y_i`), not `s_i`; `U_a h_j` can be cached across target steps; padding positions must be masked before the softmax.

## Reported results worth reproducing
WMT'14 En-Fr test BLEU (Table 1, p. 7), All / No-UNK: RNNencdec-30 13.93/24.19; RNNsearch-30 21.50/31.44; RNNencdec-50 17.82/26.71; RNNsearch-50 26.75/34.16; RNNsearch-50* (trained longer) 28.45/36.15; Moses 33.30/35.63.

## Connections
- Precedent: Graves (2013, arXiv 1308.0850, handwriting synthesis) already used a monotonic soft window over the input; Bahdanau et al. discuss it on p. 8 and note it only moves in one direction.
- Fixed by later work: Luong et al. (2015) made scoring cheaper (dot / general) and added local attention; the Transformer (2017) dropped the RNN and used scaled dot-product scoring in parallel over all positions.
