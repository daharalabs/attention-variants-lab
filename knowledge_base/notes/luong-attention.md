# Luong (multiplicative) attention: global, local, input feeding

## Citation
- **Title:** Effective Approaches to Attention-based Neural Machine Translation
- **Authors:** Minh-Thang Luong, Hieu Pham, Christopher D. Manning
- **arXiv:** [1508.04025](https://arxiv.org/abs/1508.04025), v1 submitted 2015-08-17
- **Venue:** EMNLP 2015 (arXiv comment: "EMNLP 2015 camera-ready version")

## The problem at that moment
Bahdanau-style attention had only just shown that attention helps NMT (2014), but its design was one specific variant and it attended to all source words at every step, which the paper calls expensive and "potentially impractical" for paragraphs or documents (p. 3-4). The field lacked a systematic comparison of scoring functions and attention scopes.

## Mechanism
Plain words: the decoder's top-layer LSTM state `h_t` is compared directly with each source state `h̄_s` using a cheap score (dot product or a bilinear form). Softmax gives weights, the weighted average is the context `c_t`, and `c_t` is merged with `h_t` through one tanh layer to form the "attentional vector" `h̃_t` that feeds the output softmax. Unlike Bahdanau, attention sits after the LSTM step (uses `h_t`, not `s_{t-1}`) and is a simplification of the earlier architecture (p. 3).

$$a_t(s)=\frac{\exp(\mathrm{score}(h_t,\bar h_s))}{\sum_{s'}\exp(\mathrm{score}(h_t,\bar h_{s'}))},\quad c_t=\sum_s a_t(s)\bar h_s,\quad \tilde h_t=\tanh(W_c[c_t;h_t])$$

with score = `h_tᵀ h̄_s` (dot), `h_tᵀ W_a h̄_s` (general) or `v_aᵀ tanh(W_a[h_t; h̄_s])` (concat) (Eq. 5-8, p. 3). Shapes: `h_t [B, n]`, `h̄ [B, S, n]`, scores `[B, S]`.

**Local attention** (p. 4): predict an aligned position `p_t = S · sigmoid(v_pᵀ tanh(W_p h_t))` and attend only within `[p_t − D, p_t + D]`, multiplying the alignment weights by a Gaussian `exp(−(s − p_t)² / 2σ²)` with `σ = D/2`. `local-m` simply sets `p_t = t`. This is an early windowed attention for neural sequence models.

**Input feeding** (p. 5): concatenate `h̃_{t-1}` with the next input embedding so the model knows what it attended to previously.

## Complexity
Global: O(S) scores per target step, O(S·T) total. Local: O(D) per step, O(D·T) with D = 10 (p. 6). Decode memory is the same as Bahdanau: source states kept, decoder state O(1) in length (an LSTM stack, not a growing cache).

## What it buys / what it costs
- Buys: dot scoring needs no extra parameters and one matrix multiply (the ancestor of QKᵀ); local attention caps cost; input feeding adds a measurable gain.
- Costs: local-p adds `W_p, v_p` and a hard window that can miss long-range reordering; the dot score is unscaled, which later becomes unstable at large dimension (fixed by the Transformer's 1/√d scaling); still an RNN, so sequential.

## When I would pick it
As the cleanest recurrent baseline, and as the first reference for "local window around a predicted center", which sliding-window attention generalises.

## Implementation notes for our PyTorch reproduction
- 4-layer stacking LSTM, 1000 cells, 1000-d embeddings; uniform init in [−0.1, 0.1]; plain SGD lr 1, halved after epoch 5 (epoch 8 with dropout), gradient norm rescaled above 5; dropout 0.2; local window D = 10 (pp. 5-6).
- Source is reversed in the base model (+1.3 BLEU, Table 1).
- The attentional vector `h̃_t` is what the next step receives (input feeding) and what the softmax sees.
- Paper finds dot best for global, general best for local (p. 8, Table 4).

## Reported results worth reproducing
WMT'14 En-De newstest2014 tokenized BLEU (Table 1, p. 6): Base 11.3; +reverse 12.6; +dropout 14.0; +global attention (location) 16.8; +feed input 18.1; local-p (general) + feed input 19.0; + unk replace 20.9; ensemble of 8 + unk replace 23.0. WMT'15 En-De NIST BLEU 25.9 for the ensemble (Table 2, p. 7).

## Connections
- Fixed from Bahdanau: simpler scoring, a defined local variant, input feeding; the paper cites Xu et al. (2015) as inspiration for soft vs hard locality (p. 4).
- Fixed later: Transformer replaced the LSTM and scaled the dot product; Longformer and Mistral-style sliding windows replace the predicted-center Gaussian with a fixed window.
