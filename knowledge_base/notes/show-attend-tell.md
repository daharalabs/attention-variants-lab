# Show, Attend and Tell: soft and hard visual attention

## Citation
- **Title:** Show, Attend and Tell: Neural Image Caption Generation with Visual Attention
- **Authors:** Kelvin Xu, Jimmy Lei Ba, Ryan Kiros, Kyunghyun Cho, Aaron Courville, Ruslan Salakhutdinov, Richard S. Zemel, Yoshua Bengio (8 authors; first author Xu)
- **arXiv:** [1502.03044](https://arxiv.org/abs/1502.03044), v1 submitted 2015-02-10
- **Venue:** ICML 2015 (PMLR v37, confirmed on proceedings.mlr.press; the arXiv entry has no venue field)

## The problem at that moment
Encoder-decoder image captioners (Vinyals et al., Karpathy et al.) compress the whole image into one feature vector, so the decoder cannot look at different regions for different words. Bahdanau et al. (2014) had just shown learned soft alignment for text translation; this paper brings it to vision and also asks whether *hard* (sampled) attention is better (p. 1-4).

## Mechanism
Plain words: the CNN gives `L = 196` annotation vectors `a_i ∈ R^D` (a 14x14 grid of 512-d features from a VGG conv layer, p. 6). At each step the LSTM state `h_{t-1}` is scored against every location by an MLP, a softmax gives weights `α_t`, and the context `ẑ_t` is fed to the LSTM with the previous word. Two ways to use `α` (pp. 4-5):
- **Soft (deterministic):** `ẑ_t = Σ_i α_{ti} a_i`. Fully differentiable, trained by plain backprop; equals the expected context under the hard model (Eq. 13).
- **Hard (stochastic):** sample one location `s_t ~ Multinoulli(α_t)` and use `ẑ_t = a_{s_t}`. Trained by a REINFORCE-style estimator with a moving-average baseline `b_k = 0.9 b_{k-1} + 0.1 log p(y | s̃_k, a)` and an entropy bonus; with probability 0.5 per image the sampled location is replaced by its expectation `α`.

$$e_{ti}=f_{att}(a_i,h_{t-1}),\quad \alpha_{ti}=\frac{\exp e_{ti}}{\sum_k\exp e_{tk}},\quad \hat z_t=\phi(\{a_i\},\{\alpha_i\})$$
$$L_d=-\log P(y\mid x)+\lambda\sum_{i=1}^{L}\Big(1-\sum_{t=1}^{C}\alpha_{ti}\Big)^2\quad(\text{doubly stochastic regularisation, Eq. 14})$$

The soft model also learns a gating scalar `β_t = σ(f_β(h_{t-1}))` so that `ẑ_t = β_t Σ α_i a_i`, which sharpens focus on objects (p. 6). Shapes: `a [B, 196, 512]`, `α [B, 196]`, `ẑ [B, 512]`.

## Complexity
Per decoding step O(L·D) for scoring; whole caption O(C·L·D). Image annotations are computed once; there is no growing cache beyond the fixed `L × D` image memory, and the LSTM state is O(1) in caption length.

## What it buys / what it costs
- Buys: interpretable alignment maps; better BLEU/METEOR than non-attentive captioners at publication; soft attention trains with ordinary backprop; the paper contrasts hard (cheaper at inference, non-differentiable) with soft (Luong et al. later borrow exactly this distinction for local vs global attention).
- Costs: hard attention needs variance-reduction tricks (baseline, entropy, mixing in the mean); soft attention attends to all L locations at every step; the doubly stochastic penalty is a task-specific fix; BLEU did not track validation log-likelihood late in training (p. 6).

## When I would pick it
As the historical reference for soft vs hard attention and for the `Σ_t α_ti ≈ 1` coverage regulariser; use scaled dot-product in practice.

## Implementation notes for our PyTorch reproduction
- Annotations: VGGnet pretrained on ImageNet, **not** fine-tuned, 14x14x512 feature map from the fourth convolutional layer before max-pooling (p. 6).
- Initial LSTM memory and hidden state come from MLPs on the mean annotation vector (p. 4).
- Optimisers: RMSProp on Flickr8k, Adam on Flickr30k and MS COCO (p. 6). Model selection by validation BLEU because log-likelihood and BLEU decorrelate (p. 6).
- COCO soft attention trained in under 3 days on a single GPU (p. 6).
- Hard attention: `λ_r`, `λ_e` set by cross-validation (p. 5).

## Reported results worth reproducing
Table 1 (p. 7), BLEU-4: Flickr8k soft 19.5 / hard 21.3; Flickr30k soft 19.1 / hard 19.9; COCO soft 24.3 / hard 25.0 (BLEU-1: COCO soft 70.7 / hard 71.8).

## Connections
- Builds on Bahdanau et al. (2014), citing it for the soft mechanism (p. 4).
- Hard vs soft distinction later inspires Luong et al.'s local attention (p. 4 of that paper) and modern top-k attention.
- Fixed by: Transformer-style spatial attention in ViT/Image Transformer; coverage ideas reappear in summarisation (see et al.).
