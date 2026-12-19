# Era 1 (2014-2020) errata: misdatings and misattributions found

Every date below is the arXiv API `<published>` field (v1) unless stated. Venues were taken from the arXiv comment or journal-ref, the paper's first page, or the proceedings page (ACL Anthology, PMLR, NeurIPS), as noted in each registry entry.

## 1. "Vaswani 2018" for the Transformer is wrong
- "Attention Is All You Need": arXiv v1 **2017-06-12**; published at **NIPS 2017** (31st Conference, Long Beach; footer of p. 1 of the PDF). There is no 2018 version of the paper; the cached PDF is v7 (2 Aug 2023), which only changes presentation.
- Likely confusion (a guess, not verified): two Vaswani-coauthored 2018 papers that build on it (Shaw et al. relative positions, 2018-03-06; Image Transformer, 2018-02-15).

## 2. Learned absolute positions are not a BERT or GPT-1 invention
- Usually credited to BERT (2018-10-11) or GPT-1 (2018-06-11). Earlier: ConvS2S, arXiv **2017-05-08**, ICML 2017 ("we also equip our model with a sense of order by embedding the absolute position of input elements", p. 2), five weeks before the Transformer.
- Earlier still: End-to-End Memory Networks (arXiv 1503.08895, **2015-03-31**) added a learned matrix `T_A(i)` ("temporal encoding", p. 5 of that paper) to memory vectors.
- The Transformer paper itself already contains the learned-vs-sinusoidal ablation (Table 3 row E: PPL 4.92, BLEU 25.7 vs 25.8), citing ConvS2S as [9]. That ablation is in the original paper, not in BERT.

## 3. Sinusoidal "extrapolation" was a hypothesis, not a result
- The Transformer says it chose sinusoids "because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training" (p. 6) and reports learned embeddings as "nearly identical". It reports no length-extrapolation experiment.

## 4. Relative positions: Shaw et al. (2018), not T5 or Transformer-XL
- Self-attention with relative position representations: arXiv **2018-03-06** (NAACL 2018). T5 (arXiv 2019-10-23) states it uses "a simplified form of position embeddings" after Shaw et al. and Huang et al. (Music Transformer, arXiv 1809.04281, 2018-09-12) (p. 5). Transformer-XL (2019-01-09) changes the parameterisation (sinusoid `R` plus global `u, v`) and cites Shaw et al.
- T5's scalar bias per head per bucket is often presented as new; the paper presents it as a simplification and does not ablate it.

## 5. Multi-Query Attention is 2019, not 2022-23
- arXiv **2019-11-06** (Shazeer). It became widely used after PaLM/Falcon (2022-23), which is why it is sometimes dated then. The paper has no venue.

## 6. Sliding-window / local attention predates Longformer (2020-04-10) and Mistral
- Luong et al. local-p attention (window D = 10 around a predicted centre), arXiv **2015-08-17**.
- Liu et al., local blocks of 256 plus memory-compressed attention, **2018-01-30**.
- Image Transformer, block-local attention, **2018-02-15**.
- Sparse Transformer (fixed/strided patterns), **2019-04-23**; Adaptive Span (per-head learned window), **2019-05-19**.
- Longformer's genuinely new parts: symmetric global tokens, dilation, the RoBERTa-initialised pretraining recipe.

## 7. Global-token plus local attention: Longformer vs ETC vs BigBird order
- Longformer **2020-04-10**; ETC (arXiv 2004.08483) **2020-04-17** (EMNLP 2020); BigBird **2020-07-28** (NeurIPS 2020). The Longformer v2 text calls ETC contemporaneous and "published on arXiv after Longformer" (p. 3); BigBird says it builds on ETC. BigBird is sometimes credited with introducing global tokens; it did not.

## 8. Linear attention is older than Katharopoulos et al. (2020-06-29)
- Katharopoulos et al. (ICML 2020) are usually credited with linear attention. Schlag et al. (arXiv 2102.11174, p. 1) show formal equivalence with Fast Weight Programmers of Schmidhuber (1991, 1992, 1993). Ba et al., "Using Fast Weights to Attend to the Recent Past" (arXiv 1610.06258, **2016-10-20**), already uses a decaying outer-product memory as attention over the recent past. The 2020 contribution is the causal RNN formulation, cumulative-sum gradients and the `elu(x)+1` feature map; the kernel view is credited to Tsai et al. 2019 (cited on p. 3).
- Performer (2020-09-30) is not the first linear attention; it is an unbiased random-feature estimator of the softmax kernel, with a conference date (ICLR 2021) a year after its arXiv date.

## 9. The decoder-only Transformer predates GPT-1
- GPT-1 (OpenAI page dated 2018-06-11; the PDF is undated and the paper is not on arXiv) cites Liu et al., "Generating Wikipedia by Summarizing Long Sequences" (arXiv 2018-01-30, ICLR 2018) as its "multi-layer Transformer decoder" [34]. That paper introduces the decoder-only formulation for transduction.

## 10. Soft vs hard attention names come from Show, Attend and Tell, not Luong
- Xu et al., arXiv **2015-02-10**, ICML 2015, introduced the "soft" and "hard" distinction and the doubly stochastic penalty; Luong et al. (2015-08-17) cite it (p. 4) and use the terms "global" and "local".

## 11. Dot-product scoring is Luong (2015); the 1/sqrt(d_k) scale is Vaswani (2017)
- Bahdanau (2014-09-01) is additive (`v_a^T tanh(W s + U h)`). Luong's `dot` score is unscaled (Eq. in Sec. 3, p. 3). Scaling and multi-head projections are first in the Transformer. Self-attention as a mechanism is earlier than the Transformer (Cheng et al. 2016, Parikh et al. 2016, Lin et al. 2017, as cited by Schlag et al.).

## 12. Venue years that differ from arXiv years (cite both)
| Paper | arXiv v1 | Venue and year |
|---|---|---|
| Bahdanau et al. | 2014-09-01 | ICLR 2015 |
| Luong et al. | 2015-08-17 | EMNLP 2015 |
| ConvS2S | 2017-05-08 | ICML 2017 |
| Transformer | 2017-06-12 | NIPS 2017 |
| BERT | 2018-10-11 | NAACL 2019 |
| T5 | 2019-10-23 | JMLR 21 (2020) |
| Routing Transformer | 2020-03-12 | TACL vol. 9 (2021); the arXiv comment says "TACL 2020" |
| Performer | 2020-09-30 | ICLR 2021 (oral) |
| Transformer-XL | 2019-01-09 | ACL 2019; cited as "Dai et al., 2018" in Sparse Transformer (Table 1, p. 8) because of the 2018 submission |

## 13. Not on arXiv or no venue
- GPT-1: not on arXiv. Date from the OpenAI page ("June 11, 2018"), which could not be cross-checked against an archived copy.
- No venue stated in the arXiv entry or the PDF for: MQA, Sparse Transformer, Longformer, Linformer. Later publications of these were not searched for.
