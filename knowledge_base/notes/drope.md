# DroPE: dropping positional embeddings after pretraining

Page numbers are PDF pages of arXiv v1 (2512.12167); the PDF header carries the date 2025-12-16, the arXiv `published` field is 2025-12-13.

## Citation
Yoav Gelberg, Koshi Eguchi, Takuya Akiba, Edoardo Cetin (Sakana AI; Gelberg also Oxford). "Extending the Context of Pretrained LLMs by Dropping Their Positional Embeddings." arXiv:2512.12167, v1 2025-12-13. Code: https://github.com/SakanaAI/DroPE. Venue: none confirmed.

## The problem at that moment
RoPE-scaling methods (PI, NTK-aware, YaRN) stretch rotary frequencies to reach longer contexts but still need long-context fine-tuning and degrade zero-shot beyond the trained length (p. 1-3). The authors argue the explicit positional embedding is both a help during pretraining and the barrier to length generalisation.

## Mechanism
Plain words: pretrain with RoPE (it speeds convergence), then delete the positional embedding from every attention layer and continue training briefly at the original context length. The model re-learns to use content only (NoPE), and then works zero-shot at much longer lengths.

Three observations (p. 1-8):

1. Positional embeddings give an inductive bias that speeds pretraining. Observation 1: positional information and attention non-uniformity develop at a bounded rate in NoPE transformers, and RoPE models have much larger positional-bias gradients at initialisation (Fig. 4, p. 5); NoPE trained from scratch keeps a visibly worse loss than RoPE (Fig. 3, p. 4); Theorem 3.4 bounds the gradient under near-uniform attention.
2. Any post-hoc RoPE scaling must compress the low frequencies, `gamma_m <= C_train / C_test = 1/s`, because low-frequency phases never complete a cycle in `C_train` (`phi_m(C_train) = omega_m C_train < 2 pi`), which shifts the attention mass of semantic heads (Figures 7-8, p. 7-8).
3. Positional embeddings can be removed after pretraining and the in-context ability recovered by a short recalibration (p. 8).

Recalibration procedure (p. 9, 30, 33):

- Remove RoPE from all layers; resume training on the original-context data and hyper-parameters (same sequence length).
- Add QKNorm after dropping RoPE when recalibrating at a high learning rate for long budgets (30B-120B tokens) to avoid loss spikes; at a moderate LR (3e-4 in the 360M ablation) it is not needed (p. 33).
- At evaluation on longer sequences, apply softmax temperature scaling with a single tuned scalar logit scale (App. C.2, p. 30).

## Complexity
Identical to the base model's attention: dense `O(T^2)`; no extra parameters; decode cache is the usual KV cache. Removing RoPE also removes the per-step rotation.

## What it buys / what it costs
Buys: zero-shot context extension without long-context fine-tuning; recalibration costs 0.8% of SmolLM's original budget to recover over 95% of performance (<5B tokens, p. 10); Llama2-7B recalibrated on 20B tokens (p. 11). The paper calls that 0.5% of Llama 2's pretraining budget, but it assumes 4T tokens there; Llama 2 was trained on 2T (arXiv 2307.09288), so 20B is about 1%.
Costs: still quadratic attention; a recalibration phase with a loss spike; needs a softmax-temperature scalar at inference; evidence is on dense RoPE transformers up to 7B (the LightningLM report notes this limit, p. 17 of 2606.07404); NoPE offers no explicit recency bias, so short-context robustness depends on recalibration quality.

## When I would pick it
When you will pretrain at a short context to save compute and want long-context behaviour later without long-context finetuning; or when you have a RoPE checkpoint and a small recalibration budget.

## Implementation notes for our PyTorch reproduction
- From-scratch study (p. 9, 28): ~0.5B-parameter Qwen2-style transformer, FineWeb, 16B tokens, sequence 1024, AdamW, batch 1024, peak LR 3.0e-4, 520 warm-up steps, cosine. DroPE variant: take the 14B-token RoPE checkpoint, drop RoPE, train the last 2B tokens with 70 warm-up steps and peak LR 1.0e-3.
- SmolLM-360M (600B tokens, sequence 2048): recalibrate with 30B, 60B or 120B continued-pretraining tokens, same data and hyper-parameters as SmolLM except LR 1.0e-3 instead of the reported 3.0e-3, 490 warm-up steps, batch 512; add QKNorm (p. 9, 28).
- SmolLM-1.7B and Llama2-7B: recalibrate on 20B tokens (p. 11).
- Evaluation: NIAH single/multi-query/multi-key/multi-value; LongBench tasks.

## Reported results worth reproducing
- Table 1 (p. 9), zero-shot NIAH at 2x training context, success over 500 trials: RoPE 0.0 / 0.0 / 0.0 (query/key/value); +PI 0/0/0; +RoPE-NTK 21.1/19.4/16.5; +YaRN 17.8/0.5/14.6; NoPE 9.2/36.2/21.4; DroPE 28.0/41.6/23.3.
- Table 2 (p. 10), SmolLM-360M LongBench average: base 2.98, PI 6.66, NTK 17.11, YaRN 19.94, DroPE 30.52 (NIAH 74.92).
- Table 3 (p. 11): Llama2-7B averages: base 20.03, NTK 21.88, YaRN 19.14, DroPE 26.08.

## Connections
Fixes the weakness of NTK-aware scaling and YaRN (2021-2023 notes). Applied by `lightninglm-v4` (before annealing) and relevant to `kimi-linear` and `qwen3-next`, which already reduce or remove RoPE in some layers (NoPE MLA; 25% partial RoPE).
