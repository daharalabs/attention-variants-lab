# Llama 2: GQA at 34B/70B and a 4k context (added entry)

## Citation
Touvron et al. (68 authors). "Llama 2: Open Foundation and Fine-Tuned Chat Models." arXiv:2307.09288, v1 18 Jul 2023 (arXiv API `<published>`). Technical report, no venue. This entry covers only the attention-relevant parts: grouped-query attention in the larger models, the doubled context, and the ablations in Appendix A.2.1.

## The problem at that moment
Llama 1 used full multi-head attention and a 2048-token context. For 30B+ models the KV cache dominates inference memory as context and batch grow, and tensor-parallel serving across 8 GPUs makes multi-query attention awkward because there are fewer KV heads than GPUs (p. 47).

## Mechanism
Plain words: same Transformer as Llama 1 (RMSNorm pre-norm, SwiGLU, RoPE) with two changes: 4096 context (twice Llama 1), and GQA with 8 KV heads in the 34B and 70B models (Table 1, p. 6; text p. 5). GQA mechanics are exactly those of the GQA paper (see `gqa.md`): `K, V: [B, 8, T, d_head]`, each KV head serves `H/8` query heads. The 7B and 13B models remain multi-head.
Ablation design (p. 47): a 30B model trained on 150B tokens for MHA, MQA (FFN scaled by 1.33) and GQA with 8 KV heads (FFN scaled by 1.3) so that parameter counts match.

## Complexity
KV cache per token per layer: `2 * 8 * d_head * bytes` for 34B/70B, against `2 * H * d_head * bytes` for MHA; for the 70B model (64 heads) that is an 8x reduction (my arithmetic; the 64-head figure is from the model config, not re-read here). Training compute essentially unchanged.

## What it buys / what it costs
Buys: comparable accuracy to MHA at lower KV cost; the paper's 30B ablation shows GQA "performs comparably to the MHA baseline on most evaluation tasks and is better than the MQA variant on average" (p. 47); MHA runs out of memory at batch 128 with 2k context and at batch 1024 with 256 tokens, while MQA and GQA succeed (Fig. 24 text, p. 48).
Costs: modest per-task variance; ablation is on a single 30B setting with 150B tokens (p. 47); Table 18 (p. 48): MHA/MQA/GQA on NQ 12.4/14.5/14.0, TriviaQA 44.7/42.8/46.2, MMLU 28.0/26.5/26.9, BoolQ 71.0/70.6/69.4, HellaSwag 75.1/74.5/75.4 — mixed, not uniformly better than MHA.

## When I would pick it
As the production-scale evidence that GQA with 8 KV heads works at 34B-70B and shards cleanly across 8 GPUs (no KV duplication beyond GQA's own count).

## Implementation notes for our PyTorch reproduction
- 8 KV heads fixed regardless of model size; this makes the KV count equal to the number of GPUs in an 8-way tensor-parallel node (p. 47).
- To keep parameters comparable when moving MHA to GQA, enlarge the FFN (factor 1.3 here).
- Training hyperparameters (p. 5): AdamW beta1 0.9, beta2 0.95, eps 1e-5; cosine schedule, 2000 warm-up steps, final LR 10% of peak; weight decay 0.1; clip 1.0; global batch 4M tokens; Table 1 (p. 6): 2.0T tokens, peak LR 3e-4 (7B/13B), 1.5e-4 (34B/70B).
- Context 4096; the paper's context-length ablation (p. 47) shows gains on SCROLLS (average input 3.5k) and no loss on SQuAD.

## Reported results worth reproducing
- Table 18 (p. 48), the MHA/MQA/GQA ablation above.
- Table 1 (p. 6): all four sizes trained on 2.0T tokens with 4k context; GQA on 34B and 70B.

## Connections
GQA (2305.13245) supplies the method; Mistral 7B adopts GQA with 8 KV heads at 7B. Llama 2's 4k RoPE context is what PI, NTK-aware, YaRN and Code Llama extend. Code Llama (2308.12950) fine-tunes from Llama 2.
