# GQA: Grouped-Query Attention

## Citation
Ainslie, Lee-Thorp, de Jong, Zemlyanskiy, Lebron, Sanghai. "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints." arXiv:2305.13245, v1 22 May 2023 (arXiv API `<published>`). EMNLP 2023 (arXiv comment: "Accepted at EMNLP 2023"). The paper notes Rabe (2023) "independently developed GQA with public implementation" (p. 4).

## The problem at that moment
Decoder inference is bound by memory bandwidth from loading weights and all cached keys and values every step (p. 1). Multi-query attention (Shazeer 2019) cuts the KV cache by a factor of H but can hurt quality and destabilise training, and most public models (T5, LLaMA) were trained with multi-head attention, so a fast MQA variant meant training a separate model (p. 1).

## Mechanism
Plain words: split the H query heads into G groups; every group shares one key head and one value head. G = H is ordinary multi-head attention; G = 1 is multi-query attention. To convert an existing MHA checkpoint, mean-pool the K and V projection matrices of the heads in each group, then continue pre-training for a small fraction of the original steps ("uptraining").
Shapes: `Q: [B, H, T, d]`, `K, V: [B, G, T, d]`; query head h reads KV group `floor(h * G / H)`.
$$\text{head}_h = \mathrm{softmax}\!\Big(\tfrac{Q_h K_{g(h)}^\top}{\sqrt d}\Big)V_{g(h)},\quad g(h)=\lfloor hG/H\rfloor$$
Conversion (Fig. 1-2, pp. 1-2): `W_K^{group} = mean over heads in group of W_K^{head}`, same for V.

## Complexity
Training compute O(T^2 d H) for scores as in MHA (the matmuls are the same size); parameter count falls by the K and V projections shrinking by H/G. Decode KV cache per token per layer: `2 * G * d_head * bytes` (versus `2 * H * d_head * bytes` for MHA); the reduction is exactly H/G. Example from the paper's logic: MQA cuts it by H, GQA-8 keeps a proportional cut as H grows (p. 2).

## What it buys / what it costs
Buys: quality close to MHA with speed close to MQA. T5-XXL, 5% uptraining: MHA-XXL 1.51 s vs GQA-8-XXL 0.28 s and MQA-XXL 0.24 s per sample, average 47.2 vs 47.1 vs 46.6 (Table 1, p. 3). A knob that keeps the proportional memory saving as models scale; removes KV replication when sharded across devices (p. 2).
Costs: average quality is still slightly below MHA (47.1 vs 47.2 for GQA-8-XXL, Table 1); checkpoints must be uptrained (MQA especially, which needs uptraining to be useful, GQA already reasonable right after conversion, p. 3); evaluated only on encoder-decoder T5 with ROUGE (a flawed metric, p. 5), no from-scratch comparison (p. 5); more groups, more cost (Fig. 6, p. 4).

## When I would pick it
Default for decoder LLMs where decode memory bandwidth or KV cache size dominates; G = 8 is the paper's compromise. Use MQA only if every byte of cache matters more than quality.

## Implementation notes for our PyTorch reproduction
- Conversion: mean-pool, not first-head or random init (Fig. 4, p. 4: mean > first > random).
- Uptraining: alpha = 0.05 of the original pre-training steps with the original recipe (about 600 TPUv3 chip-days for T5-XXL, p. 2); returns diminish after 5-10% (Fig. 5).
- Repeat KV across the group with `repeat_interleave` (or implicit indexing in a fused kernel); in backward, sum dK and dV over the group.
- Fine-tune settings used (p. 3): constant LR 0.001, batch 128, dropout 0.1, Adafactor; greedy decoding.
- GQA applied to decoder self-attention and cross-attention, not encoder self-attention (p. 2).

## Reported results worth reproducing
- Table 1 (p. 3): per-sample inference time 0.37/1.51/0.24/0.28 s for MHA-Large/MHA-XXL/MQA-XXL/GQA-8-XXL; averages 46.0/47.2/46.6/47.1.
- Fig. 4 (p. 4): mean-pool beats first-head beats random for conversion.
- Fig. 6 (p. 4): moving from 1 to 8 groups adds modest latency; beyond that cost climbs toward MHA.

## Connections
Predecessor: MQA (Shazeer 2019, 1911.02150; PaLM). Adopted by Llama 2 70B (2307.09288) and Mistral 7B (2310.06825). Related: MLA (compresses KV into a latent), sliding window (bounds T).
