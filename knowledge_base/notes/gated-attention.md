# Gated Attention (SDPA output gate)

Page numbers are PDF pages of arXiv v1 (2505.06708).

## Citation
Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang, Rui Men, Le Yu, Fei Huang, Suozhi Huang, Dayiheng Liu, Jingren Zhou, Junyang Lin (Qwen Team, Alibaba, with Edinburgh, Stanford, MIT, Tsinghua). "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free." arXiv:2505.06708, v1 2025-05-10. Venue: NeurIPS 2025 (Oral; the NeurIPS page and the authors' repo also list a Best Paper Award).

## The problem at that moment
Gates are everywhere in recurrent and linear-attention models (Mamba, GLA, DeltaNet, RWKV) but nobody had isolated what a gate does inside plain softmax attention. Attention also shows a "sink": in the authors' baseline, on average 46.7% of attention mass lands on the first token (Fig. 2, p. 3).

## Mechanism
Plain words: after attention is computed (SDPA), multiply the result element-wise by a sigmoid gate computed from the layer input, one gate value per head and channel (p. 3). That adds a non-linearity between the value projection and the output projection and makes the head output sparse and query-dependent.

- `Y' = g(Y, X, W_theta, sigma) = Y (.) sigma(X W_theta)` (eq. 5, p. 3), `Y` = SDPA output (per head, `n x d_k`), `X in R^{n x d_model}` the layer input fed to the gate, `W_theta` the gate parameters, `sigma` sigmoid.
- Variants studied: gate position G1 (after SDPA), G2 (after value projection), G3 (after K), G4 (after Q), G5 (after final dense output); headwise vs element-wise; head-specific vs head-shared; multiplicative vs additive (SiLU) (p. 3-4).
- Best default: head-specific, multiplicative, sigmoid, elementwise at G1.

## Complexity
- Extra parameters: `d_model x (n_heads d_k)` for elementwise G1 (the paper counts about 201M added for its 15B MoE, Table 1, p. 4); headwise G1 adds only about 1.6M.
- Extra compute: one extra matmul plus an element-wise multiply per layer; negligible next to attention at long context.
- Decode KV cache: unchanged.

## What it buys / what it costs
Buys: 15B MoE (2.54B active), 400B tokens, elementwise G1 sigmoid: average PPL 6.026 -> 5.761, MMLU 58.79 -> 60.82, GSM8k 52.92 -> 55.27 (Table 1, p. 4); headwise G1 5.792 PPL. First-token attention 0.467 -> 0.048 and fewer massive activations (Table 4, Fig. 2, p. 7-3); fewer loss spikes and room for larger learning rate and batch (Table 2, p. 5-6); with YaRN-extension to 128K the baseline degrades far more than the gated model (Table 5, p. 8).
Costs: parameters and an extra projection; gains are measured by the authors' own ablation grid (30 variants); conclusions are for pre-norm decoder-only MoE and 1.7B dense trained to 3.5T.

## When I would pick it
Cheap default to add to any softmax-attention layer, especially when training stability, attention sinks or long-context extension via YaRN are a concern.

## Implementation notes for our PyTorch reproduction
- Models (p. 4): 15A2B MoE (15B total, 2.54B active, 128 experts with top-8 softmax gating, fine-grained experts, global-batch load balancing) and 1.7B dense. Ablation grid on 400B tokens; main stability runs on 3.5T tokens.
- Use sigmoid, not SiLU, for multiplicative gates; SiLU only for the additive variant (p. 3).
- Gate input is the same hidden state used for Q and K (X), not the attention output.
- Qwen3-Next adopts this output gating (see `qwen3-next`; its blog cites this work).
- Long-context test (p. 8): raise RoPE base from 10k to 1M, continue training at 32K, then YaRN to 128K.

## Reported results worth reproducing
- Table 1 (p. 4): 15 variants, PPL / HellaSwag / MMLU / GSM8k / C-eval. Baseline 6.026 / 73.07 / 58.79 / 52.92 / 60.26; SDPA elementwise G1 5.761 / 74.64 / 60.82 / 55.27 / 62.20; V-gate G2 5.820; K/Q gates give little.
- Table 4 (p. 7): attention mass on first token: baseline 0.467, headwise gate 0.073, elementwise head-shared 0.301, input-independent gate 0.364.
- Table 5 (p. 8): RULER-style scores at 4K..128K, baseline vs SDPA-gate, with and without YaRN.

## Connections
Adopted in `qwen3-next`; removes the need for explicit sinks as in `gpt-oss` and `mimo-v2-flash`. Conceptually adjacent to `differential-transformer` (both clean up the post-softmax signal) and to the output gate of `kimi-linear` and `gated-deltanet`.
