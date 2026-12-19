# Code Llama: RoPE base change to 1,000,000 (added entry)

## Citation
Roziere et al. (26 authors). "Code Llama: Open Foundation Models for Code." arXiv:2308.12950, v1 24 Aug 2023 (arXiv API `<published>`). Technical report, no venue. Attention-relevant part only: Section 2.4 "Long context fine-tuning" (LCFT) and Appendix G.1.

## The problem at that moment
Code needs repository-level context, but Llama 2 supports 4,096 tokens (p. 2). Position Interpolation had just shown that RoPE frequencies must be modified to extend context, but it squeezes all frequencies linearly.

## Mechanism
Plain words: keep the RoPE rotations but make them slower by raising the base from which all frequencies are derived, then fine-tune on 16k-token sequences. A bigger base lowers the rotation rate of every dimension non-linearly (low frequencies fall the most), so far positions stay inside angles the model can distinguish and short-distance attention bias is reduced (p. 4).
Frequencies (p. 4): `theta_i = theta^(-2i/d)`; the base `theta` goes from `10,000` to `1,000,000`. YaRN calls this the NTK-aware idea with the base set manually ("adjusted base frequency", ABF) and gives its effective scale: NTK-aware at 4k with scale x88.6, about 100k (YaRN Table 4, p. 9).

## Complexity
No change to attention compute or cache: `2 * H_kv * d_head * bytes` per token per layer (the models inherit Llama 2's attention: MHA at 7B/13B, GQA at 34B/70B, as I read Llama 2 Table 1; not re-checked in the Code Llama text). Training cost of LCFT: 10,000 gradient steps at 2M tokens per step for 7B/13B (about 20B tokens) per the hyperparameters below (my arithmetic).

## What it buys / what it costs
Buys: stable behaviour on sequences up to 100,000 tokens, though trained at 16,384 (p. 4); extrapolation beyond the fine-tuning length; short context quality "moderate impact" only (p. 2).
Costs: a fine-tuning stage; small drops on standard coding benchmarks (Section 3.3, Table 10 compares models with and without LCFT); instability in some configurations forcing custom step counts (p. 6); no systematic search of the base value in the text I read.

## When I would pick it
When you will fine-tune anyway and want a no-code-change way to stretch RoPE: just reset the base and train at the target length.

## Implementation notes for our PyTorch reproduction
- LCFT hyperparameters (p. 6): learning rate 2e-5, sequence length 16,384, RoPE base 10^6; global batch 2M tokens for 7B and 13B and 1M tokens for 34B; 10,000 gradient steps by default; 11,000 for 34B and 3,000 for 7B because of instability.
- At load time set `rope_theta = 1e6` (the base) instead of 1e4; no other model change.
- Code Llama 70B base only was trained with LCFT (p. 3).
- Evaluate on long inputs up to about 100k tokens, in addition to HumanEval/MBPP (Section 3.3).

## Reported results worth reproducing
- Abstract: trained on sequences of 16k tokens and showing improvements on inputs up to 100k tokens (p. 1).
- Initial training tokens: 500B for 7B/13B/34B, 1T for 70B, starting from Llama 2 (p. 3).

## Connections
Same family of ideas as NTK-aware scaling (bloc97) and YaRN, which cites Code Llama as the first large release to use "NTK-aware" scaling by manually setting the base to 1M (YaRN p. 4, footnote). Contrast with Position Interpolation (linear). Built from Llama 2.
