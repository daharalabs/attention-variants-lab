# RWKV: Reinventing RNNs for the Transformer Era (added entry)

## Citation
Peng, Alcaide, Anthony et al. (34 authors, first author Bo Peng). "RWKV: Reinventing RNNs for the Transformer Era." arXiv:2305.13048, v1 22 May 2023 (arXiv API `<published>`). No venue on the arXiv record or first page. Earlier public trace: the BlinkDL/RWKV-LM GitHub repo was created 2021-08-08 (first commit 2021-08-09; GitHub API). The repo's early versions are not the architecture of this paper (the paper describes the later v4 design); only the dates were checked, not the early code.

## The problem at that moment
Transformers cost O(T^2) and need a growing KV cache; classical RNNs are O(T) but cannot be trained in parallel and had not scaled; the paper wants parallel training and RNN inference at the same time (abstract).

## Mechanism
Plain words: an attention-free recurrence in the spirit of AFT (Attention Free Transformer): each channel keeps an exponentially decayed weighted average of past values, with a learned per-channel decay `w` and a separate bonus `u` for the current token, gated by a "receptance" sigmoid. Inputs are mixed with the previous token ("token shift") before projection, so no convolution or attention is needed.
Decay weights (Eq. 10, p. 3): `w_{t,i} = -(t-i) w`, `w >= 0` per channel. WKV operator (Eq. 16, p. 4):
$$wkv_t=\frac{\sum_{i=1}^{t-1}e^{-(t-1-i)w+k_i}\odot v_i+e^{u+k_t}\odot v_t}{\sum_{i=1}^{t-1}e^{-(t-1-i)w+k_i}+e^{u+k_t}}$$
Token shift (Eq. 11-13, p. 3): `r_t = W_r (mu_r ⊙ x_t + (1 - mu_r) ⊙ x_{t-1})`, same for k and v. Output (Eq. 17): `o_t = W_o (sigmoid(r_t) ⊙ wkv_t)`. Channel mixing (Eq. 18): `o'_t = sigmoid(r'_t) ⊙ (W'_v max(k'_t, 0)^2)`. Per block: time-mixing then channel-mixing, LayerNorm, residuals. Shapes: all `[B, T, d]`; the state is a few vectors of size `d` per layer, not a matrix.

## Complexity
Training (time-parallel mode, p. 4): matmuls `O(B T d^2)`, plus the WKV scan `O(B T d)` (parallel over batch and channel, serial over time; a custom CUDA kernel is used, pp. 4-5). Inference: constant time and memory per token, `O(d)` state per layer, no KV cache (abstract, p. 4).

## What it buys / what it costs
Buys: constant-size decode state; scaling to 14B parameters, "by far the largest dense RNN ever trained" (abstract); loss follows the usual scaling law (45 models, r^2 = 0.994 on the Pareto points, Fig. 4, p. 6); competitive with Pythia, OPT and BLOOM at equal FLOPs (Sec. 5.1, p. 6).
Costs: the state is a vector per channel, far smaller than a matrix state (RetNet, GLA, delta rule), so recall of exact items is weaker (the paper notes limits in its discussion; check Sec. 7 before quoting); LTI decay, not content-dependent; needs a custom kernel; training at context 1024 only (p. 5).

## When I would pick it
For an extremely small decode footprint with a simple recurrent architecture; as a baseline for matrix-state models.

## Implementation notes for our PyTorch reproduction
- Hyperparameters (p. 5): Adam without weight decay, bfloat16, context 1024, exponentially decayed LR after a constant phase, plus PaLM's auxiliary softmax-normaliser loss; 330B tokens (one epoch of the Pile).
- Small-init embedding plus an extra LayerNorm after it; most weights initialised to zero, no biases in linear layers (p. 5, Appendix E).
- Token shift is a one-position offset: `nn.ZeroPad2d((0, 0, 1, -1))` (p. 4).
- WKV in the recurrent form needs a numerically stable implementation (running max of the exponent); the paper's Appendix D gives the recurrence.
- Model sizes (Table 2, p. 5): 169M (12 layers, d=768), 430M (24, 1024), 1.5B (24, 2048), 3B (32, 2560), 7B (32, 4096), 14B (40, 5120); parameters `= 2VD + 13 D^2 L + D(11L + 4)` with V = 50277.

## Reported results worth reproducing
- Scaling-law fit r^2 0.994 over 45 models; extrapolation one more order of magnitude r^2 0.875 (p. 6).
- FLOP per token for 14B: 2.778e10 (Table 2).

## Connections
Cited by RetNet and Mamba as the closest "attention-free recurrent" relatives. Later RWKV versions add data-dependent decay (RWKV-6, listed in GLA's Table 1, p. 5). Contrast: delta rule (overwrite), GLA (gated matrix state), Mamba (selective state space).
