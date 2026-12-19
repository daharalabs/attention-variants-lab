"""Gated attention: a sigmoid gate on the softmax-attention output (gate position G1).

The problem it answered: gates are everywhere in recurrent and linear-attention models, yet
the paper observes that "existing literature rarely examines the specific effects of gating" in
softmax attention, and it sets out "to systematically investigate gating-augmented softmax
attention variants". Softmax attention has two weaknesses a gate can address. The value and
output projections are two linear maps in a row with only the (low-rank, per-head) softmax
mixing between them, so a head's output is a linear function of the values. And every softmax
row must sum to one, so a head with nothing useful to read still has to put its mass
somewhere, which shows up as an attention sink on the first token (46.7% of attention mass in
the authors' baseline).

The cost it introduced: one extra ``d_model x (H * d)`` projection per layer
(``W_gate``, always the same size as ``W_q``) and one elementwise multiply; the decode cache
is unchanged. The evidence comes from the authors' own ablation grid on pre-norm decoder-only
models.

Mechanism, the paper's G1 position: the gate sits "following the Scaled Dot Product Attention
(SDPA) outputs (G1)", so after attention and before the output projection. It multiplies the
per-head attention output ``Y`` elementwise by a sigmoid gate computed from ``X``; the paper's
footnote says "We adopt the hidden states after pre-normalization as X", which is what a mixer
receives::

    Y' = Y * sigmoid(X W_theta)        W_theta: d_model -> H * d, no bias

The gate is head-specific (every head has its own ``d`` columns of ``W_theta``), elementwise
(one value per head and channel), multiplicative and query-dependent (it is a function of the
token's own hidden state). With ``W_theta = 0`` every gate is 0.5, so the output is exactly
half of the ungated layer's.

The sigmoid is computed in at least float32 and cast back to the activation dtype, so a bf16
model does not round the gate and a float64 model keeps it exact.

Implementation: the gate is the ``output_gate`` option of :class:`~attnlab.attention.mha.MHA`
(parameter ``W_gate``); this class registers the mixer with the option on and inherits
everything else, so the attention, positional scheme, cache and ``sink_logit`` / ``qk_norm`` /
``impl`` options are those of MHA. Like ``gqa`` it uses ``cfg.n_kv_heads`` key/value heads
(equal to ``n_heads`` gives plain multi-head keys and values). The gate multiplies the whole
head output, including a positional scheme's value term.

Knowledge-base note: ``knowledge_base/notes/gated-attention.md``.
Primary source: Qiu et al., "Gated Attention for Large Language Models: Non-linearity,
Sparsity, and Attention-Sink-Free", arXiv:2505.06708.
"""

from __future__ import annotations

from typing import Any

from attnlab.attention.base import MixerConfig
from attnlab.attention.mha import MHA
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


@register_mixer("gated_attention")
class GatedAttention(MHA):
    """Softmax attention with the head-specific elementwise sigmoid output gate (G1).

    Args:
        **mha_kwargs: the options of :class:`~attnlab.attention.mha.MHA` (``sink_logit``,
            ``qk_norm``, ``logit_scale``, ``impl``, and any added later), forwarded as they are;
            ``output_gate`` is fixed on, so passing ``output_gate=False`` raises ``ValueError``.

    The decode cache is the ordinary KV cache; the gate adds no cached state.
    """

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        **mha_kwargs: Any,
    ) -> None:
        if mha_kwargs.setdefault("output_gate", True) is not True:
            raise ValueError("gated_attention always has the gate; use 'gqa' for none")
        super().__init__(cfg, pos, layer_idx, **mha_kwargs)
