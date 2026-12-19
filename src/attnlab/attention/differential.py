"""Differential attention: the difference of two softmax maps.

The problem it answered: softmax gives every visible token a non-zero weight, so some of the
probability mass always lands on irrelevant context. The authors call this attention noise and
tie it to poor retrieval from a long, distracting context and to hallucination. Earlier fixes
made the pattern sparse or gave heads a sink to dump mass on; this one cancels the noise by
subtraction, the way a differential amplifier removes the signal both inputs share.

The cost it introduced: two softmax maps per head instead of one (twice the score memory
traffic unless fused), an extra per-head norm, and a delicate scalar ``lambda``. The decode
cache equals multi-head attention's at ``n_kv_heads = H / 2`` (see below) and saves nothing
beyond what grouping key/value heads already gives. The evidence comes mostly from the authors'
own large runs.

Mechanism (per head, ``X`` the layer input, ``d`` the head width of the Transformer it
replaces)::

    [Q1; Q2] = X W_Q    [K1; K2] = X W_K    V = X W_V              Q1, Q2, K1, K2: d;  V: 2d
    DiffAttn(X) = ( softmax(Q1 K1^T / sqrt(d)) - lambda * softmax(Q2 K2^T / sqrt(d)) ) V
    lambda      = exp(lq1 . lk1) - exp(lq2 . lk2) + lambda_init     lq1, lk1, lq2, lk2: R^d
    lambda_init = 0.8 - 0.6 * exp(-0.3 * (l - 1))                   l = layer_idx + 1
    head        = (1 - lambda_init) * RMSNorm(DiffAttn(X))
    out         = Concat(head_1, ..., head_h) W_O

``lambda`` is one scalar shared by every head of the layer. The paper: "In order to synchronize
the learning dynamics, we re-parameterize the scalar λ as" the expression above, with
``lq1, lk1, lq2, lk2`` learnable vectors and ``lambda_init`` a constant "used for the
initialization of λ"; so it starts near ``lambda_init`` and learns at the speed of the other
weights. For ``lambda_init`` the paper says "We empirically find that the setting
λinit=0.8−0.6×exp(−0.3⋅(l−1)) works well in practice", where ``l`` is the layer index in
``[1, L]``. The ``N(0, 0.1)`` draw of their initial values is this reference's choice, following
the authors' released code (microsoft/unilm, ``Diff-Transformer``).

The RMSNorm is applied to each head on its own (the paper draws it as a GroupNorm
with one group per head and does not say whether the gains differ between heads); here one
learnable gain over the ``2d`` channels is shared by the heads, which is this reference's
choice (the authors' released code does the same). Whatever scale the norm removes, the
fixed ``(1 - lambda_init)`` multiplier restores the size a plain Transformer head would
have: "We use a fixed multiplier (1−λinit) as the scale of LN(·) to align the gradients with
Transformer".

Heads and parameters: with ``H = n_heads`` the head count of an equal-sized multi-head layer
(``H`` even), a differential layer has ``h = H / 2`` heads, each with two width-``d`` queries
and keys and one width-``2d`` value, so the four projections have exactly multi-head
attention's shapes when ``n_kv_heads = h``. ``cfg.n_kv_heads`` counts differential key/value
heads (a divisor of ``h``; grouped heads share keys and values as in GQA). Only ``lambda`` and
the norm gain are extra parameters.

Implementation: a differential head is two ordinary attention heads that share one value.
:class:`~attnlab.attention.mha.MHA` therefore sees ``H = 2h`` query heads and ``2 h_kv``
key/value heads of width ``d``, with this layout (a convention of this module): the rows of
``W_q`` are ``[Q1 of the h heads | Q2 of the h heads]``, those of ``W_k`` are ``[K1 of the h_kv
groups | K2 of the groups]``, and those of ``W_v`` are ``[first half of V per group | second
half per group]``. Everything else (rotation, cache, mask, ``qk_norm``, ``impl``) is MHA's;
only the :meth:`~attnlab.attention.mha.MHA._attend` hook is overridden, to run the two maps,
subtract, normalise and scale. The cache is the ordinary ``KVCache`` and stores ``2 h_kv``
width-``d`` key heads and as many value heads, which is ``h_kv`` keys and ``h_kv`` values of
width ``2d`` each: ``2 * h_kv * 2d`` numbers per token, the same bytes as multi-head
attention when ``n_kv_heads = H / 2``. Bias positional schemes are not supported.

Knowledge-base note: ``knowledge_base/notes/differential-transformer.md``.
Primary source: Ye et al., "Differential Transformer", arXiv:2410.05258.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
from torch import Tensor, nn

from attnlab.attention.base import MixerConfig
from attnlab.attention.core import softmax_attention
from attnlab.attention.mha import MHA
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme

# Initial std of the four lambda vectors (this reference's choice, as in the authors' code);
# lambda starts near lambda_init.
LAMBDA_VECTOR_STD = 0.1


@register_mixer("diff")
class DifferentialAttention(MHA):
    """Differential attention with ``h = n_heads // 2`` heads (``n_heads`` must be even).

    Args:
        **mha_kwargs: the options of :class:`~attnlab.attention.mha.MHA`, forwarded as they are
            (``qk_norm`` normalises each width-``d`` query and key, so Q1, Q2, K1 and K2
            separately; ``logit_scale`` scales both softmax maps; ``sink_logit`` is not
            supported and raises ``ValueError``).

    Attributes:
        lambda_init: the plain ``float`` constant of this layer (read on every forward, so a
            test may overwrite it).
        lambda_q1, lambda_k1, lambda_q2, lambda_k2: the learnable vectors of ``lambda``, each
            ``[head_dim]``.
        head_norm: the RMSNorm over the ``2 * head_dim`` channels of a head.
    """

    accepts = frozenset({"none", "rotary"})

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        **mha_kwargs: Any,
    ) -> None:
        if cfg.n_heads % 2 != 0:
            raise ValueError(f"differential attention needs an even n_heads, got {cfg.n_heads}")
        n_diff_heads = cfg.n_heads // 2
        if n_diff_heads % cfg.n_kv_heads != 0:
            raise ValueError(
                f"n_kv_heads={cfg.n_kv_heads} must divide the {n_diff_heads} differential "
                f"heads (n_heads // 2 with n_heads={cfg.n_heads}); it counts differential "
                "key/value heads, so n_heads // 2 is the largest value"
            )
        # MHA's view: every differential key/value head is a pair of width-d key/value heads.
        mha_view = dataclasses.replace(cfg, n_kv_heads=2 * cfg.n_kv_heads)
        if mha_kwargs.get("sink_logit"):
            raise ValueError("differential attention has no sink logit")
        super().__init__(mha_view, pos, layer_idx, **mha_kwargs)
        # Note: self.n_kv_heads (set by MHA) is 2 * cfg.n_kv_heads, the count of width-d
        # key/value heads in the cache; self.n_diff_kv_heads is the count the config gave.
        self.n_diff_heads = n_diff_heads
        self.n_diff_kv_heads = cfg.n_kv_heads
        self.cfg = cfg  # report the shapes the model passed; MHA only reads n_heads and head_dim
        d = cfg.head_dim
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)  # l - 1 = layer_idx
        self.lambda_q1 = nn.Parameter(torch.randn(d) * LAMBDA_VECTOR_STD)
        self.lambda_k1 = nn.Parameter(torch.randn(d) * LAMBDA_VECTOR_STD)
        self.lambda_q2 = nn.Parameter(torch.randn(d) * LAMBDA_VECTOR_STD)
        self.lambda_k2 = nn.Parameter(torch.randn(d) * LAMBDA_VECTOR_STD)
        self.head_norm = nn.RMSNorm(2 * d, eps=1e-6)

    def _lambda(self, dtype: torch.dtype) -> Tensor:
        """``exp(lq1 . lk1) - exp(lq2 . lk2) + lambda_init`` as a scalar, computed in ``dtype``."""
        first = (self.lambda_q1.to(dtype) * self.lambda_k1.to(dtype)).sum()
        second = (self.lambda_q2.to(dtype) * self.lambda_k2.to(dtype)).sum()
        return torch.exp(first) - torch.exp(second) + self.lambda_init

    def _attend(
        self,
        q: Tensor,
        keys: Tensor,
        values: Tensor,
        mask: Tensor,
        bias: Tensor | None,
        sink: Tensor | None,
    ) -> Tensor:
        """Run the two maps, subtract, normalise each head and scale: ``[B, h, Tq, 2d]``."""
        if bias is not None or sink is not None:
            raise ValueError(
                "differential attention has no score bias or sink logit; _attend would ignore it"
            )
        h, h_kv = self.n_diff_heads, self.n_diff_kv_heads
        value = torch.cat([values[:, :h_kv], values[:, h_kv:]], dim=-1)  # [B, h_kv, Tk, 2d]
        # A1 V and A2 V separately; (A1 - lambda A2) V = A1 V - lambda A2 V by linearity.
        # Both maps use MHA's scale, so logit_scale reaches them: scaling W_q by s scales Q1 and
        # Q2 alike, hence both score matrices, exactly what the option does.
        scale = self._softmax_scale()
        first, second = (
            softmax_attention(
                q[:, rows], keys[:, krows], value, mask=mask, scale=scale, impl=self.impl
            )
            for rows, krows in ((slice(0, h), slice(0, h_kv)), (slice(h, None), slice(h_kv, None)))
        )
        lam = self._lambda(torch.promote_types(q.dtype, torch.float32)).to(first.dtype)
        return self.head_norm(first - lam * second) * (1 - self.lambda_init)
