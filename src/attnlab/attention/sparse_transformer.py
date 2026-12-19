"""Sparse Transformer: strided and fixed factorised attention patterns.

The problem it answered: dense self-attention costs ``O(n^2)`` time and memory in the
sequence length ``n``, which rules out long sequences (images, audio, long text). Inspecting a
deep attention network trained on images showed that most layers learned sparse, structured
patterns anyway. Child et al. therefore restrict every query to a small set of keys ``A_i``
of size about ``n^(1/2)``, chosen so that information from any earlier position still
reaches any later one in a couple of hops. Training compute falls to ``O(n * sqrt(n))``.

The cost it introduced: the patterns are hand designed for the data (the strided pattern
suits images and music whose structure repeats at a fixed period, and fails on text; the fixed
pattern suits text), they ignore content, and a speed-up needs a custom block-sparse kernel.
This reference applies the pattern as a dense mask, so it shows the *pattern*, not the saving.
The decode cache is not reduced either: every layer still stores all keys and values and the
pattern only selects which of them a query reads.

The two patterns, with stride ``l`` and query position ``i`` (both intersected with causal,
``j <= i``). Pattern A is the local one, pattern B the long-range one:

* ``sparse_strided``: A = ``{max(0, i - l), ..., i}`` (the previous ``l`` positions),
  B = ``{j : (i - j) mod l = 0}`` (every ``l``-th position back).
* ``sparse_fixed``: A = ``{j : floor(j / l) = floor(i / l)}`` (the query's own block),
  B = ``{j : j mod l in [l - c, l - 1]}`` (the last ``c`` "summary" columns of every block).
  The paper writes this set as ``{l - c, ..., l}``; this code takes the ``c`` columns
  ``[l - c, l - 1]``, which matches the paper's prose ("c summary columns") and 0-based
  indexing.

One reading of the paper's Eq. 8 is used (the paper also allows merged or interleaved
patterns): the first half of the heads attend with pattern A and the second half with
pattern B, so it needs an even number of heads. A query with no visible key in a head (the
fixed pattern B before the first summary column) outputs zero for that head rather than NaN.

Everything else (projections, rotation, positional bias, cache) is inherited from
:class:`~attnlab.attention.mha.MHA`; this class only overrides the mask hook.

Knowledge-base note: ``knowledge_base/notes/sparse-transformer.md``.
Primary source: Child et al., "Generating Long Sequences with Sparse Transformers",
arXiv:1904.10509.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from attnlab.attention.base import MixerConfig
from attnlab.attention.mha import MHA
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


class _SparseTransformer(MHA):
    """Two-pattern MHA: first half of the heads read pattern A, the second half pattern B."""

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        stride: int = 32,
        **mha_kwargs: Any,
    ) -> None:
        if stride < 1:
            raise ValueError(f"stride must be at least 1, got {stride}")
        if cfg.n_heads % 2 != 0:
            raise ValueError(
                f"{type(self).__name__} splits its heads between two patterns, so n_heads must "
                f"be even, got {cfg.n_heads}"
            )
        super().__init__(cfg, pos, layer_idx, **mha_kwargs)
        self.stride = stride

    def _pattern_a(self, q: Tensor, k: Tensor) -> Tensor:
        raise NotImplementedError

    def _pattern_b(self, q: Tensor, k: Tensor) -> Tensor:
        raise NotImplementedError

    def _mask(self, q_pos: Tensor, k_pos: Tensor) -> Tensor:
        q, k = q_pos[:, None], k_pos[None, :]
        causal = k <= q
        half = self.cfg.n_heads // 2
        a = (self._pattern_a(q, k) & causal).expand(half, -1, -1)
        b = (self._pattern_b(q, k) & causal).expand(half, -1, -1)
        return torch.cat([a, b], dim=0)


@register_mixer("sparse_strided")
class SparseStrided(_SparseTransformer):
    """Strided pattern: heads in the first half read the previous ``stride`` positions, heads
    in the second half read every ``stride``-th position back.

    Args:
        stride: the paper's ``l``; about ``sqrt(n)`` for a context of ``n`` (builder default
            32 for ``n = 1024``).
        **mha_kwargs: the options of :class:`~attnlab.attention.mha.MHA` (``sink_logit``,
            ``qk_norm``, ``logit_scale``, ``impl``, and any added later), forwarded as they are.
    """

    def _pattern_a(self, q: Tensor, k: Tensor) -> Tensor:
        return q - k <= self.stride

    def _pattern_b(self, q: Tensor, k: Tensor) -> Tensor:
        return (q - k) % self.stride == 0


@register_mixer("sparse_fixed")
class SparseFixed(_SparseTransformer):
    """Fixed pattern: heads in the first half read their own block, heads in the second half
    read the last ``n_summary`` columns of every block.

    Args:
        stride: block length ``l``.
        n_summary: the paper's ``c``, number of summary columns per block (8 in its example
            with ``l = 128``); at most ``stride``.
        **mha_kwargs: the options of :class:`~attnlab.attention.mha.MHA` (``sink_logit``,
            ``qk_norm``, ``logit_scale``, ``impl``, and any added later), forwarded as they are.
    """

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        stride: int = 32,
        n_summary: int = 8,
        **mha_kwargs: Any,
    ) -> None:
        if not 1 <= n_summary <= stride:
            raise ValueError(f"n_summary must be between 1 and stride={stride}, got {n_summary}")
        super().__init__(cfg, pos, layer_idx, stride=stride, **mha_kwargs)
        self.n_summary = n_summary

    def _pattern_a(self, q: Tensor, k: Tensor) -> Tensor:
        return torch.div(q, self.stride, rounding_mode="floor") == torch.div(
            k, self.stride, rounding_mode="floor"
        )

    def _pattern_b(self, q: Tensor, k: Tensor) -> Tensor:
        return (k % self.stride >= self.stride - self.n_summary) & (k <= q)
