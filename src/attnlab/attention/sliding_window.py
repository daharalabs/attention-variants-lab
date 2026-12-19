"""Sliding-window attention with a ring-buffer KV cache, and the learned sink logit.

The problem it answered: full attention costs ``O(T^2)`` compute and a KV cache that grows
with every token, which limits latency and batch size when serving long inputs. Each query
here reads only the last ``W`` keys (itself and the ``W - 1`` before it): compute falls to
``O(T * W)`` and the cache stops growing at ``W`` entries (a ring buffer, see
:class:`attnlab.attention.cache.RingKVCache`). Stacked layers still let information travel
about ``W`` positions per layer, so the reach of the last layer is roughly ``W * n_layers``.

The cost it introduced: a token cannot read anything older than ``W`` positions directly, so
long-range retrieval has to be relayed through layers and degrades with distance. A pure
window also has no place to park surplus attention once the first tokens fall out of it,
the failure that attention sinks (StreamingLLM) were found for.

``sliding_window_sink`` adds the gpt-oss remedy: one learned scalar ``b_h`` per head enters the
softmax denominator without a value, ``a_ij = exp(z_ij) / (exp(b_h) + sum_k exp(z_ik))``, so a
head can put its mass on "nothing" instead of on whichever token it must. It is MHA's
``sink_logit`` option; this module only fixes it on under its own registry name.

Implementation notes: keys are cached *after* rotation, so decoding never re-rotates the past;
the mask is built from the absolute positions the cache returns, never from slot indices; and
because the cache hands back the previously held keys together with the whole new chunk, a
prefill longer than the window is exact.

Knowledge-base notes: ``knowledge_base/notes/sliding-window-attention-mistral.md``,
``knowledge_base/notes/gpt-oss.md`` (sink), ``knowledge_base/notes/attention-sinks.md``.
Primary sources: Jiang et al., "Mistral 7B", arXiv:2310.06825; OpenAI, "gpt-oss-120b &
gpt-oss-20b Model Card", arXiv:2508.10925; Xiao et al., "Efficient Streaming Language Models
with Attention Sinks", arXiv:2309.17453.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from attnlab.attention.base import MixerConfig
from attnlab.attention.cache import Cache, RingKVCache
from attnlab.attention.core import build_mask, softmax_attention
from attnlab.attention.mha import MHA
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


@register_mixer("sliding_window")
class SlidingWindow(MHA):
    """Causal attention over the last ``window`` positions: key ``j`` is visible to query ``i``
    iff ``i - window < j <= i``. Uses ``cfg.n_kv_heads`` key/value heads.

    Args:
        window: number of positions each query reads, itself included (the builder default is
            256; Mistral uses 4096, gpt-oss 128).
        sink_logit, qk_norm, impl: as in :class:`~attnlab.attention.mha.MHA`.

    Only rotary or no positional scheme is accepted: a score-bias scheme is not wired to the
    ring cache's returned positions yet.
    """

    accepts = frozenset({"none", "rotary"})

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        window: int = 256,
        sink_logit: bool = False,
        qk_norm: bool = False,
        impl: Literal["reference", "sdpa"] = "reference",
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        super().__init__(cfg, pos, layer_idx, sink_logit=sink_logit, qk_norm=qk_norm, impl=impl)
        self.window = window

    def forward(
        self, x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        self.aux_loss = None
        B, T, _ = x.shape
        d = self.cfg.head_dim
        q = self.W_q(x).view(B, T, self.cfg.n_heads, d).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_kv_heads, d).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_kv_heads, d).transpose(1, 2)
        if self.q_norm is not None and self.k_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        q = self.pos.rotate(q, positions)
        k = self.pos.rotate(k, positions)

        if cache is None:
            keys, values, k_positions = k, v, positions
        else:
            assert isinstance(cache, RingKVCache), "SlidingWindow needs a RingKVCache"
            # Keys come back in position order with their absolute positions, so the mask
            # below never depends on which ring slot an entry sits in.
            keys, values, k_positions = cache.append(k, v)
            assert values is not None

        mask = build_mask(positions, k_positions, window=self.window)
        out = softmax_attention(
            q, keys, values, mask=mask, sink_logit=self.sink_logit, impl=self.impl
        )
        return self.W_o(out.transpose(1, 2).reshape(B, T, -1)), cache

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> RingKVCache:
        return RingKVCache(window=self.window)

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``2 * H_kv * d * min(T, W) * B * element size``: grows to the window, then stops."""
        elsize = torch.empty((), dtype=dtype).element_size()
        held = min(context_len, self.window)
        return 2 * self.n_kv_heads * self.cfg.head_dim * held * batch * elsize


@register_mixer("sliding_window_sink")
class SlidingWindowSink(SlidingWindow):
    """Sliding-window attention with the gpt-oss learned per-head sink logit always on."""

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        window: int = 256,
        qk_norm: bool = False,
        impl: Literal["reference", "sdpa"] = "reference",
    ) -> None:
        super().__init__(
            cfg, pos, layer_idx, window=window, sink_logit=True, qk_norm=qk_norm, impl=impl
        )
