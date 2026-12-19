"""StreamingLLM: keep the first few tokens forever, plus a rolling window of recent ones.

The problem it answered: a model that must run indefinitely cannot cache every key and value,
and the obvious fix, a sliding window, collapses the moment the first tokens are evicted. A
softmax must sum to one, so models park surplus attention on the earliest tokens (attention
*sinks*, whatever those tokens are); evict them and every head's denominator changes. The
fix is to keep the keys and values of the first ``n_sink`` tokens (the paper uses 4) in the
cache for good, next to the last ``window`` tokens. The cache is constant-size, so memory
and per-token compute stop growing with the stream, and no fine-tuning is needed.

The cost it introduced: nothing outside the sinks and the window is visible, so this does not
extend the context or the model's memory; facts that fell out of the window are forgotten.
Models not trained with a dedicated sink token need about four sinks (one or two do not fully
recover). The paper's streaming mode also re-rotates the cached keys at every step.

Implementation notes. Visibility is ``j <= i`` and (``j < n_sink`` or ``i - j < window``),
the causal mask of :class:`~attnlab.attention.sliding_window.SlidingWindow` plus the
sinks; the cache is a :class:`~attnlab.attention.cache.CompositeCache` of a growing
:class:`~attnlab.attention.cache.KVCache` for the sinks and a
:class:`~attnlab.attention.cache.RingKVCache` for the rest. Keys are cached *un-rotated* (the
class sets ``cache_unrotated_keys``) and rotated at read time, because that is what lets the
positions be chosen then:

* ``reindex_positions=False``: rotate with the true positions. Decoding equals the full
  forward pass exactly. This is the mode for training and for tests.
* ``reindex_positions=True``: the paper's streaming mode. Positions are the slots inside the
  cache, so cache tokens 0-3 and 6-8 decoding token 9 get positions 0-7 and the rotation
  never leaves the range the model was trained on, however long the stream runs. Without a
  cache (a plain full forward) the true positions are used. For a single-token step the
  largest position is fewer than ``n_sink + window``; a prefill chunk longer than the window
  also gets contiguous slots, so it can exceed that.

``last_key_positions`` holds the key positions the latest call rotated with; it is
diagnostic only (a plain tensor attribute, not a buffer, so ``.to()`` does not move it).

Knowledge-base note: ``knowledge_base/notes/attention-sinks.md``.
Primary source: Xiao et al., "Efficient Streaming Language Models with Attention Sinks",
arXiv:2309.17453.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from attnlab.attention.base import MixerConfig
from attnlab.attention.cache import Cache, CompositeCache, KVCache, RingKVCache
from attnlab.attention.core import build_mask
from attnlab.attention.mha import MHA
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


@register_mixer("streaming_sink")
class StreamingSink(MHA):
    """Causal attention over ``n_sink`` initial tokens plus the last ``window`` positions.

    Args:
        n_sink: number of initial tokens kept for good (the paper uses 4; 0 gives a plain
            sliding window).
        window: each query reads its last ``window`` positions (itself included), plus the
            sinks.
        reindex_positions: rotate with slot positions inside the cache instead of true
            positions (see the module docstring).
        **mha_kwargs: the options of :class:`~attnlab.attention.mha.MHA` (``sink_logit``,
            ``qk_norm``, ``logit_scale``, ``impl``, and any added later), forwarded as they are.

    Uses ``cfg.n_kv_heads`` key/value heads. Projections and the attention itself are inherited
    from :class:`~attnlab.attention.mha.MHA`; like :class:`SlidingWindow` this class only
    overrides the cache, mask and rotation-position hooks (it is not a ``SlidingWindow``
    subclass because its cache is a different type).
    """

    cache_unrotated_keys = True

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        n_sink: int = 4,
        window: int = 256,
        reindex_positions: bool = False,
        **mha_kwargs: Any,
    ) -> None:
        if n_sink < 0:
            raise ValueError(f"n_sink must be non-negative, got {n_sink}")
        if window < 1:
            raise ValueError(f"window must be at least 1, got {window}")
        super().__init__(cfg, pos, layer_idx, **mha_kwargs)
        self.n_sink = n_sink
        self.window = window
        self.reindex_positions = reindex_positions
        self.last_key_positions: Tensor = torch.empty(0, dtype=torch.long)

    def _cache_step(
        self, k: Tensor, v: Tensor, positions: Tensor, cache: Cache
    ) -> tuple[Tensor, Tensor, Tensor]:
        assert isinstance(cache, CompositeCache), "StreamingSink needs a CompositeCache"
        sink, recent = cache.parts["sink"], cache.parts["recent"]
        assert isinstance(sink, KVCache) and isinstance(recent, RingKVCache)
        # The first n_sink tokens of the stream go to the sink cache, the rest to the ring;
        # a chunk may straddle the boundary.
        n_to_sink = min(k.shape[-2], max(self.n_sink - sink.length, 0))
        if n_to_sink:
            sink.append(k[..., :n_to_sink, :], v[..., :n_to_sink, :])
        keys, values, key_pos = [], [], []
        if sink.k is not None and sink.v is not None:
            keys.append(sink.k)
            values.append(sink.v)
            key_pos.append(torch.arange(sink.length, device=k.device))
        if k.shape[-2] > n_to_sink:
            ring_k, ring_v, ring_pos = recent.append(k[..., n_to_sink:, :], v[..., n_to_sink:, :])
            assert ring_v is not None
            keys.append(ring_k)
            values.append(ring_v)
            key_pos.append(ring_pos + self.n_sink)  # the ring counts from the first non-sink token
        cache.length = sink.length + recent.length
        return torch.cat(keys, dim=-2), torch.cat(values, dim=-2), torch.cat(key_pos)

    def _mask(self, q_pos: Tensor, k_pos: Tensor) -> Tensor:
        return build_mask(q_pos, k_pos, window=self.window, n_sink=self.n_sink)

    def _rotation_positions(
        self, q_pos: Tensor, k_pos: Tensor, cache: Cache | None
    ) -> tuple[Tensor, Tensor]:
        if self.reindex_positions and cache is not None:
            # The cache holds a gapped set of tokens; number them by slot. The queries are the
            # newest tokens, so they occupy the last `len(q_pos)` slots.
            n_keys = k_pos.shape[0]
            k_pos = torch.arange(n_keys, device=k_pos.device)
            q_pos = k_pos[n_keys - q_pos.shape[0] :]
        self.last_key_positions = k_pos
        return q_pos, k_pos

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> CompositeCache:
        return CompositeCache(parts={"sink": KVCache(), "recent": RingKVCache(window=self.window)})

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``2 * H_kv * d * (min(T, n_sink) + min(max(T - n_sink, 0), W)) * B * element size``."""
        elsize = torch.empty((), dtype=dtype).element_size()
        held = min(context_len, self.n_sink) + min(max(context_len - self.n_sink, 0), self.window)
        return 2 * self.n_kv_heads * self.cfg.head_dim * held * batch * elsize
