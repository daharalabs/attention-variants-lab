"""Multi-head, grouped-query and multi-query softmax attention.

One module covers the whole family because the three differ in a single number, how many
key/value heads ``H_kv`` the ``H`` query heads share:

* ``mha``  ``H_kv = H``: every query head has its own keys and values.
* ``gqa``  ``1 <= H_kv <= H``, ``H`` a multiple of ``H_kv``: each group of ``H / H_kv`` query
  heads shares one key/value head. ``H_kv = H`` reproduces ``mha``, ``H_kv = 1`` is ``mqa``.
* ``mqa``  ``H_kv = 1``: all query heads share a single key and value head.

The problem they answered: decoding one token at a time re-reads every cached key and value,
so inference speed is bounded by memory bandwidth, and multi-head attention stores
``2 * H * d`` numbers per token per layer. Sharing key/value heads divides that cache by
``H / H_kv``.

The cost they introduced: fewer distinct keys and values means less capacity, so quality drops
slightly for GQA and more for MQA (which also trains less stably); the saving is in the cache
and the bandwidth, not in the attention FLOPs, which stay ``O(T^2 d H)``.

:class:`MHA` is the shared softmax-attention implementation that other mixers in this lab
subclass (sliding window, sparse patterns, gated attention and so on); it is not registered
itself. By default the cache holds *rotated* keys, so decoding never re-rotates the past; a
subclass that must re-index positions (StreamingLLM) sets ``cache_unrotated_keys`` instead.

Extending ``MHA``
-----------------

A softmax-attention variant is a subclass that changes one or two of the hooks and flags below
and inherits the rest of :meth:`MHA.forward` (projections, positional scheme, cache plumbing,
``W_o``). Each hook has a default, so a subclass overrides only what it changes::

    hook or option                  what it controls                          default
    ------------------------------  ----------------------------------------  ------------------
    _cache_step, init_cache,        what is cached and what the query reads   grow a KVCache
      cache_bytes                   (override all three together)
    _mask(q_pos, k_pos)             which keys a query may read, from         causal
                                    positions alone; [Tq, Tk] or [H, Tq, Tk]
    _refine_mask(q, keys, bias,     narrows that mask using the scores or     identity
      mask, *, x, q_pos, cache)     learned parameters; may write its own
                                    cache (DSA's indexer keys)
    _rotation_positions +           the positions queries and keys rotate     true positions,
      cache_unrotated_keys          with; the two change together (__init__   keys rotated
                                    raises TypeError otherwise)               before caching
    _attend + _softmax_scale        how q, keys and values become head        one softmax
                                    outputs (not called under a "bias"        attention
                                    positional scheme, which needs weights)
    sink_logit, qk_norm,            constructor options of every MHA mixer    all off, scale 1.0,
      logit_scale, impl,                                                      "reference"
      output_gate
    kv_heads_rule,                  how many key/value heads (mha, gqa, mqa)  "cfg", False
      require_grouping

Which mixer overrides what::

    mixer                  overrides
    ---------------------  -------------------------------------------------------------
    sliding_window         _cache_step, init_cache, cache_bytes (a ring), _mask
    sliding_window_sink    as sliding_window, with sink_logit switched on
    streaming_sink         _cache_step, init_cache, cache_bytes, _mask,
                           _rotation_positions, cache_unrotated_keys = True
    sparse_strided,        _mask
      sparse_fixed
    topk                   _refine_mask (keeps each query's top-k causal scores)
    moba                   _refine_mask (own block plus the best-scoring past blocks)
    dsa                    _cache_step, init_cache, cache_bytes (KV cache plus an indexer
                           key cache), _refine_mask (the lightning indexer; sets aux_loss)
    diff                   _attend (two softmax maps, subtracted)
    gated_attention        output_gate switched on (no override)

Every subclass accepts ``**mha_kwargs`` and forwards them to :meth:`MHA.__init__`, so a new
option added here reaches every subclass without editing each one; the registry-wide
``logit_scale`` contract test relies on this. A subclass may fix an option (``gated_attention``
turns ``output_gate`` on, ``sliding_window_sink`` turns ``sink_logit`` on) by setting it before
forwarding. ``_refine_mask`` is the one hook that may write to the cache: DSA appends the new
indexer keys to its own part of the :class:`~attnlab.attention.cache.CompositeCache` there.

Knowledge-base notes: ``knowledge_base/notes/scaled-dot-product-mha.md``,
``knowledge_base/notes/mqa.md``, ``knowledge_base/notes/gqa.md``.
Primary sources: Vaswani et al., "Attention Is All You Need", arXiv:1706.03762; Shazeer,
"Fast Transformer Decoding: One Write-Head is All You Need", arXiv:1911.02150; Ainslie et al.,
"GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints",
arXiv:2305.13245.
"""

from __future__ import annotations

import math
from typing import ClassVar, Literal

import torch
from torch import Tensor, nn

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import Cache, KVCache
from attnlab.attention.core import build_mask, softmax_attention
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


class MHA(Mixer):
    """Softmax attention with ``H`` query heads and ``H_kv`` shared key/value heads.

    Args:
        sink_logit: add a learned per-head scalar (initialised to 0) to every softmax
            denominator, so a head can attend to "nothing".
        qk_norm: RMS-normalise each query and key head (learned gain, initialised to 1) before
            the rotation.
        logit_scale: a factor on the query-key logits, on top of the usual ``head_dim ** -0.5``
            (an inverse temperature; ``1.0`` changes nothing, and a positional score bias is
            added after it). Not a weight: DroPE tunes one value per target length.
        impl: ``"reference"`` (explicit softmax) or ``"sdpa"`` (PyTorch's fused kernel; not
            available with ``sink_logit`` or a score-bias positional scheme).
        output_gate: multiply the merged head outputs elementwise by ``sigmoid(x W_gate)``
            before ``W_o`` (``W_gate``: ``d_model -> H * d``, no bias; see
            :mod:`attnlab.attention.gated_attention`). Off by default, which leaves the
            computation and the parameters unchanged.

    Class attribute ``kv_heads_rule`` fixes ``H_kv``: ``"cfg"`` uses ``cfg.n_kv_heads``,
    ``"all"`` uses ``cfg.n_heads`` and ``"one"`` uses 1. Class attribute ``require_grouping``
    makes building raise unless ``H_kv < H``; only :class:`GQA` sets it, so every other
    ``"cfg"``-rule mixer built on this class may use ``n_kv_heads == n_heads``.
    """

    accepts = frozenset({"none", "rotary", "bias"})
    cache_kind = "kv"
    kv_heads_rule: ClassVar[Literal["cfg", "all", "one"]] = "cfg"
    require_grouping: ClassVar[bool] = False
    # False: keys are rotated once, before they enter the cache, so decoding never re-rotates
    # the past. True: the cache holds un-rotated keys and every call rotates the keys it reads
    # with the positions from `_rotation_positions` (needed to re-index positions).
    cache_unrotated_keys: ClassVar[bool] = False

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        sink_logit: bool = False,
        qk_norm: bool = False,
        logit_scale: float = 1.0,
        impl: Literal["reference", "sdpa"] = "reference",
        output_gate: bool = False,
    ) -> None:
        super().__init__(cfg, pos, layer_idx)
        if not (math.isfinite(logit_scale) and logit_scale > 0):
            raise ValueError(f"logit_scale must be positive and finite, got {logit_scale}")
        self.logit_scale = float(logit_scale)
        self.n_kv_heads = {"cfg": cfg.n_kv_heads, "all": cfg.n_heads, "one": 1}[self.kv_heads_rule]
        if cfg.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads={cfg.n_heads} must be a multiple of n_kv_heads={self.n_kv_heads}"
            )
        if self.require_grouping and self.n_kv_heads == cfg.n_heads:
            raise ValueError(
                f"mixer 'gqa' needs n_kv_heads < n_heads, got n_kv_heads={self.n_kv_heads} "
                f"with n_heads={cfg.n_heads} (an unset n_kv_heads counts as n_heads): that is "
                "full multi-head attention, so set n_kv_heads below n_heads or use 'mha'"
            )
        if (
            type(self)._rotation_positions is not MHA._rotation_positions
            and pos.kind == "rotary"
            and not self.cache_unrotated_keys
        ):
            raise TypeError(
                f"{type(self).__name__} overrides _rotation_positions but keeps "
                "cache_unrotated_keys = False: keys would be rotated at their true positions "
                "before they are cached while queries are rotated at the re-indexed ones, which "
                "gives silently wrong rotary scores. Set cache_unrotated_keys = True so keys "
                "are rotated at read time with the same re-indexed positions."
            )
        self.impl = impl
        d = cfg.head_dim
        self.W_q = nn.Linear(cfg.d_model, cfg.n_heads * d, bias=False)
        self.W_k = nn.Linear(cfg.d_model, self.n_kv_heads * d, bias=False)
        self.W_v = nn.Linear(cfg.d_model, self.n_kv_heads * d, bias=False)
        self.W_o = nn.Linear(cfg.n_heads * d, cfg.d_model, bias=False)
        self.W_gate: nn.Linear | None = (
            nn.Linear(cfg.d_model, cfg.n_heads * d, bias=False) if output_gate else None
        )
        self.sink_logit: nn.Parameter | None = (
            nn.Parameter(torch.zeros(cfg.n_heads)) if sink_logit else None
        )
        self.q_norm: nn.RMSNorm | None = None
        self.k_norm: nn.RMSNorm | None = None
        if qk_norm:
            self.enable_qk_norm()

    def enable_qk_norm(self) -> None:
        """Add per-head RMSNorm on q and k (gains 1) to an already built mixer."""
        d = self.cfg.head_dim
        like = self.W_q.weight
        self.q_norm = nn.RMSNorm(d, eps=1e-6, device=like.device, dtype=like.dtype)
        self.k_norm = nn.RMSNorm(d, eps=1e-6, device=like.device, dtype=like.dtype)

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
        if not self.cache_unrotated_keys:
            k = self.pos.rotate(k, positions)

        if cache is None:
            keys, values, k_positions = k, v, positions
        else:
            keys, values, k_positions = self._cache_step(k, v, positions, cache)
        mask = self._mask(positions, k_positions)
        rot_q_pos, rot_k_pos = self._rotation_positions(positions, k_positions, cache)
        q = self.pos.rotate(q, rot_q_pos)
        if self.cache_unrotated_keys:
            keys = self.pos.rotate(keys, rot_k_pos)
        bias = self.pos.score_bias(q, rot_q_pos, rot_k_pos)
        mask = self._refine_mask(q, keys, bias, mask, x=x, q_pos=rot_q_pos, cache=cache)
        sink = self.sink_logit
        if self.pos.kind == "bias":
            out, weights = softmax_attention(
                q,
                keys,
                values,
                mask=mask,
                bias=bias,
                scale=self._softmax_scale(),
                sink_logit=sink,
                return_weights=True,
                impl=self.impl,
            )
            extra = self.pos.value_term(weights, rot_q_pos, rot_k_pos)
            if extra is not None:
                out = out + extra
        else:
            out = self._attend(q, keys, values, mask, bias, sink)
        merged = out.transpose(1, 2).reshape(B, T, -1)
        if self.W_gate is not None:
            # Sigmoid in at least float32 (bf16 safety; float64 stays float64), cast back.
            gate = torch.sigmoid(self.W_gate(x).to(torch.promote_types(x.dtype, torch.float32)))
            merged = merged * gate.to(merged.dtype)
        return self.W_o(merged), cache

    def _attend(
        self,
        q: Tensor,
        keys: Tensor,
        values: Tensor,
        mask: Tensor,
        bias: Tensor | None,
        sink: Tensor | None,
    ) -> Tensor:
        """Hook: turn the final ``q``, ``keys``, ``values`` into per-head outputs.

        The default is one softmax attention, ``[B, H, Tq, d]``. A mixer that combines several
        attention maps (differential attention) overrides it; the result is merged over its
        heads and fed to ``W_o``, so ``H_out * d_out`` must equal ``n_heads * head_dim``.

        Use ``self._softmax_scale()`` (``logit_scale * head_dim ** -0.5``) in every softmax map, so
        the ``logit_scale`` option reaches an override too.

        Not called with a ``"bias"`` positional scheme: that path needs the attention weights
        for the scheme's value term, so such a mixer cannot override this hook.
        """
        return softmax_attention(
            q,
            keys,
            values,
            mask=mask,
            bias=bias,
            scale=self._softmax_scale(),
            sink_logit=sink,
            impl=self.impl,
        )

    def _softmax_scale(self) -> float:
        """The softmax scale ``logit_scale * head_dim ** -0.5``, shared by every attention map."""
        return self.logit_scale * self.cfg.head_dim**-0.5

    def _cache_step(
        self, k: Tensor, v: Tensor, positions: Tensor, cache: Cache
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Hook: store the new keys and values; return ``(keys, values, key_positions)``.

        Only called when :meth:`forward` was given a cache; with no cache ``forward`` uses the
        chunk's own keys, values and positions and never calls this.

        ``k`` is already rotated unless the class sets ``cache_unrotated_keys``.

        ``key_positions`` are the absolute positions of the returned keys. The default grows a
        :class:`KVCache`; subclasses with another cache layout override this and
        :meth:`init_cache` and inherit :meth:`forward`.
        """
        assert isinstance(cache, KVCache), f"{type(self).__name__} needs a KVCache"
        keys, values = cache.append(k, v)
        assert values is not None
        return keys, values, torch.arange(cache.length, device=k.device)

    def _mask(self, q_pos: Tensor, k_pos: Tensor) -> Tensor:
        """Hook: bool, True where a query may read a key (default: causal).

        ``[Tq, Tk]``, or ``[H, Tq, Tk]`` for a pattern that differs per query head; it is
        built from positions alone, so it cannot depend on the scores (see
        :meth:`_refine_mask` for that).
        """
        return build_mask(q_pos, k_pos)

    def _refine_mask(
        self,
        q: Tensor,
        keys: Tensor,
        bias: Tensor | None,
        mask: Tensor,
        *,
        x: Tensor | None = None,
        q_pos: Tensor | None = None,
        cache: Cache | None = None,
    ) -> Tensor:
        """Hook: narrow ``mask`` using the scores themselves; the default returns it unchanged.

        Called with the final rotated ``q [B, H, Tq, d]``, ``keys [B, H_kv, Tk, d]``, the
        positional ``bias`` (or ``None``) and the position-only ``mask`` from :meth:`_mask`.
        A mixer whose selection of keys depends on the content (top-k) returns a bool mask
        broadcastable to ``[B, H, Tq, Tk]`` that is a subset of ``mask``; softmax then runs
        over the selected keys only.

        ``x [B, Tq, d_model]`` (the layer input), ``q_pos`` (the positions the queries were
        rotated with) and ``cache`` (the layer cache after :meth:`_cache_step`, or ``None``) are
        passed for a selection that has parameters of its own, such as a learned indexer with
        its own key cache; a selection computed from ``q``, ``keys`` and ``bias`` ignores them.
        """
        return mask

    def _rotation_positions(
        self, q_pos: Tensor, k_pos: Tensor, cache: Cache | None
    ) -> tuple[Tensor, Tensor]:
        """Hook: the positions queries and keys are rotated (and score-biased) with.

        Called after :meth:`_cache_step` with the true query positions and the true positions of
        the returned keys. The default returns both unchanged; a mixer whose cache is not
        contiguous can return re-indexed positions instead (StreamingLLM). The mask is always
        built from the true positions, never from these.

        Only the queries and the score bias see these positions unless the class also sets
        ``cache_unrotated_keys = True``: otherwise the keys were already rotated at their true
        positions before they were cached, and the queries would be rotated at different ones.
        The two must change together, so :meth:`__init__` raises ``TypeError`` for a rotary
        scheme when a subclass overrides this hook and leaves ``cache_unrotated_keys`` False.
        """
        return q_pos, k_pos

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> Cache:
        return KVCache()

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``2 * H_kv * d * T * B * element size`` (keys and values)."""
        elsize = torch.empty((), dtype=dtype).element_size()
        return 2 * self.n_kv_heads * self.cfg.head_dim * context_len * batch * elsize


@register_mixer("mha")
class StandardMHA(MHA):
    """Multi-head attention: always ``H_kv = n_heads`` (ignores ``cfg.n_kv_heads``)."""

    kv_heads_rule = "all"


@register_mixer("gqa")
class GQA(MHA):
    """Grouped-query attention: ``H_kv = cfg.n_kv_heads``, which must divide ``n_heads``.

    ``n_kv_heads`` must be smaller than ``n_heads``: with equal values there is no grouping
    and the model would silently be MHA under a GQA label, so building it raises
    ``ValueError`` (use ``"mha"`` for full heads).
    """

    kv_heads_rule = "cfg"
    require_grouping = True


@register_mixer("mqa")
class MQA(MHA):
    """Multi-query attention: a single shared key/value head."""

    kv_heads_rule = "one"
