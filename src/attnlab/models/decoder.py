"""The decoder language model: tied embeddings, a stack of pre-norm blocks, a final RMSNorm.

Every layer holds one token mixer chosen by name, so the same model code runs standard
attention, a sliding window, a recurrence or a hybrid of them. The model owns the pieces a
mixer cannot: embedding the tokens, adding an additive positional embedding, summing the
auxiliary losses, and building one cache per layer for generation.

Positional schemes are shared: one instance per distinct name, so a length-extension method
swaps a single module (:meth:`DecoderLM.replace_positional`), except schemes that keep
separate parameters per layer, which get one instance per layer.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import attnlab.positional  # noqa: F401  (imports every scheme module, which registers it)
from attnlab.attention.cache import Cache
from attnlab.models.config import ModelConfig
from attnlab.models.layers import Block, RMSNorm
from attnlab.positional.base import PositionalScheme
from attnlab.positional.registry import build_positional


@dataclass
class ModelOutput:
    """Result of :meth:`DecoderLM.forward`.

    ``aux_loss`` is the sum of the mixers' non-``None`` auxiliary losses (``None`` if no
    mixer reported one); ``caches`` is the list passed in (updated in place), or ``None``.
    """

    logits: Tensor
    aux_loss: Tensor | None
    caches: list[Cache] | None


class DecoderLM(nn.Module):
    """Decoder-only language model whose layers are configured by a :class:`ModelConfig`."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.positionals = nn.ModuleDict()  # shared schemes by name (per-layer ones live in mixers)

        blocks: list[Block] = []
        for layer_idx, spec in enumerate(cfg.layer_specs()):
            pos = self._positional_for(spec.positional, layer_idx)
            blocks.append(Block(cfg, spec, pos, layer_idx))
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self._init_weights()

    @property
    def block_list(self) -> list[Block]:
        """The layers as a typed list (``self.blocks`` is an untyped ``ModuleList``)."""
        return cast("list[Block]", list(self.blocks))

    def _positional_for(self, name: str, layer_idx: int) -> PositionalScheme:
        """The scheme for a layer: the shared instance, or a fresh one if it is per-layer."""
        cfg = self.cfg
        if name in self.positionals:
            scheme = self.positionals[name]
            assert isinstance(scheme, PositionalScheme)
            return scheme
        kwargs = cfg.positional_kwargs if name == cfg.positional else {}
        scheme = build_positional(
            name,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            head_dim=cfg.resolved_head_dim(),
            max_seq_len=cfg.max_seq_len,
            **kwargs,
        )
        if not scheme.per_layer:
            self.positionals[name] = scheme
        return scheme

    def _init_weights(self) -> None:
        """Normal(0, init_std) for every matrix; output projections scaled by 1/sqrt(2 L).

        Each block adds two sub-layer outputs to the residual stream, so scaling the output
        projection of the mixer (``W_o``) and of the feed-forward (``W_2``) keeps the stream's
        variance from growing with depth (GPT-2 convention). The contract: every mixer exposes
        its output projection as an ``nn.Linear`` attribute named ``W_o``; a mixer without one
        raises ``AttributeError`` rather than silently skipping the scaling.

        Positional schemes own their initialisation (a learned table keeps its own
        ``N(0, 0.02)``, the T5 bias table stays at zero), so every module inside a
        :class:`PositionalScheme` is left alone.
        """
        std = self.cfg.init_std
        scheme_modules = {
            id(inner)
            for scheme in self.modules()
            if isinstance(scheme, PositionalScheme)
            for inner in scheme.modules()
        }
        for module in self.modules():
            if id(module) in scheme_modules:
                continue
            if isinstance(module, nn.Linear | nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
        residual_std = std / math.sqrt(2 * self.cfg.n_layers)
        for block in self.block_list:
            mixer_out = getattr(block.mixer, "W_o", None)
            if not isinstance(mixer_out, nn.Linear):
                raise AttributeError(
                    f"{type(block.mixer).__name__} must expose its output projection as an "
                    "nn.Linear attribute named W_o (the model scales it at init)"
                )
            for projection in (mixer_out, block.ffn.W_2):
                nn.init.normal_(projection.weight, mean=0.0, std=residual_std)

    def _additive_scheme(self) -> PositionalScheme | None:
        """The shared scheme the model adds to the embeddings, if there is one."""
        for scheme in self.positionals.values():
            assert isinstance(scheme, PositionalScheme)
            if scheme.kind == "additive":
                return scheme
        return None

    def forward(
        self,
        idx: Tensor,
        *,
        caches: list[Cache] | None = None,
        positions: Tensor | None = None,
    ) -> ModelOutput:
        """Logits ``[B, T, vocab]`` for token ids ``idx [B, T]``.

        With ``caches`` (from :meth:`init_caches`) the call continues the sequence they hold:
        ``positions`` default to ``arange(start, start + T)`` where ``start`` is the number of
        tokens already seen. Without caches it is a plain full forward starting at 0.
        """
        T = idx.shape[1]
        if positions is None:
            start = 0 if caches is None else caches[0].length
            positions = torch.arange(start, start + T, device=idx.device)

        h = self.tok_emb(idx)
        additive = self._additive_scheme()
        if additive is not None:
            h = h * additive.embedding_scale
            extra = additive.embed(positions)
            if extra is not None:
                h = h + extra.to(h.dtype)

        for i, block in enumerate(self.block_list):
            h, _ = block(h, positions, None if caches is None else caches[i])
        h = self.final_norm(h)
        logits = F.linear(h, self.tok_emb.weight)  # tied output head

        aux: Tensor | None = None
        for block in self.block_list:
            layer_aux = block.mixer.aux_loss
            if layer_aux is not None:
                aux = layer_aux if aux is None else aux + layer_aux
        return ModelOutput(logits=logits, aux_loss=aux, caches=caches)

    def init_caches(self, batch: int, device: torch.device, dtype: torch.dtype) -> list[Cache]:
        """One empty cache per layer."""
        return [block.mixer.init_cache(batch, device, dtype) for block in self.block_list]

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """Analytical cache size of the whole model after ``context_len`` tokens."""
        return sum(block.mixer.cache_bytes(context_len, dtype, batch) for block in self.block_list)

    @torch.no_grad()
    def generate(self, idx: Tensor, max_new_tokens: int) -> Tensor:
        """Greedy decoding with caches: ``[B, T]`` -> ``[B, T + max_new_tokens]``."""
        if max_new_tokens <= 0:
            return idx
        dtype = self.tok_emb.weight.dtype
        caches = self.init_caches(idx.shape[0], idx.device, dtype)
        out = self(idx, caches=caches)  # prefill the prompt in one pass
        generated = [idx]
        for step in range(max_new_tokens):
            nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(nxt)
            if step < max_new_tokens - 1:  # the last token is returned, not fed back
                out = self(nxt, caches=caches)
        return torch.cat(generated, dim=1)

    def num_params(self) -> int:
        """Number of distinct parameters (the tied embedding counts once)."""
        return sum(p.numel() for p in self.parameters())

    def num_embedding_params(self) -> int:
        """Parameters that only look tokens or positions up: the token embedding plus any table.

        The token embedding is tied to the output head, so it counts once. A positional scheme
        the model adds to the embeddings (``kind == "additive"``, such as the learned table)
        counts as embedding, as position embeddings do in the usual "non-embedding parameters"
        figure. Relative-bias tables (T5, Shaw, ALiBi) act inside the layers, so they count as
        non-embedding, like everything inside a block.
        """
        count = self.tok_emb.weight.numel()
        for scheme in self.positionals.values():
            assert isinstance(scheme, PositionalScheme)
            if scheme.kind == "additive":
                count += sum(p.numel() for p in scheme.parameters())
        return count

    def num_non_embedding_params(self) -> int:
        """:meth:`num_params` minus :meth:`num_embedding_params`: the layers and final norm.

        This is the count the "about 30M" model size refers to; results report both counts.
        """
        return self.num_params() - self.num_embedding_params()

    def softmax_impls(self) -> list[str]:
        """Sorted distinct softmax implementations (``"reference"``, ``"sdpa"``) the layers use.

        Read from each mixer's ``impl`` attribute. A mixer without one (MLA, NSA, CSA and the
        recurrent mixers) always runs the reference softmax or no softmax, and adds nothing, so
        a model of only such mixers returns ``[]``. The results JSON records this list: GPU
        speeds compare fairly only between runs that used the same implementation.
        """
        impls = {getattr(block.mixer, "impl", None) for block in self.block_list}
        return sorted(i for i in impls if isinstance(i, str))

    def replace_positional(self, old_name: str, new_scheme: PositionalScheme) -> None:
        """Swap the scheme named ``old_name`` for ``new_scheme`` in every layer using it.

        Rebinds the model's own reference and each affected ``mixer.pos`` (a per-layer scheme
        is deep-copied once per layer). Raises ``ValueError`` if no layer uses ``old_name``.
        """
        affected = [b.mixer for b in self.block_list if b.mixer.pos.name == old_name]
        if not affected:
            raise ValueError(f"no layer uses positional scheme {old_name!r}")
        if old_name in self.positionals:
            del self.positionals[old_name]
        if not new_scheme.per_layer:
            self.positionals[new_scheme.name] = new_scheme
        for mixer in affected:
            mixer.pos = new_scheme if not new_scheme.per_layer else copy.deepcopy(new_scheme)
