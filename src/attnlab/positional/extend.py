"""``extend_context``: turn a trained RoPE model into a longer-context one, in place.

The four extension methods are RoPE subclasses, so extending a model is a swap of its positional
scheme: every layer that rotates with plain RoPE gets the chosen subclass, built with the same
base. Nothing else changes, so the weights stay valid and no layer is rebuilt. (Multi-head latent
attention also rotates through the model's scheme, on its small decoupled key of ``rope_dim``
numbers, so the swap extends that key too; the frequencies are then computed over that width.)

The model's config is updated as well, so a checkpoint saved after extending rebuilds the
extended model: ``cfg.positional`` and ``cfg.positional_kwargs`` name the new scheme and its
arguments, and ``cfg.max_seq_len`` is raised to the new reach.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from attnlab.positional.registry import build_positional
from attnlab.positional.rope import RoPE

if TYPE_CHECKING:  # a runtime import is circular: the decoder imports this package
    from attnlab.models.decoder import DecoderLM

Method = Literal["pi", "ntk", "dynamic_ntk", "yarn"]

_SCHEME_NAMES: dict[str, str] = {
    "pi": "rope_pi",
    "ntk": "rope_ntk",
    "dynamic_ntk": "rope_dynamic_ntk",
    "yarn": "rope_yarn",
}


def extend_context(
    model: DecoderLM, method: Method, *, scale: float, original_len: int, **kwargs: Any
) -> DecoderLM:
    """Swap every RoPE layer of ``model`` for the ``method`` scheme and return the model.

    Args:
        model: a model whose layers use RoPE (plain or an earlier extension).
        method: ``"pi"``, ``"ntk"``, ``"dynamic_ntk"`` or ``"yarn"``.
        scale: ``s = L' / L``, the factor by which the context grows.
        original_len: ``L``, the length the model was trained on.
        **kwargs: extra scheme arguments (YaRN's ``alpha`` and ``beta``).

    Each new scheme keeps the ``base`` of the one it replaces. ``model.cfg.max_seq_len`` becomes
    ``max(current, int(original_len * scale))``. Raises ``ValueError`` for an unknown method or
    if no layer uses RoPE.
    """
    try:
        new_name = _SCHEME_NAMES[method]
    except KeyError:
        raise ValueError(
            f"unknown extension method {method!r}; choose from {sorted(_SCHEME_NAMES)}"
        ) from None

    old_by_name: dict[str, RoPE] = {}
    for block in model.block_list:
        if isinstance(block.mixer.pos, RoPE):
            old_by_name.setdefault(block.mixer.pos.name, block.mixer.pos)
    if not old_by_name:
        raise ValueError("extend_context needs a model with a RoPE layer; none found")

    cfg = model.cfg
    max_seq_len = max(cfg.max_seq_len, int(original_len * scale))
    scheme_kwargs: dict[str, Any] = {}
    for old_name, old in old_by_name.items():
        scheme_kwargs = {"scale": scale, "original_len": original_len, "base": old.base, **kwargs}
        new = build_positional(
            new_name,
            d_model=old.d_model,
            n_heads=old.n_heads,
            head_dim=old.head_dim,
            max_seq_len=max_seq_len,
            **scheme_kwargs,
        )
        model.replace_positional(old_name, new)

    cfg.positional = new_name
    cfg.positional_kwargs = scheme_kwargs
    cfg.max_seq_len = max_seq_len
    return model
