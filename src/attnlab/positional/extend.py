"""``extend_context``: turn a trained RoPE model into a longer-context one, in place.

The four extension methods are RoPE subclasses, so extending a model is a swap of its positional
scheme: every layer that rotates with plain RoPE gets the chosen subclass, built with the same
base. Nothing else changes, so the weights stay valid and no layer is rebuilt. (Multi-head latent
attention also rotates through the model's scheme, on its small decoupled key of ``rope_dim``
numbers, so the swap extends that key too; the frequencies are then computed over that width.
Only that decoupled rotary term is rotated, so YaRN's attention temperature, which acts through
the rotation, is partial on MLA: it scales ``q_r . k_r`` and leaves ``q_c . k_c`` alone.)

The model's config is updated as well, so a checkpoint saved after extending rebuilds the
extended model: ``cfg.positional`` and ``cfg.positional_kwargs`` name the new scheme and its
arguments, and ``cfg.max_seq_len`` is raised to the new reach.

:func:`apply_transforms` runs a list of such transforms, written as plain dicts so a run config
can carry them: ``{"name": "extend_context", "method": ..., "scale": ..., "original_len": ...}``
and ``{"name": "drope", "qk_norm": ...}`` (see ``drope.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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


def apply_transforms(model: DecoderLM, specs: Sequence[Mapping[str, Any]]) -> DecoderLM:
    """Apply each transform in ``specs``, in order, to ``model`` and return it.

    A spec is a dict with a ``"name"``:

    * ``{"name": "drope", "qk_norm": bool}``: :func:`~attnlab.positional.drope.drop_positional`
      (``qk_norm`` defaults to ``False``).
    * ``{"name": "extend_context", "method": ..., "scale": ..., "original_len": ...}``:
      :func:`extend_context`; any further keys go to it as scheme arguments.

    The specs are not modified. Raises ``ValueError`` for a missing or unknown name, a missing
    required key or an unexpected key.
    """
    from attnlab.positional.drope import drop_positional  # imported here: see TYPE_CHECKING

    for index, raw in enumerate(specs):
        spec = dict(raw)
        name = spec.pop("name", None)
        if not isinstance(name, str):
            raise ValueError(f"transform {index} needs a string 'name' key, got {raw!r}")
        if name == "drope":
            qk_norm = spec.pop("qk_norm", False)
            if not isinstance(qk_norm, bool):
                raise ValueError(
                    f"transform 'drope': qk_norm must be true or false, got {qk_norm!r}"
                )
            if spec:
                raise ValueError(
                    f"transform 'drope' got unexpected keys {sorted(spec)}; it takes only qk_norm"
                )
            drop_positional(model, qk_norm=qk_norm)
        elif name == "extend_context":
            missing = [key for key in ("method", "scale", "original_len") if key not in spec]
            if missing:
                raise ValueError(
                    f"transform 'extend_context' needs {missing[0]!r} (missing {missing})"
                )
            extend_context(
                model,
                spec.pop("method"),
                scale=spec.pop("scale"),
                original_len=spec.pop("original_len"),
                **spec,
            )
        else:
            raise ValueError(f"unknown transform {name!r}; choose from ['drope', 'extend_context']")
    return model
