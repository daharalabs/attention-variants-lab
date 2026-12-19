"""Shared test configuration for every registered mixer (a plain module, no pytest imports).

``tests/conftest.py`` re-exports these names, and ``scripts/make_goldens.py`` imports them
directly (it cannot import a conftest). Every mixer added to the lab opts in here:
``test_every_mixer_has_test_kwargs`` fails until its entry exists.
"""

from __future__ import annotations

from typing import Any

from attnlab.attention.base import Mixer

# Small keyword arguments per registered mixer. Test sequences are T = 13 tokens, so windows,
# chunks and blocks are chosen small enough (for example 4) that T crosses their boundaries
# without being a multiple of them. Each mixer's task adds its own entry.
MIXER_TEST_KWARGS: dict[str, dict[str, Any]] = {
    "mha": {},
    "gqa": {},
    "mqa": {},
}


def positional_for(mixer_class: type[Mixer]) -> str:
    """The positional scheme a "for every mixer" test pairs with ``mixer_class``.

    RoPE when the mixer applies rotary positions itself, otherwise no positional encoding.
    """
    return "rope" if "rotary" in mixer_class.accepts else "nope"
