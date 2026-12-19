"""Positional schemes: NoPE, RoPE, sinusoidal, learned, ALiBi, T5 relative bias and Shaw, plus
the RoPE length-extension schemes ``rope_pi``, ``rope_ntk``, ``rope_dynamic_ntk`` and
``rope_yarn``, which ``extend_context`` swaps into a trained model, and DroPE
(``drop_positional``), which removes the rotation instead.

Schemes are kept separate from the attention modules so any pairing can be tested and
compared in isolation.

Importing this package imports every scheme module, which registers it.
"""

from attnlab.positional import (  # noqa: F401
    alibi,
    base,
    drope,
    dynamic_ntk,
    extend,
    learned,
    ntk_aware,
    pi,
    registry,
    rope,
    shaw,
    sinusoidal,
    t5_bias,
    yarn,
)
